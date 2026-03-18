import os
import uuid
import threading
import traceback

from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from faster_whisper import WhisperModel

app = FastAPI()
templates = Jinja2Templates(directory="templates")

MODEL_USE = os.getenv("MODEL_USE", "small")
MODEL_CACHE_DIR = os.getenv("MODEL_CACHE_DIR", "/tmp/models")

model = None
model_status = "idle"   # idle | loading | ready | failed
model_error = None
model_lock = threading.Lock()


def warm_model():
    global model, model_status, model_error

    with model_lock:
        if model_status in ("loading", "ready"):
            return
        model_status = "loading"
        model_error = None

    try:
        print(f"Warming Whisper model in web container: {MODEL_USE}")

        loaded_model = WhisperModel(
            MODEL_USE,
            device="cpu",
            compute_type="int8",
            download_root=MODEL_CACHE_DIR,
        )

        with model_lock:
            model = loaded_model
            model_status = "ready"
            model_error = None

        print(f"Model ready in web container: {MODEL_USE}")

    except Exception as e:
        print("MODEL WARMUP ERROR:", repr(e))
        traceback.print_exc()
        with model_lock:
            model_status = "failed"
            model_error = str(e)


def ensure_background_warmup():
    with model_lock:
        if model_status in ("loading", "ready"):
            return

    thread = threading.Thread(target=warm_model, daemon=True)
    thread.start()


@app.on_event("startup")
def startup_event():
    ensure_background_warmup()


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/health")
async def health():
    return {
        "ok": True,
        "model": MODEL_USE,
        "status": model_status,
        "ready": model_status == "ready",
        "error": model_error,
    }


@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    if model_status != "ready":
        ensure_background_warmup()
        return JSONResponse(
            {
                "error": "Model warming up",
                "status": model_status,
                "ready": False,
                "model": MODEL_USE,
            },
            status_code=503,
        )

    ext = os.path.splitext(file.filename or "audio.webm")[1] or ".webm"
    temp_filename = f"/tmp/{uuid.uuid4()}{ext}"

    with open(temp_filename, "wb") as f:
        content = await file.read()
        f.write(content)

    try:
        segments, info = model.transcribe(
            temp_filename,
            beam_size=1,
            vad_filter=True,
        )
        text = " ".join(segment.text.strip() for segment in segments).strip()

        return JSONResponse({
            "text": text,
            "language": getattr(info, "language", None),
            "duration": getattr(info, "duration", None),
            "model": MODEL_USE,
            "status": model_status,
            "ready": True,
        })

    except Exception as e:
        print("TRANSCRIBE ERROR:", repr(e))
        traceback.print_exc()
        return JSONResponse(
            {
                "error": str(e),
                "model": MODEL_USE,
                "status": model_status,
                "ready": model_status == "ready",
            },
            status_code=500,
        )
    finally:
        if os.path.exists(temp_filename):
            os.remove(temp_filename)