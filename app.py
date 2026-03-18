import json
import os
import uuid
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from faster_whisper import WhisperModel

app = FastAPI()
templates = Jinja2Templates(directory="templates")

MODEL_USE = os.getenv("MODEL_USE", "small")
MODEL_DIR = os.getenv("MODEL_DIR", "/tmp/models")
READY_FILE = Path(os.getenv("MODEL_READY_FILE", f"{MODEL_DIR}/ready.json"))

model = None


def model_ready() -> bool:
    if not READY_FILE.exists():
        return False

    try:
        data = json.loads(READY_FILE.read_text())
        return data.get("status") == "ready" and data.get("model") == MODEL_USE
    except Exception:
        return False


def get_model():
    global model
    if model is None:
        if not model_ready():
            raise RuntimeError("Model is not ready yet")

        print(f"Loading local Whisper model: {MODEL_USE}")
        model = WhisperModel(
            MODEL_USE,
            device="cpu",
            compute_type="int8",
            download_root=MODEL_DIR,
        )
        print(f"Whisper model loaded: {MODEL_USE}")
    return model


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/health")
async def health():
    return {
        "ok": True,
        "model": MODEL_USE,
        "ready": model_ready(),
    }


@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    if not model_ready():
        return JSONResponse(
            {
                "error": "Model warming up",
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
        whisper = get_model()
        segments, info = whisper.transcribe(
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
            "ready": True,
        })

    except Exception as e:
        import traceback
        print("TRANSCRIBE ERROR:", repr(e))
        traceback.print_exc()
        return JSONResponse(
            {
                "error": str(e),
                "model": MODEL_USE,
                "ready": model_ready(),
            },
            status_code=500,
        )
    finally:
        if os.path.exists(temp_filename):
            os.remove(temp_filename)