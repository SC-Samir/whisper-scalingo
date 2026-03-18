import os
import uuid
import traceback
from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from faster_whisper import WhisperModel

app = FastAPI()
templates = Jinja2Templates(directory="templates")

MODEL_SIZE = os.getenv("WHISPER_MODEL", "base")
model = None

def get_model():
    global model
    if model is None:
        print(f"Loading Whisper model: {MODEL_SIZE}")
        model = WhisperModel(
            MODEL_SIZE,
            device="cpu",
            compute_type="int8"
        )
        print(f"Whisper model loaded: {MODEL_SIZE}")
    return model

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename)[1] or ".webm"
    temp_filename = f"/tmp/{uuid.uuid4()}{ext}"

    with open(temp_filename, "wb") as f:
        content = await file.read()
        f.write(content)

    try:
        whisper = get_model()

        segments, info = whisper.transcribe(
            temp_filename,
            beam_size=1,
            vad_filter=True
        )

        text = " ".join(segment.text.strip() for segment in segments).strip()

        return JSONResponse({
            "text": text,
            "language": getattr(info, "language", None),
            "duration": getattr(info, "duration", None),
            "model": MODEL_SIZE
        })

    except Exception as e:
        print("TRANSCRIBE ERROR:", repr(e))
        traceback.print_exc()
        return JSONResponse(
            {
                "error": str(e),
                "model": MODEL_SIZE
            },
            status_code=500
        )
    finally:
        if os.path.exists(temp_filename):
            os.remove(temp_filename)