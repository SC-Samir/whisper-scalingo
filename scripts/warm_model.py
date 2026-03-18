import json
import os
from pathlib import Path

from faster_whisper import WhisperModel

MODEL_USE = os.getenv("MODEL_USE", "small")
MODEL_DIR = os.getenv("MODEL_DIR", "/tmp/models")
READY_FILE = Path(os.getenv("MODEL_READY_FILE", f"{MODEL_DIR}/ready.json"))

Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)

print(f"Warming Whisper model: {MODEL_USE}")
print(f"Model directory: {MODEL_DIR}")

READY_FILE.write_text(json.dumps({
    "status": "loading",
    "model": MODEL_USE,
}))

try:
    WhisperModel(
        MODEL_USE,
        device="cpu",
        compute_type="int8",
        download_root=MODEL_DIR,
    )

    READY_FILE.write_text(json.dumps({
        "status": "ready",
        "model": MODEL_USE,
    }))

    print(f"Model ready: {MODEL_USE}")

except Exception as e:
    READY_FILE.write_text(json.dumps({
        "status": "failed",
        "model": MODEL_USE,
        "error": str(e),
    }))
    raise