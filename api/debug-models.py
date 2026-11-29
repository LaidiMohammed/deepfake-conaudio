from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import os
import requests

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

HF_TOKEN = os.environ.get("HF_TOKEN")


@app.get("/api/debug-models")
@app.get("/")
def debug_models():
    out = {}
    for m in ["mo-thecreator/Deepfake-audio-detection", "facebook/mms-tts-fra"]:
        try:
            r = requests.get(
                f"https://router.huggingface.co/api/models/{m}",
                headers={"Authorization": f"Bearer {HF_TOKEN}"}, timeout=30,
            )
            out[m] = {"status": r.status_code, "body": r.text[:1500]}
        except Exception as e:
            out[m] = {"error": str(e)[:200]}
    return out
