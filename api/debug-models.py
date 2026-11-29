from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import os
import requests

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

HF_TOKEN = os.environ.get("HF_TOKEN")
HDR = {"Authorization": f"Bearer {HF_TOKEN}"}


@app.get("/api/debug-models")
@app.get("/")
def debug_models():
    out = {}
    models = [
        "mo-thecreator/Deepfake-audio-detection",
        "facebook/mms-tts-fra",
        "Xenova/wav2vec2-base-finetuned-ks",
        "superb/wav2vec2-base-superb-ks",
        "MIT/ast-finetuned-audioset-10-10-0.4593",
        "speech-community/wav2vec2-large-xlsr-53-english",
        "facebook/wav2vec2-base-960h",
    ]
    for m in models:
        try:
            r = requests.post(
                f"https://router.huggingface.co/hf-inference/models/{m}",
                json={"inputs": "test"}, headers=HDR, timeout=30,
            )
            out[m] = {"status": r.status_code, "body": r.text[:180]}
        except Exception as e:
            out[m] = {"error": str(e)[:150]}
    return out
