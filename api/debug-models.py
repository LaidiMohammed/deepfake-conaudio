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
    hdr = {"Authorization": f"Bearer {HF_TOKEN}"}
    out = {}
    urls = [
        "https://router.huggingface.co/api/models",
        "https://huggingface.co/api/models/mo-thecreator/Deepfake-audio-detection?expand[]=siblings",
        "https://router.huggingface.co/hf-inference/models/mo-thecreator/Deepfake-audio-detection",
    ]
    for u in urls:
        try:
            r = requests.get(u, headers=hdr, timeout=30)
            out[u] = {"status": r.status_code, "body": r.text[:700]}
        except Exception as e:
            out[u] = {"error": str(e)[:200]}
    # test avec un modèle connu supporté
    r = requests.post(
        "https://router.huggingface.co/hf-inference/models/sentence-transformers/all-MiniLM-L6-v2",
        json={"inputs": "hello"},
        headers=hdr, timeout=30,
    )
    out["known_model_test"] = {"status": r.status_code, "body": r.text[:300]}
    return out
