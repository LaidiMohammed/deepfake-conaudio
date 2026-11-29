from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
import json
import os
import base64
import requests

app = FastAPI(title="ConAudio Detector API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

HF_TOKEN = os.environ.get("HF_TOKEN")
MODEL_ID = "mo-thecreator/Deepfake-audio-detection"
HF_URL = f"https://router.huggingface.co/hf-inference/models/{MODEL_ID}"


@app.get("/api/health")
@app.get("/")
def health():
    return {"ok": True, "service": "conaudio-detector", "model": MODEL_ID,
            "hf_token_set": bool(HF_TOKEN)}


def _call_hf(audio_bytes: bytes):
    r = requests.post(
        HF_URL,
        data=audio_bytes,
        headers={"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "audio/wav"},
        timeout=90,
    )
    if r.status_code >= 400:
        err = requests.exceptions.HTTPError(f"HTTP {r.status_code}")
        err.response = r
        err.request = r.request
        raise err
    return r.json()


def _normalize(result):
    top = result[0] if isinstance(result, list) and result else (result if not isinstance(result, list) else {})
    if isinstance(top, dict):
        return str(top.get("label", "")), float(top.get("score", 0))
    if hasattr(top, "label"):
        return str(top.label), float(top.score)
    return "", 0.0


@app.get("/api/debug-models")
async def debug_models():
    """Endpoint temporaire: liste les providers dispo pour les modèles audio."""
    out = {}
    for m in ["mo-thecreator/Deepfake-audio-detection", "facebook/mms-tts-fra",
              "IDENTIFAI/Deepfake-audio-detection", "speech-community/tts-fr"]:
        try:
            r = requests.get(
                f"https://router.huggingface.co/api/models/{m}",
                headers={"Authorization": f"Bearer {HF_TOKEN}"}, timeout=30,
            )
            out[m] = {"status": r.status_code, "body": r.text[:800]}
        except Exception as e:
            out[m] = {"error": str(e)[:200]}
    return out


@app.post("/api/analyze")
@app.post("/analyze")
async def analyze(request: Request, file: UploadFile = File(None)):
    if not HF_TOKEN:
        raise HTTPException(status_code=500, detail="HF_TOKEN manquant (à définir sur Vercel)")
    audio_bytes = None
    if file is not None:
        audio_bytes = await file.read()
    else:
        try:
            body = await request.json()
            if body.get("audio_base64"):
                audio_bytes = base64.b64decode(body["audio_base64"])
        except Exception:
            pass
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Audio manquant (fichier ou base64)")

    try:
        result = _call_hf(audio_bytes)
    except requests.exceptions.HTTPError as e:
        code = e.response.status_code if e.response is not None else 500
        body = e.response.text[:200] if e.response is not None else ""
        if code == 503 or "loading" in body.lower():
            raise HTTPException(status_code=503, detail="Modèle en chargement, réessaie dans 20s")
        raise HTTPException(status_code=502, detail=f"HF HTTP {code}: {body}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur API HF: {str(e)[:200]}")

    label, score = _normalize(result)
    l = label.lower()
    is_fake = l in ("fake", "spoof", "ai", "deepfake", "synthetic")
    final_score = score * 100 if is_fake else (1 - score) * 100
    return {
        "score": round(final_score, 1),
        "verdict": "synthetic" if is_fake else "authentic",
        "raw_label": label,
        "raw_score": round(score, 4),
    }
