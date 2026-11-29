from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
import asyncio
import os
import base64

app = FastAPI(title="ConAudio Detector API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

HF_TOKEN = os.environ.get("HF_TOKEN")
MODEL_ID = "mo-thecreator/Deepfake-audio-detection"


@app.get("/api/health")
@app.get("/")
def health():
    return {"ok": True, "service": "conaudio-detector", "model": MODEL_ID,
            "hf_token_set": bool(HF_TOKEN)}


def _extract_result(result):
    """Récupère label/score depuis un objet ou un dict (versions HF différentes)."""
    if isinstance(result, list) and result:
        result = result[0]
    if hasattr(result, "label"):
        return str(result.label), float(result.score)
    if isinstance(result, dict):
        return str(result.get("label", "")), float(result.get("score", 0))
    return "", 0.0


def _hf_sync(audio_bytes: bytes):
    """Appel synchrone au client HF (doit tourner hors de la boucle asyncio)."""
    from huggingface_hub import InferenceClient
    client = InferenceClient(token=HF_TOKEN)
    # audio_classification accepte bytes : on passe les octets bruts
    return client.audio_classification(audio=audio_bytes, model=MODEL_ID)


async def _call_hf(audio_bytes: bytes):
    result = await asyncio.to_thread(_hf_sync, audio_bytes)
    label, score = _extract_result(result)
    l = label.lower()
    is_fake = l in ("fake", "spoof", "ai", "deepfake", "synthetic")
    final_score = score * 100 if is_fake else (1 - score) * 100
    return {
        "score": round(final_score, 1),
        "verdict": "synthetic" if is_fake else "authentic",
        "raw_label": label,
        "raw_score": round(score, 4),
    }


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
        return await _call_hf(audio_bytes)
    except Exception as e:
        msg = str(e).lower()
        if "loading" in msg or "503" in msg:
            raise HTTPException(status_code=503, detail="Modèle en chargement, réessaie dans 20s")
        raise HTTPException(status_code=500, detail=f"Erreur API HF: {str(e)[:200]}")


# Les fonctions Vercel Python attendent une variable `app` (ASGI) — c'est fait ci-dessus.
