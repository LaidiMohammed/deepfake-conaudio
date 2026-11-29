from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
import json
import os
import base64
import httpx

app = FastAPI(title="ConAudio Detector API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

HF_TOKEN = os.environ.get("HF_TOKEN")
MODEL_ID = "mo-thecreator/Deepfake-audio-detection"
HF_URL = f"https://api-inference.huggingface.co/models/{MODEL_ID}"


@app.get("/api/health")
@app.get("/")
def health():
    return {"ok": True, "service": "conaudio-detector", "model": MODEL_ID,
            "hf_token_set": bool(HF_TOKEN)}


async def _call_inference(audio_bytes: bytes):
    """Appel HTTP asynchrone (pas de thread : le sandbox Vercel bloque les sockets dans un thread)."""
    async with httpx.AsyncClient(timeout=90.0) as client:
        resp = await client.post(
            HF_URL,
            content=audio_bytes,
            headers={
                "Authorization": f"Bearer {HF_TOKEN}",
                "Content-Type": "audio/wav",
            },
        )
    if resp.status_code >= 400:
        raise httpx.HTTPStatusError(
            f"HTTP {resp.status_code}", request=resp.request, response=resp
        )
    return json.loads(resp.text)


def _normalize(result):
    if isinstance(result, list):
        if not result:
            return "", 0.0
        top = result[0]
    else:
        top = result
    if isinstance(top, dict):
        return str(top.get("label", "")), float(top.get("score", 0))
    if hasattr(top, "label"):
        return str(top.label), float(top.score)
    return "", 0.0


async def analyze_bytes(audio_bytes: bytes):
    if not HF_TOKEN:
        raise HTTPException(status_code=500, detail="HF_TOKEN manquant (à définir sur Vercel)")
    try:
        result = await _call_inference(audio_bytes)
    except httpx.HTTPStatusError as e:
        code = e.response.status_code
        body = e.response.text[:200]
        if code == 503 or "loading" in body.lower():
            raise HTTPException(status_code=503, detail="Modèle en chargement, réessaie dans 20s")
        raise HTTPException(status_code=502, detail=f"HF HTTP {code}: {body}")
    except Exception as e:
        import traceback
        raise HTTPException(status_code=500, detail=f"Erreur API HF: {str(e)[:200]} | {traceback.format_exc()[-600:]}")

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


@app.post("/api/analyze")
@app.post("/analyze")
async def analyze(request: Request, file: UploadFile = File(None)):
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

    return await analyze_bytes(audio_bytes)
