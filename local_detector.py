"""
ConAudio — Détecteur LOCAL (mode soutenance, sans Hugging Face Inference).
Utilise garystafford/wav2vec2-deepfake-voice-detector en local via transformers.

Lancement :
    uvicorn local_detector:app --host 0.0.0.0 --port 8000

Route :
    POST /analyze   (multipart/file ou JSON audio_base64)
    GET  /health
"""

import io
import os

import numpy as np
import soundfile as sf
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

MODEL_ID = os.environ.get("LOCAL_MODEL", "garystafford/wav2vec2-deepfake-voice-detector")

app = FastAPI(title="ConAudio Local Detector")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Chargement différé (le modèle peut mettre quelques secondes)
_processor = None
_model = None
_torch = None
_load_error = None


def _load_model():
    global _processor, _model, _torch, _load_error
    if _model is not None or _load_error is not None:
        return
    try:
        import torch
        from transformers import AutoModelForAudioClassification, AutoProcessor
        print(f"Chargement du modèle {MODEL_ID} ...", flush=True)
        _processor = AutoProcessor.from_pretrained(MODEL_ID)
        _model = AutoModelForAudioClassification.from_pretrained(MODEL_ID)
        _model.eval()
        _torch = torch
        print("Modèle chargé.", flush=True)
    except Exception as e:
        _load_error = str(e)
        print(f"ERREUR chargement modèle: {e}", flush=True)


@app.on_event("startup")
def startup():
    _load_model()


@app.get("/health")
@app.get("/")
def health():
    return {
        "ok": True,
        "service": "conaudio-local-detector",
        "model": MODEL_ID,
        "model_loaded": _model is not None,
        "error": _load_error,
    }


@app.post("/analyze")
async def analyze(request: Request, file: UploadFile = File(None)):
    if _load_error is not None:
        raise HTTPException(
            status_code=503,
            detail=f"Modèle non disponible: {_load_error[:300]}. Vérifie requirements_local.txt.",
        )
    if _model is None:
        _load_model()
    if _model is None:
        raise HTTPException(status_code=503, detail="Modèle en cours de chargement, réessaie.")

    # Récupération audio (fichier ou base64)
    raw = None
    if file is not None:
        raw = await file.read()
    else:
        try:
            import base64
            body = await request.json()
            if body.get("audio_base64"):
                raw = base64.b64decode(body["audio_base64"])
        except Exception:
            pass
    if not raw:
        raise HTTPException(status_code=400, detail="Audio manquant (fichier ou base64)")

    try:
        # Décodage audio -> mono 16 kHz (soundfile gère wav/flac/ogg ; fallback torchaudio)
        try:
            audio, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
        except Exception:
            import torchaudio
            buf, sr = torchaudio.load(io.BytesIO(raw))
            audio = buf.mean(dim=0).numpy()
            sr = int(sr)

        if sr != 16000:
            import torchaudio.functional as F
            wav = _torch.tensor(audio).unsqueeze(0)
            audio = F.resample(wav, sr, 16000).squeeze(0).numpy()

        # Inférence
        inputs = _processor(
            audio, sampling_rate=16000, return_tensors="pt", padding=True
        )
        with _torch.no_grad():
            logits = _model(**inputs).logits
        probs = _torch.nn.functional.softmax(logits, dim=-1)[0].numpy()

        id2label = _model.config.id2label
        fake_idx = next(
            (int(k) for k, v in id2label.items() if str(v).lower() in ("fake", "spoof", "deepfake")),
            None,
        )
        if fake_idx is None:
            # fallback : dernière classe
            fake_idx = len(probs) - 1

        p_fake = float(probs[fake_idx])
        score = round(p_fake * 100, 1)
        verdict = "synthetic" if p_fake >= 0.5 else "authentic"

        return {
            "score": score,
            "verdict": verdict,
            "raw_label": str(id2label.get(fake_idx, "fake")),
            "raw_score": round(p_fake, 4),
            "model": MODEL_ID,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur analyse: {str(e)[:300]}")
