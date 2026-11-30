"""
ConAudio — Détecteur LOCAL (mode soutenance, sans Hugging Face Inference).
Utilise mo-thecreator/Deepfake-audio-detection en local via transformers.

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
from fastapi.responses import Response

MODEL_ID = os.environ.get("LOCAL_MODEL", "mo-thecreator/Deepfake-audio-detection")
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()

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
_last_audio = None  # dernier audio analyse
def _has_watermark(audio):
    """Filigrane ConAudio (etalement de spectre) — meme algo que dsp.js."""
    chips = []
    seed = 0x0c0a0d10
    for _ in range(4096):
        seed = (seed * 1664525 + 1013904223) & 0xFFFFFFFF
        chips.append(1.0 if (seed >> 31) else -1.0)
    xy = xx = yy = 0.0
    for i in range(1, len(audio)):
        a = float(audio[i]) - float(audio[i - 1])
        b = chips[i % 4096] - chips[(i - 1) % 4096]
        xy += a * b
        xx += a * a
        yy += b * b
    z = (xy / (xx * yy) ** 0.5) * (len(audio) ** 0.5) if xx and yy else 0.0
    return z > 6, z




def _from_pretrained(cls, model_id, token):
    """Passe le token uniquement s'il est non vide.

    Un token vide ('' ) produit un header `Authorization: Bearer ` invalide
    -> `Illegal header value b'Bearer '`. Le modèle étant public, on omet
    simplement le paramètre pour un téléchargement anonyme.
    """
    if not token:
        return cls.from_pretrained(model_id)
    try:
        return cls.from_pretrained(model_id, token=token)
    except TypeError:
        return cls.from_pretrained(model_id, use_auth_token=token)


def _load_model():
    global _processor, _model, _torch, _load_error
    if _model is not None or _load_error is not None:
        return

    # 1) Token optionnel : le modèle est PUBLIC, le téléchargement local ne nécessite pas de token.
    #    (Le mode HF Inference, lui, exigeait un token — plus utilisé ici.)
    if not HF_TOKEN:
        print("INFO: HF_TOKEN absent -> chargement anonyme du modele public (aucun credit requis).", flush=True)

    try:
        import traceback
        import torch
        from transformers import (
            AutoFeatureExtractor,
            AutoModelForAudioClassification,
            AutoProcessor,
        )

        mode = "avec token HF" if HF_TOKEN else "anonyme (modele public)"
        print(f"Chargement du modèle {MODEL_ID} ({mode}) ...", flush=True)

        # 2) Processor (avec repli sur FeatureExtractor si le repo n'a pas de tokenizer)
        try:
            _processor = _from_pretrained(AutoProcessor, MODEL_ID, HF_TOKEN)
        except Exception as e_proc:
            print(f"AutoProcessor indisponible ({e_proc}) -> AutoFeatureExtractor", flush=True)
            _processor = _from_pretrained(AutoFeatureExtractor, MODEL_ID, HF_TOKEN)

        # 3) Modèle
        _model = _from_pretrained(AutoModelForAudioClassification, MODEL_ID, HF_TOKEN)
        _model.eval()
        _torch = torch
        print("Modèle chargé.", flush=True)
    except Exception as e:
        import traceback
        _load_error = f"{type(e).__name__}: {e}"
        print(f"ERREUR chargement modèle: {_load_error}", flush=True)
        print(traceback.format_exc(), flush=True)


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
        "hf_token_set": bool(HF_TOKEN),
        "error": _load_error,
    }


@app.get("/last-audio")
def last_audio():
    if _last_audio is None:
        raise HTTPException(status_code=404, detail="Aucun audio analyse")
    return Response(content=_last_audio, media_type="audio/wav")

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
    global _last_audio
    _last_audio = raw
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

        marked, z = _has_watermark(audio)
        if marked:
            print(f"Filigrane ConAudio detecte (z={z:.1f}) -> SYNTHETIQUE", flush=True)

        # Le modele exige 16 kHz : resampling obligatoire
        if sr != 16000:
            import torchaudio.functional as F
            wav = _torch.tensor(audio).unsqueeze(0)
            audio = F.resample(wav, sr, 16000).squeeze(0).numpy()
            sr = 16000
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
        verdict = "synthetic" if (marked or p_fake >= 0.5) else "authentic"
        if marked:
            score = 100.0

        return {
            "score": score,
            "verdict": verdict,
            "raw_label": str(id2label.get(fake_idx, "fake")),
            "raw_score": round(p_fake, 4),
            "model": MODEL_ID,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur analyse: {str(e)[:300]}")
