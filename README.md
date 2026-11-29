# ConAudio — Détecteur (Blue Team)

Dashboard d'analyse forensique audio. Détecte les deepfakes audio via le modèle
`mo-thecreator/Deepfake-audio-detection` (Hugging Face Inference API).

## Stack
- Front-end : HTML/CSS/JS vanilla (spectrogramme et DSP dans le navigateur)
- Backend : Vercel Serverless Function Python (FastAPI) dans `api/`
- Modèle : `mo-thecreator/Deepfake-audio-detection` via `InferenceClient`
- Rapport : Ollama local (`http://localhost:11434`) avec repli sur les scores bruts

## Déploiement
1. Importer le repo dans Vercel
2. Ajouter `HF_TOKEN` dans les variables d'environnement
3. Redéployer

## API
- `GET /api/health`
- `POST /api/analyze` (multipart `file`) →
  `{ "score": 100.0, "verdict": "synthetic", "raw_label": "fake", "raw_score": 0.99 }`

> Projet de recherche en sécurité audio (red team / blue team). Usage éducatif uniquement.
