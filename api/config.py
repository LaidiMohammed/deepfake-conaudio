from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import os

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

DEFAULT_API_URL = "https://deepfake-conaudio.vercel.app/api/analyze"


@app.get("/api/config")
@app.get("/")
def config():
    # VITE_API_URL : URL publique ngrok (ex: https://abc123.ngrok-free.app/analyze)
    # Fallback : API Vercel d'origine si la variable n'est pas définie.
    return {
        "api_url": os.environ.get("VITE_API_URL", DEFAULT_API_URL),
        "mode": "local" if os.environ.get("VITE_API_URL") else "vercel",
    }
