import os
import requests

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embeded-text")

def get_embedding(text: str) -> list[float]:
    # generar un embeding de 786 dims de vectores
    response = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=60
    ) 
    response.raise_for_status()
    return response.json()["embeddings"]