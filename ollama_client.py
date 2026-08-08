"""Thin wrapper around the local Ollama HTTP API (http://localhost:11434)."""
import requests

OLLAMA_URL = "http://localhost:11434/api/chat"


def chat(model: str, system: str, user: str, timeout: int = 60, temperature: float = 0.8) -> str:
    resp = requests.post(
        OLLAMA_URL,
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {"temperature": temperature},
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]
