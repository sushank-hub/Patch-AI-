"""Local Ollama JSON chat client for both PatchProof workflows."""
import json
import os
import re
import requests

URL = "http://127.0.0.1:11434/api/chat"
DEFAULT_MODEL = "qwen2.5-coder:7b"

def model_name():
    return os.getenv("OLLAMA_MODEL", "").strip() or DEFAULT_MODEL

def chat_json(messages, *, max_tokens=2600, temperature=0.1):
    """Request structured JSON from the local server; no API key."""
    model = model_name()
    if "cloud" in model.lower():
        raise ValueError("Select a downloaded local model, not a cloud model.")
    with requests.Session() as session:
        session.trust_env = False  # Never route source code through an environment proxy.
        response = session.post(
            URL,
            json={"model": model, "messages": messages, "stream": False,
                  "format": "json",
                  "options": {"temperature": temperature, "num_predict": max_tokens,
                              "num_ctx": 8192}},
            timeout=(5, 240), allow_redirects=False,
        )
        if 300 <= response.status_code < 400:
            raise ValueError("Unexpected redirect from local Ollama.")
        response.raise_for_status()
        raw = response.json()["message"]["content"]
    if not isinstance(raw, str):
        raise ValueError("Model returned no text.")
    raw = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw.strip(), flags=re.I)
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("Model response must be a JSON object.")
    return parsed

def error_message(exc):
    if isinstance(exc, requests.Timeout):
        return "Ollama timed out. Try a smaller model or shorter code."
    if isinstance(exc, requests.ConnectionError):
        return "Cannot connect to Ollama at 127.0.0.1:11434. Start the Ollama app or run ollama serve."
    if isinstance(exc, requests.HTTPError):
        status = exc.response.status_code if exc.response is not None else "unknown"
        if status == 404:
            return f"Model not available. Run ollama pull {model_name()} and try again."
        return f"Ollama HTTP {status}. Check the running server, downloaded model and available memory."
    if isinstance(exc, ValueError) and "cloud" in model_name().lower():
        return "Choose a downloaded local model, not a cloud model."
    return f"Ollama review failed ({type(exc).__name__}). Retry with a shorter code sample or a different local model."
