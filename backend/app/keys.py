"""Session API keys. Held in process memory only: never written to disk, never returned by the API,
never part of a manifest. Environment variables are the fallback."""
import os, threading
ENV = {"anthropic": "ANTHROPIC_API_KEY", "hf": "HF_TOKEN"}
_lock = threading.Lock(); _session: dict = {}
def get(provider):
    with _lock: return _session.get(provider) or os.environ.get(ENV[provider]) or (os.environ.get("HUGGINGFACE_API_KEY") if provider == "hf" else None)
def has(provider): return bool(get(provider))
def source(provider):
    with _lock:
        if _session.get(provider): return "session"
    return "env" if has(provider) else None
def set_key(provider, key):
    if provider not in ENV: raise ValueError(f"unknown provider {provider}")
    key = (key or "").strip()
    if not key or len(key) > 400 or any(c.isspace() for c in key): raise ValueError("invalid key format")
    with _lock: _session[provider] = key
def clear(provider):
    with _lock: _session.pop(provider, None)
