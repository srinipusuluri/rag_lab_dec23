"""Neural embedding indexes served by local Ollama (e.g. nomic-embed-text)."""
import hashlib
import httpx, numpy as np
from sklearn.preprocessing import normalize
from ..generation.ollama_llm import HOST, OllamaError, embed_models

_vec_cache: dict = {}
def _prefix(model): return ("search_document: ", "search_query: ") if "nomic" in model else ("", "")

def _embed(model, texts):
    out, todo = {}, []
    for t in texts:
        k = (model, hashlib.sha1(t.encode()).hexdigest())
        if k in _vec_cache: out[t] = _vec_cache[k]
        else: todo.append(t)
    if todo:
        try:
            r = httpx.post(f"{HOST}/api/embed", json=dict(model=model, input=todo), timeout=300); r.raise_for_status()
        except httpx.HTTPError as e: raise OllamaError(f"Ollama embedding request failed for {model}: {e}")
        for t, v in zip(todo, r.json()["embeddings"]):
            _vec_cache[(model, hashlib.sha1(t.encode()).hexdigest())] = np.array(v, dtype=np.float32); out[t] = _vec_cache[(model, hashlib.sha1(t.encode()).hexdigest())]
    return np.stack([out[t] for t in texts])

class OllamaEmbedIndex:
    name = "dense"
    def __init__(self, texts, model):
        if model not in embed_models(): raise OllamaError(f"Ollama embedding model {model!r} is not installed (installed: {', '.join(embed_models()) or 'none / server not running'})")
        self.model = model; dp, self.qp = _prefix(model)
        self.E = normalize(_embed(model, [dp + t for t in texts]))
    def embed(self, q): return normalize(_embed(self.model, [self.qp + q]))[0]
    def scores(self, q): return self.E @ self.embed(q)

class HFEmbedIndex:
    """Embeddings from Hugging Face Inference Providers (feature-extraction). Sends text to Hugging Face."""
    name = "dense"
    def __init__(self, texts, model):
        from ..generation import hf_llm
        self.model = model; self._hf = hf_llm
        self.dp, self.qp = ("passage: ", "query: ") if "e5" in model.lower() else ("", "")
        self.E = normalize(self._vecs([self.dp + t for t in texts]))
    def _vecs(self, texts):
        key = lambda t: (("hf", self.model), hashlib.sha1(t.encode()).hexdigest())
        todo = [t for t in texts if key(t) not in _vec_cache]
        if todo:
            for t, v in zip(todo, self._hf.embed(self.model, todo)):
                a = np.array(v, dtype=np.float32)
                if a.ndim == 2: a = a.mean(0)        # token-level output -> mean pool
                _vec_cache[key(t)] = a
        return np.stack([_vec_cache[key(t)] for t in texts])
    def embed(self, q): return normalize(self._vecs([self.qp + q]))[0]
    def scores(self, q): return self.E @ self.embed(q)
