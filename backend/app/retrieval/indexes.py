import re
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer, HashingVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

STOP = set("the a an of to in is are be for on and or at by it that this with as from may any can who what when where how which much many does do did there their they them".split())
def stem(w):
    if len(w) > 4 and w.endswith("ies"): return w[:-3] + "y"
    if len(w) > 5 and re.search(r"(s|x|z|ch|sh)es$", w): return w[:-2]
    for suf in ("ing", "ed", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf) and not w.endswith("ss"): return w[: -len(suf)]
    return w
def tok(s, stop=True):
    s = re.sub(r"(?<=[A-Za-z])-\s*(?=[A-Za-z])", "", s)   # join hyphenated compounds / line-break hyphenation
    t = re.findall(r"[a-z0-9]+(?::[0-9]+)?", s.lower())
    return [stem(w) for w in t if not (stop and w in STOP)]

class BM25Index:
    name = "bm25"
    def __init__(self, texts): self.bm = BM25Okapi([tok(t) or ["_"] for t in texts])
    def scores(self, q): return np.array(self.bm.get_scores(tok(q)))
class TfidfIndex:
    name = "tfidf"
    def __init__(self, texts):
        self.v = TfidfVectorizer(tokenizer=tok, lowercase=False, token_pattern=None, sublinear_tf=True)
        self.X = self.v.fit_transform(texts)
    def scores(self, q): return (self.X @ self.v.transform([q]).T).toarray().ravel()
class LsaIndex:
    """'Dense' offline: TF-IDF -> TruncatedSVD (latent semantic analysis)."""
    name = "dense"
    def __init__(self, texts, dims=64):
        self.v = TfidfVectorizer(tokenizer=tok, lowercase=False, token_pattern=None, sublinear_tf=True)
        X = self.v.fit_transform(texts)
        d = max(1, min(dims, X.shape[0] - 1, X.shape[1] - 1))
        self.svd = TruncatedSVD(d, random_state=0)
        self.E = normalize(self.svd.fit_transform(X))
    def embed(self, q): return normalize(self.svd.transform(self.v.transform([q])))[0] if self.v.transform([q]).nnz else np.zeros(self.E.shape[1])
    def scores(self, q): return self.E @ self.embed(q)

class FastEmbedIndex:
    name = "dense"
    def __init__(self, texts):
        from fastembed import TextEmbedding
        self.m = TextEmbedding("BAAI/bge-small-en-v1.5")
        self.E = normalize(np.array(list(self.m.embed(texts))))
    def embed(self, q): return normalize(np.array(list(self.m.embed([q]))))[0]
    def scores(self, q): return self.E @ self.embed(q)

import threading
_cache: dict = {}
_lock = threading.Lock()
_build_locks: dict = {}
def get_index(kind, texts, key, emb="lsa"):
    k = (kind, key, emb if kind == "dense" else "")
    with _lock:
        if k in _cache: return _cache[k]
        bl = _build_locks.setdefault(k, threading.Lock())
    with bl:                      # build (possibly a slow network embedding call) outside the global lock; one builder per key
        with _lock:
            if k in _cache: return _cache[k]
        if kind == "dense" and emb.startswith("ollama:"):
            from .embed_models import OllamaEmbedIndex
            idx = OllamaEmbedIndex(texts, emb.split(":", 1)[1])
        elif kind == "dense" and emb.startswith("hf:"):
            from .embed_models import HFEmbedIndex
            idx = HFEmbedIndex(texts, emb.split(":", 1)[1])
        else: idx = {"bm25": BM25Index, "tfidf": TfidfIndex, "dense": LsaIndex}[kind](texts)
        with _lock:
            if len(_cache) > 64: _cache.clear()
            _cache[k] = idx; _build_locks.pop(k, None)
        return idx
