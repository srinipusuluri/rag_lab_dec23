import math, re, time, threading
from collections import Counter
from .schemas import RagConfig
from .registry import get_doc
from .ingest.loaders import load, LOADERS
from .chunking.chunkers import chunk
from .retrieval.retrievers import retrieve
from .retrieval.indexes import tok, stem, STOP
from .generation import mock_llm, anthropic_llm, ollama_llm, hf_llm
from . import keys
from .hashing import config_hash
from .explain.explanations import dynamic_hints

_parse_cache, _chunk_cache = {}, {}
_lock = threading.Lock()
CANDIDATE_DEPTH = 10   # fixed depth for retrieval metrics, independent of the generation k

class ConfigError(ValueError): pass
class ProviderError(ConfigError): pass     # provider/network failure at call time (retryable, unlike a misconfiguration)

def validate_providers(cfg: RagConfig):
    """Raise ConfigError if the chosen LLM / embedding provider is not usable right now."""
    g, e = cfg.generation, cfg.retrieval.embedding
    if cfg.retrieval.method == "rerank_llm" and g.backend == "mock": raise ConfigError("the LLM reranker needs a real LLM backend (ollama / hf / anthropic), not the offline mock")
    if g.backend == "anthropic":
        if not anthropic_llm.available(): raise ConfigError("Anthropic API key missing: paste it in the UI (or set ANTHROPIC_API_KEY)")
        if g.model and g.model not in anthropic_llm.MODELS: raise ConfigError(f"unknown Anthropic model {g.model!r}")
    if g.backend == "hf" or e.startswith("hf:"):
        if not keys.has("hf"): raise ConfigError("Hugging Face token missing: paste it in the UI (or set HF_TOKEN)")
    if e.startswith("hf:") and not hf_llm.MODEL_RE.match(e[3:]): raise ConfigError(f"Hugging Face embedding id must look like org/name, got {e[3:]!r}")
    if g.backend == "hf" and not hf_llm.MODEL_RE.match(g.model or ""): raise ConfigError(f"Hugging Face model id must look like org/name, got {g.model!r}")
    if g.backend == "ollama":
        if not ollama_llm.available(): raise ConfigError("Ollama is not reachable (start it with `ollama serve`)")
        if g.model not in ollama_llm.llm_models(): raise ConfigError(f"Ollama LLM {g.model!r} is not installed (installed: {', '.join(ollama_llm.llm_models())})")
    if e.startswith("ollama:"):
        if not ollama_llm.available(): raise ConfigError("Ollama is not reachable (start it with `ollama serve`)")
        if e.split(":", 1)[1] not in ollama_llm.embed_models(): raise ConfigError(f"Ollama embedding model {e!r} is not installed (installed: {', '.join(ollama_llm.embed_models())})")


def _bounded(d, limit=256):
    if len(d) > limit: d.clear()

def build_chunks(cfg: RagConfig):
    t0 = time.perf_counter(); docs = []
    for did in cfg.doc_ids:
        try: d = get_doc(did)
        except KeyError: raise ConfigError(f"unknown doc_id {did!r}")
        if cfg.loader_id not in LOADERS: raise ConfigError(f"unknown loader_id {cfg.loader_id!r}")
        if LOADERS[cfg.loader_id].format != d["format"]:
            raise ConfigError(f"loader {cfg.loader_id!r} reads {LOADERS[cfg.loader_id].format} files but {did!r} is {d['format']}")
        k = (did, d["sha256"], cfg.loader_id)
        with _lock:
            if k not in _parse_cache: _bounded(_parse_cache); _parse_cache[k] = load(d["path"], cfg.loader_id)["documents"]
            docs += _parse_cache[k]
    t1 = time.perf_counter()
    key = config_hash([cfg.doc_ids, cfg.loader_id, cfg.chunker.model_dump(), [d["content"][:50] for d in docs]])
    with _lock:
        if key not in _chunk_cache: _bounded(_chunk_cache); _chunk_cache[key] = chunk(docs, cfg.chunker)
        chunks = _chunk_cache[key]
    return chunks, key, (t1 - t0) * 1000, (time.perf_counter() - t1) * 1000

def _idf(chunks):
    n = len(chunks); df = Counter()
    for c in chunks: df.update(set(tok(c["text"])))
    idf = {t: math.log((n + 1) / (v + 0.5)) + 0.5 for t, v in df.items()}
    return idf, math.log((n + 1) / 0.5) + 0.5

def context_text(c, method):
    """The exact text a generator receives for a retrieved chunk."""
    return c["parent_text"] if method == "hierarchical" and c.get("parent_text") else c["text"]

def make_helper(cfg: RagConfig):
    """LLM helper (query rewriting, HyDE passages, LLM reranking) bound to the selected generation backend; None for the offline mock."""
    be, model = cfg.generation.backend, cfg.generation.model
    return anthropic_llm.Helper(model) if be == "anthropic" else ollama_llm.Helper(model) if be == "ollama" else hf_llm.Helper(model) if be == "hf" else None

PROVIDER_ERRORS = (ollama_llm.OllamaError, hf_llm.HFError)
def _provider_error(e):
    """Map provider/network failures to ConfigError (HTTP 400/502-style handling upstream)."""
    return isinstance(e, PROVIDER_ERRORS) or type(e).__module__.split(".")[0] in ("anthropic", "httpx")

def candidate_contexts(question, cfg: RagConfig, depth=CANDIDATE_DEPTH, helper=None):
    """Top-`depth` context texts under cfg's retrieval method (for fixed-depth retrieval metrics).
    Uses the same LLM helper as the generator so rewriting / HyDE / LLM-reranking are measured as they actually ran."""
    chunks, key, *_ = build_chunks(cfg)
    rc = cfg.retrieval.model_copy(update=dict(k=depth, fetch_k=max(cfg.retrieval.fetch_k, depth)))
    try: res = retrieve(question, chunks, rc, key, helper or make_helper(cfg))
    except Exception as e:
        if _provider_error(e): raise ProviderError(f"{type(e).__name__}: {e}")
        raise
    return [context_text(chunks[h["idx"]], cfg.retrieval.method) for h in res["hits"]]

_WORD = re.compile(r"[A-Za-z0-9]+(?:-\s*[A-Za-z0-9]+)*(?::[0-9]+)?")
def mark_terms(text, exact, expanded=frozenset()):
    """Split text into [segment, kind] pairs; kind 1 = word matches a question term, 2 = matches only an expanded-query term.
    Matching reuses the retrieval tokenizer (hyphen joining, 'h:mm' tokens, lowercase, light stemming) so what is highlighted is what BM25/TF-IDF saw."""
    segs, last = [], 0
    for m in _WORD.finditer(text):
        toks = tok(m.group(0)); kind = 1 if any(t in exact for t in toks) else 2 if any(t in expanded for t in toks) else 0
        if kind:
            if m.start() > last: segs.append([text[last:m.start()], 0])
            segs.append([m.group(0), kind]); last = m.end()
    if last < len(text): segs.append([text[last:], 0])
    return segs or [[text, 0]]

def run_rag(question: str, cfg: RagConfig, history=None) -> dict:
    T0 = time.perf_counter()
    chunks, key, t_parse, t_chunk = build_chunks(cfg)
    if not chunks: return dict(embedding=cfg.retrieval.embedding, answer="No text extracted.", abstained=True, retrieved=[], context=[], citations=[], notes=[], hints=[], timings_ms=dict(total=0), usage={}, config_hash="", sampling_trace={}, n_chunks=0, llm_backend="mock")
    validate_providers(cfg)
    be = cfg.generation.backend
    helper = make_helper(cfg)
    t = time.perf_counter()
    try: res = retrieve(question, chunks, cfg.retrieval, key, helper)
    except Exception as e:
        if _provider_error(e): raise ProviderError(f"{type(e).__name__}: {e}")
        raise
    t_ret = (time.perf_counter() - t) * 1000
    m = cfg.retrieval.method; retrieved = []
    for h in res["hits"]:
        c = chunks[h["idx"]]
        retrieved.append(dict(chunk_id=c["chunk_id"], rank=h["rank"], score=h["score"], scores=h["scores"], section=c["section"], text=c["text"], parent_text=c.get("parent_text"), page=c.get("page")))
    qterms = list(dict.fromkeys(tok(question)))
    eterms = {t for q2 in (res["expanded_queries"] or [])[1:] for t in tok(q2)} - set(qterms)
    for r in retrieved:
        r["segments"] = mark_terms(r["text"], set(qterms), eterms)
        r["matched_terms"] = sorted({t for x in r["segments"] if x[1] == 1 for t in tok(x[0])} & set(qterms))
    missing = [t for t in qterms if not any(t in r["matched_terms"] for r in retrieved)]
    ctx = [dict(chunk_id=r["chunk_id"], rank=r["rank"], text=context_text(r, m), parent_text=r["parent_text"] if m == "hierarchical" else None) for r in retrieved]
    t = time.perf_counter()
    if be in ("anthropic", "ollama", "hf"):
        try: g = dict(anthropic=anthropic_llm, ollama=ollama_llm, hf=hf_llm)[be].answer(question, ctx, cfg.generation, history)
        except Exception as e:
            if _provider_error(e): raise ProviderError(f"{type(e).__name__}: {e}")
            raise
    else:
        idf, max_idf = _idf(chunks)
        g = mock_llm.generate(question, ctx, cfg.generation, idf, max_idf)
        g["usage"] = dict(input_tokens=sum(len(c["text"].split()) for c in ctx), output_tokens=len(g["answer"].split()), cost_usd=0.0)
    t_gen = (time.perf_counter() - t) * 1000
    return dict(answer=g["answer"], abstained=g["abstained"], citations=[] if g["abstained"] else [c["chunk_id"] for c in ctx],
                retrieved=retrieved, context=ctx, query_terms=qterms, unmatched_terms=missing, expanded_queries=res["expanded_queries"], notes=res["notes"], sampling_trace=g["trace"],
                timings_ms=dict(parse=round(t_parse, 1), chunk=round(t_chunk, 1), retrieve=round(t_ret, 1), generate=round(t_gen, 1), total=round((time.perf_counter() - T0) * 1000, 1)),
                usage=g["usage"], config_hash=config_hash(cfg.model_dump()), n_chunks=len(chunks),
                hints=dynamic_hints(cfg, chunks), llm_backend=be if be == "mock" else f"{be}:{cfg.generation.model or anthropic_llm.GEN_MODEL}", embedding=cfg.retrieval.embedding)

def set_path(cfg: RagConfig, path: str, value) -> RagConfig:
    d = cfg.model_dump(); cur = d; parts = path.split(".")
    for p in parts[:-1]:
        if not isinstance(cur, dict) or p not in cur: raise ConfigError(f"unknown config path {path!r}")
        cur = cur[p]
    if not isinstance(cur, dict) or parts[-1] not in cur: raise ConfigError(f"unknown config path {path!r}")
    cur[parts[-1]] = value
    return RagConfig(**d)
