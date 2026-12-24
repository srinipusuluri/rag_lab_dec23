import itertools, shutil
from fastapi import APIRouter, UploadFile, HTTPException
from ..schemas import *
from ..registry import list_documents, get_doc, EXT2FMT
from ..config import DATA
from .. import keys
from ..generation import hf_llm
from ..ingest.loaders import LOADERS, load, loaders_for
from ..ingest.normalize import normalize_for_match
from ..chunking.chunkers import chunk, chunk_stats
from ..explain.explanations import EXPLAIN
from ..generation import ollama_llm, anthropic_llm
from .. import pipeline
from ..pipeline import ConfigError
MAX_UPLOAD = 20 * 1024 * 1024

r = APIRouter(prefix="/api")

def _pub(d): return {k: v for k, v in d.items() if k != "path"}

@r.get("/health")
def health(): return dict(status="ok", anthropic_available=keys.has('anthropic'), hf_available=keys.has('hf'), ollama_available=ollama_llm.available())

@r.get("/catalog")
def catalog():
    fmts = {}
    for d in list_documents(): fmts.setdefault(d["format"], []).append(d["doc_id"])
    return dict(
        formats=[dict(format=f, doc_ids=ids, loaders=[dict(id=l.id, label=l.label, description=l.description) for l in loaders_for(f)]) for f, ids in fmts.items()],
        chunkers=["fixed", "recursive", "sentence", "section", "semantic", "parent_child"],
        retrievers=["bm25", "tfidf", "dense", "hybrid_rrf", "hybrid_weighted", "hierarchical", "mmr", "multi_query", "rerank", "rerank_llm", "hyde"],
        defaults=RagConfig().model_dump(), explanations=EXPLAIN, anthropic_available=keys.has('anthropic'), hf_available=keys.has('hf'))

@r.get("/models")
def models():
    """Selectable LLM and embedding models per provider, with availability."""
    ol_up = ollama_llm.available()
    llms = [dict(id="mock|", provider="mock", model="", label="mock · offline extractive sampler", available=True)]
    llms += [dict(id=f"ollama|{m}", provider="ollama", model=m, label=f"ollama · {m}" + (f" ({d['params']})" if d["params"] else ""), available=True, size_gb=round(d["size"] / 1e9, 1)) for m, d in ollama_llm.llm_models().items()]
    if not ol_up: llms.append(dict(id="ollama|", provider="ollama", model="", label="ollama · server not running", available=False, reason="start `ollama serve`"))
    llms += [dict(id=f"anthropic|{m}", provider="anthropic", model=m, label=f"anthropic · {m}", available=keys.has("anthropic"), reason=None if keys.has("anthropic") else "enter your Anthropic API key") for m in anthropic_llm.MODELS]
    llms += [dict(id=f"hf|{m}", provider="hf", model=m, label=f"huggingface · {m}", available=keys.has("hf"), reason=None if keys.has("hf") else "enter your Hugging Face token") for m in hf_llm.LLM_MODELS]
    embs = [dict(id="lsa", provider="offline", label="LSA · offline (TF-IDF → SVD)", available=True)]
    embs += [dict(id=f"ollama:{m}", provider="ollama", label=f"ollama · {m}", available=True) for m in ollama_llm.embed_models()]
    if ol_up and not ollama_llm.embed_models(): embs.append(dict(id="ollama:", provider="ollama", label="no Ollama embedding model installed (e.g. `ollama pull nomic-embed-text`)", available=False))
    embs += [dict(id=f"hf:{m}", provider="hf", label=f"huggingface · {m}", available=keys.has("hf"), reason=None if keys.has("hf") else "enter your Hugging Face token") for m in hf_llm.EMBED_MODELS]
    embs.append(dict(id="anthropic:none", provider="anthropic", label="anthropic · (Anthropic has no embedding model; use Ollama or LSA)", available=False, reason="not offered by Anthropic"))
    return dict(llms=llms, embeddings=embs, ollama_available=ol_up, anthropic_available=keys.has("anthropic"), hf_available=keys.has("hf"), key_source=dict(anthropic=keys.source("anthropic"), hf=keys.source("hf")), ollama_host=ollama_llm.HOST)

class KeyReq(BaseModel):
    model_config = dict(extra="forbid")
    provider: Literal["anthropic", "hf"]
    key: str

@r.post("/keys")
def set_key(req: KeyReq):
    """Store a provider key in server memory for this session (never persisted, never echoed)."""
    try: keys.set_key(req.provider, req.key)
    except ValueError as e: raise HTTPException(400, str(e))
    return dict(provider=req.provider, stored=True, source="session")

@r.delete("/keys/{provider}")
def del_key(provider: Literal["anthropic", "hf"]):
    keys.clear(provider); return dict(provider=provider, stored=keys.has(provider), source=keys.source(provider))

@r.get("/documents")
def documents(): return [_pub(d) for d in list_documents()]

@r.post("/documents/upload")
async def upload(file: UploadFile):
    import re
    from pathlib import Path
    name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(file.filename).name)
    if Path(name).suffix.lower() not in EXT2FMT: raise HTTPException(400, "unsupported file type")
    (DATA / "uploads").mkdir(exist_ok=True)
    body = await file.read(MAX_UPLOAD + 1)
    if len(body) > MAX_UPLOAD: raise HTTPException(413, "file larger than 20 MB")
    if not body.strip(): raise HTTPException(400, "empty file")
    stem, suf = Path(name).stem, Path(name).suffix; n = 1
    while (DATA / "uploads" / name).exists():       # never overwrite an existing upload (it may be an evaluation corpus)
        name = f"{stem}_{n}{suf}"; n += 1
    target = (DATA / "uploads" / name).resolve()
    if target.parent != (DATA / "uploads").resolve(): raise HTTPException(400, "bad filename")
    target.write_bytes(body)
    return [_pub(d) for d in list_documents() if d["source"] == "upload"]

@r.post("/parse")
def parse(req: ParseRequest):
    try: d = get_doc(req.doc_id)
    except KeyError: raise HTTPException(404, "unknown doc")
    res = []
    for lid in req.loader_ids:
        if lid not in LOADERS: raise HTTPException(400, f"unknown loader {lid}")
        if LOADERS[lid].format != d["format"]: raise HTTPException(400, f"loader {lid} reads {LOADERS[lid].format} files, but {req.doc_id} is {d['format']}")
        x = load(d["path"], lid); x["norm"] = normalize_for_match(x["text"]); res.append(x)
    pair = []
    for a, b in itertools.combinations(res, 2):
        sa, sb = set(a["norm"].split()), set(b["norm"].split())
        pair.append(dict(a=a["loader_id"], b=b["loader_id"], word_jaccard=round(len(sa & sb) / max(len(sa | sb), 1), 3), len_ratio=round(a["n_chars"] / max(b["n_chars"], 1), 3),
                         only_in_a=sorted(sa - sb)[:25], only_in_b=sorted(sb - sa)[:25]))
    for x in res: x.pop("norm")
    return dict(results=res, pairwise=pair)

@r.post("/chunk")
def chunk_ep(req: ChunkRequest):
    try: d = get_doc(req.doc_id)
    except KeyError: raise HTTPException(404, "unknown doc")
    if req.loader_id not in LOADERS: raise HTTPException(400, f"unknown loader {req.loader_id}")
    if LOADERS[req.loader_id].format != d["format"]: raise HTTPException(400, f"loader {req.loader_id} does not read {d['format']} files")
    docs = load(d["path"], req.loader_id)["documents"]
    ch = chunk(docs, req.chunker)
    return dict(chunks=ch, stats=chunk_stats(ch, req.chunker.size))

def _hints(chunks, n=6):
    """Starter questions built from the chunked document: section titles first, then each chunk's most distinctive terms (TF-IDF)."""
    import math, re
    from collections import Counter
    tok = lambda t: [w for w in re.findall(r"[a-z][a-z\-]{3,}", t.lower())]
    stop = set("this that with from have been were will would their there which these those about into than then also such more most other when what your they them only over under each between during while where".split())
    toks = [[w for w in tok(c["text"]) if w not in stop] for c in chunks]
    df = Counter(w for t in toks for w in set(t)); N = max(len(chunks), 1)
    out, seen = [], set()
    for c in chunks:
        sec = (c.get("section") or "").strip()
        if 3 < len(sec) < 70 and sec.lower() not in seen:
            seen.add(sec.lower()); out.append(f"What does the \u201c{sec}\u201d section say?")
    step = max(len(chunks) // max(n, 1), 1)
    for i in range(0, len(chunks), step):
        tf = Counter(toks[i]); sc = sorted(tf, key=lambda w: -tf[w] * math.log(1 + N / df[w]))[:2]
        if len(sc) == 2: out.append(f"What does the document say about {sc[0]} and {sc[1]}?")
    out = out[:n - 1] if len(out) >= n else out
    out.append("What is the CEO's favourite colour?  (not in the document \u2014 should abstain)")
    return out[:n]

@r.post("/suggest")
def suggest(req: ChunkRequest):
    ch = chunk_ep(req)["chunks"]
    return dict(hints=_hints(ch))

@r.post("/chat")
def chat(req: ChatRequest):
    try: return pipeline.run_rag(req.question, req.config, req.history)
    except ConfigError as e: raise HTTPException(400, str(e))
    except Exception as e:
        if type(e).__module__.startswith(("anthropic", "httpx")): raise HTTPException(502, f"LLM provider error: {e}")
        raise

@r.post("/compare")
def compare(req: CompareRequest):
    runs = []
    variations = req.variations or [dict(label=f"{req.path}={v}", overrides={req.path: v}) for v in req.values]
    for v in variations:
        cfg = req.base_config
        try:
            for p, val in v["overrides"].items(): cfg = pipeline.set_path(cfg, p, val)
        except ConfigError as e: raise HTTPException(400, str(e))
        try: resp = pipeline.run_rag(req.question, cfg)
        except (ConfigError, ValueError) as e: resp = dict(error=str(e))
        runs.append(dict(label=v["label"], config=cfg.model_dump(), response=resp))
    return dict(runs=runs)
