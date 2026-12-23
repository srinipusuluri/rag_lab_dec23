"""Retrieval methods. retrieve() -> dict(hits=[{idx,rank,score,scores,...}], expanded_queries, notes)"""
import re
import numpy as np
from .indexes import get_index, tok, stem
from .fusion import rrf, weighted, minmax

_SYN = {"fee": ["dues", "cost", "price"], "fees": ["dues"], "membership": ["dues", "join"], "cost": ["dues", "dollars"],
       "location": ["room", "meets"], "where": ["room"], "workshop": ["room", "lab"], "weight": ["kilograms"],
       "heavy": ["kilograms", "weigh"], "size": ["cube", "centimeters"], "when": ["meets", "pm"], "time": ["pm", "meets"],
       "leader": ["captain", "lead"], "advisor": ["mr", "faculty"], "teacher": ["advisor", "faculty"],
       "borrow": ["checkout", "laptops"], "lend": ["borrow"], "safe": ["safety", "glasses"], "sponsor": ["outreach"],
       "hardware": ["build", "electronics"], "program": ["code", "python"], "exam": ["quiz"], "test": ["quiz"],
       "game": ["match", "competition"], "score": ["points"], "late": ["returned", "weeks"], "vote": ["elections"],
       "election": ["elections", "may"], "price": ["dues", "dollars"], "skip": ["miss"], "absent": ["miss"]}

SYN = {}
for _k, _v in _SYN.items(): SYN[stem(_k)] = _v

def _topk(s, n): return list(np.argsort(-np.asarray(s), kind="stable")[:n])

def _hits(order, scoredict, k, extra=None):
    out = []
    for r, i in enumerate(order[:k], 1):
        out.append(dict(idx=int(i), rank=r, score=float(scoredict["final"][i]), scores={m: float(v[i]) for m, v in scoredict.items() if m != "final"}))
    return out

def expand_query(q, n):
    toks = tok(q, stop=False); extra = []
    for t in toks: extra += SYN.get(t, [])  # note: toks are stemmed; SYN keys are matched stemmed too
    variants = [q]
    if extra: variants.append(q + " " + " ".join(dict.fromkeys(extra)))
    variants.append(" ".join(tok(q)))
    if extra: variants.append(" ".join(dict.fromkeys(extra)))
    return list(dict.fromkeys(variants))[:max(n, 1)]

def _proximity(q, text):
    qt = [t for t in tok(q)]; tt = tok(text, stop=False)
    pos = [i for i, t in enumerate(tt) if t in qt]
    if len(pos) < 2: return 0.0
    return 1.0 / (1 + (max(pos) - min(pos)) / max(len(qt), 1))

def retrieve(question, chunks, cfg, key, llm=None):
    texts = [c["text"] for c in chunks]
    n = len(chunks); k = min(cfg.k, n); fk = min(max(cfg.fetch_k, k), n)
    m = cfg.method; notes = []; eq = None
    bm, de, tf = get_index("bm25", texts, key), None, None
    if m in ("dense", "hybrid_rrf", "hybrid_weighted", "mmr", "hyde", "multi_query", "rerank", "rerank_llm", "hierarchical"):
        de = get_index("dense", texts, key, cfg.embedding)
    sb = bm.scores(question)
    if m == "bm25": sc = dict(bm25=sb, final=sb)
    elif m == "tfidf":
        s = get_index("tfidf", texts, key).scores(question); sc = dict(tfidf=s, final=s)
    elif m == "dense": sd = de.scores(question); sc = dict(dense=sd, final=sd)
    elif m == "hybrid_rrf":
        sd = de.scores(question)
        f = rrf([_topk(sb, n), _topk(sd, n)], cfg.rrf_k)
        fs = np.array([f.get(i, 0) for i in range(n)]); sc = dict(bm25=sb, dense=sd, fused=fs, final=fs)
    elif m == "hybrid_weighted":
        sd = de.scores(question); fs = weighted(sd, sb, cfg.alpha); sc = dict(bm25=sb, dense=sd, fused=fs, final=fs)
        notes.append(f"alpha={cfg.alpha}: {cfg.alpha:.0%} dense / {1-cfg.alpha:.0%} BM25 after min-max normalisation")
    elif m == "hierarchical":
        # chunks should be children (parent_child). Score children with hybrid, then lift to parents.
        sd = de.scores(question); f = rrf([_topk(sb, n), _topk(sd, n)], cfg.rrf_k)
        fs = np.array([f.get(i, 0) for i in range(n)])
        pid_best = {}
        for i in _topk(fs, n):
            p = chunks[i].get("parent_id") or f"self{i}"
            pid_best.setdefault(p, i)
        order = list(pid_best.values())
        hits = _hits(order, dict(bm25=sb, dense=sd, fused=fs, final=fs), k)
        for h in hits: h["use_parent"] = chunks[h["idx"]].get("parent_text") is not None
        if not any(c.get("parent_id") for c in chunks): notes.append("No parent_child chunks: use chunker strategy 'parent_child' for true hierarchical retrieval.")
        return dict(hits=hits, expanded_queries=None, notes=notes)
    elif m == "mmr":
        sd = de.scores(question); cand = _topk(sd, fk); sel = []
        E = de.E; rel = minmax(sd)
        while cand and len(sel) < k:
            best = max(cand, key=lambda i: cfg.mmr_lambda * rel[i] - (1 - cfg.mmr_lambda) * (max(float(E[i] @ E[j]) for j in sel) if sel else 0))
            sel.append(best); cand.remove(best)
        fs = np.zeros(n); 
        for r, i in enumerate(sel): fs[i] = 1.0 - r * 1e-3
        return dict(hits=_hits(sel, dict(dense=sd, final=np.where(fs > 0, fs, sd - 10)), k), expanded_queries=None,
                    notes=[f"lambda={cfg.mmr_lambda}: 1.0 = pure relevance, 0.0 = pure diversity"])
    elif m == "multi_query":
        qs = llm.rewrite_queries(question, cfg.n_queries) if llm else expand_query(question, cfg.n_queries)
        eq = qs; lists = []
        for q in qs: lists += [_topk(bm.scores(q), n), _topk(de.scores(q), n)]
        f = rrf(lists, cfg.rrf_k); fs = np.array([f.get(i, 0) for i in range(n)])
        sc = dict(bm25=sb, fused=fs, final=fs)
        if not llm: notes.append("Offline approximation: synonym/keyword expansion table instead of an LLM paraphraser.")
    elif m == "rerank":
        sd = de.scores(question); f = rrf([_topk(sb, n), _topk(sd, n)], cfg.rrf_k)
        base = np.array([f.get(i, 0) for i in range(n)]); cand = _topk(base, fk)
        qb = set(zip(tok(question), tok(question)[1:]))
        rr = np.full(n, -1.0)
        for i in cand:
            t = chunks[i]["text"]; tb = set(zip(tok(t), tok(t)[1:]))
            title = 1.0 if chunks[i].get("section") and set(tok(chunks[i]["section"])) & set(tok(question)) else 0.0
            rr[i] = 0.5 * float(minmax(sb[cand])[list(cand).index(i)]) + 0.25 * _proximity(question, t) + 0.15 * (len(qb & tb) > 0) + 0.1 * title
        sc = dict(bm25=sb, fused=base, rerank=rr, final=rr)
        notes.append("Offline approximation: feature reranker (BM25 + term proximity + bigram overlap + title match), not a cross-encoder.")
    elif m == "rerank_llm":
        if not llm: raise ValueError("rerank_llm needs a real LLM backend (ollama / hf / anthropic)")
        sd = de.scores(question); f = rrf([_topk(sb, n), _topk(sd, n)], cfg.rrf_k)
        base = np.array([f.get(i, 0) for i in range(n)]); cand = _topk(base, fk); bn = minmax(base[cand])
        rr = np.full(n, -1.0)
        for j, i in enumerate(cand): rr[i] = llm.relevance(question, chunks[i]["text"]) + 0.01 * float(bn[j])   # LLM grade 0-10, fused score breaks ties
        sc = dict(bm25=sb, fused=base, rerank=rr, final=rr)
        notes.append(f"LLM reranker: the model grades each of the top {len(cand)} fused candidates 0-10 for how well it answers the question; ties keep the fused order.")
    elif m == "hyde":
        top = chunks[int(np.argmax(sb))]["text"]; sents = re.split(r"(?<=[.!?])\s+", top)
        qt = set(tok(question)); best = max(sents, key=lambda s: len(qt & set(tok(s))))
        hyp = llm.hypothetical(question) if llm else f"{question} {best}"
        eq = [hyp]; sd = de.scores(hyp); sc = dict(bm25=sb, dense=sd, final=sd)
        if not llm: notes.append("Pseudo-HyDE: hypothetical passage = question + best BM25 sentence (no LLM available).")
    else: raise ValueError(m)
    return dict(hits=_hits(_topk(sc["final"], n), sc, k), expanded_queries=eq, notes=notes)
