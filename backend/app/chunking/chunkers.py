"""Chunking strategies. Chunk = dict(chunk_id,text,start,end,parent_id,section,n_tokens,parent_text)."""
import re
from ..hashing import config_hash

from ..textutil import split_sentences
def ntok(s): return len(re.findall(r"\w+", s))

def _mk(text, section, source_i, start, cfg_key, parent_id=None, parent_text=None):
    return dict(chunk_id=config_hash([text, source_i, cfg_key])[:10], text=text.strip(), start=start, end=start + len(text),
                parent_id=parent_id, section=section, n_tokens=ntok(text), parent_text=parent_text)

def _lc_split(text, size, overlap, recursive):
    from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
    overlap = min(overlap, max(size - 1, 0))
    if recursive:
        sp = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap, add_start_index=True)
    else:
        sp = CharacterTextSplitter(separator="", chunk_size=size, chunk_overlap=overlap, add_start_index=True)
    return [(d.page_content, d.metadata.get("start_index", 0)) for d in sp.create_documents([text])]

def _sentence_pack(text, size, overlap):
    sents, out, cur, pos, cur_start = split_sentences(text), [], [], 0, 0
    def flush():
        nonlocal cur
        if cur: out.append((" ".join(cur), cur_start))
    for s in sents:
        if cur and len(" ".join(cur + [s])) > size:
            flush()
            keep = []
            while cur and overlap > 0 and len(" ".join([cur[-1]] + keep)) <= overlap: keep.insert(0, cur.pop())
            cur = keep
        if not cur: cur_start = pos
        cur.append(s); pos += len(s) + 1
    flush()
    return out

def _semantic(text, size):
    from sklearn.feature_extraction.text import TfidfVectorizer
    import numpy as np
    sents = split_sentences(text)
    if len(sents) < 3: return [(text, 0)]
    X = TfidfVectorizer().fit_transform(sents)
    sims = np.array([X[i].multiply(X[i + 1]).sum() for i in range(len(sents) - 1)])
    thr = np.percentile(sims, 30)
    out, cur, pos = [], [sents[0]], 0
    for i, s in enumerate(sents[1:]):
        if sims[i] <= thr or len(" ".join(cur + [s])) > size * 2:
            out.append((" ".join(cur), pos)); pos += len(" ".join(cur)) + 1; cur = []
        cur.append(s)
    out.append((" ".join(cur), pos))
    return out

def chunk(docs: list[dict], cfg) -> list[dict]:
    key = cfg.model_dump() if hasattr(cfg, "model_dump") else dict(cfg)
    chunks = []
    for di, d in enumerate(docs):
        text, section = d["content"], d["metadata"].get("section")
        if not text.strip(): continue
        s = cfg.strategy
        if s == "fixed": parts = _lc_split(text, cfg.size, cfg.overlap, False)
        elif s == "recursive": parts = _lc_split(text, cfg.size, cfg.overlap, True)
        elif s == "sentence": parts = _sentence_pack(text, cfg.size, cfg.overlap)
        elif s == "semantic": parts = _semantic(text, cfg.size)
        elif s == "section":
            parts = [(text, 0)] if len(text) <= cfg.size else _lc_split(text, cfg.size, cfg.overlap, True)
        elif s == "parent_child":
            psize = cfg.parent_size if not section else max(cfg.parent_size, len(text))
            for pi, (ptxt, pstart) in enumerate(_lc_split(text, psize, 0, True)):
                pid = config_hash([ptxt, di, pi])[:8]
                for ctxt, cstart in _lc_split(ptxt, cfg.size, cfg.overlap, True):
                    c = _mk(ctxt, section, di, pstart + cstart, key, parent_id=pid, parent_text=ptxt)
                    c["page"] = d["metadata"].get("page"); chunks.append(c)
            continue
        else: raise ValueError(s)
        for t, st in parts:
            if not t.strip(): continue
            c = _mk(t, section, di, st, key); c["page"] = d["metadata"].get("page"); chunks.append(c)
    # unique ids
    seen = {}
    for c in chunks:
        n = seen.get(c["chunk_id"], 0); seen[c["chunk_id"]] = n + 1
        if n: c["chunk_id"] += f"_{n}"
    return chunks

def chunk_stats(chunks, size):
    import statistics as st
    L = [len(c["text"]) for c in chunks] or [0]
    split = sum(1 for c in chunks if c["text"] and c["text"].rstrip()[-1:] not in ".!?\"") 
    return dict(count=len(chunks), mean_len=round(st.mean(L), 1), min=min(L), max=max(L),
                pct_not_ending_sentence=round(100 * split / max(len(chunks), 1), 1))
