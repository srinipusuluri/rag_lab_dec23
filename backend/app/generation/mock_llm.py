"""Offline extractive 'LLM'. Scores every sentence of the retrieved context against the question, then fills
`max_sentences` answer slots autoregressively: in each slot softmax(logit/T) -> top-k -> top-p -> sample from the
remaining candidates (T=0 -> argmax). Answer length is therefore independent of the sampling settings.
Abstention: IDF-weighted question-term coverage of the best sentence + a coarse answer-type check."""
import math, re, zlib
import numpy as np
from ..retrieval.indexes import tok
from ..textutil import split_sentences

PERSON = re.compile(r"\b(Mr|Mrs|Ms|Dr)\.|(?<!^)(?<![.!?] )\b[A-Z][a-z]{2,}\b(?! team)")
NUM = re.compile(r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|twelve|half|dozen)\b", re.I)
WHEN = re.compile(r"\d|\b(mon|tues|wednes|thurs|fri|satur|sun)day\b|\b(january|february|march|april|may|june|july|august|september|october|november|december)\b|\b(noon|morning|evening)\b", re.I)

def answer_type(q: str):
    ql = q.lower().strip()
    if re.match(r"who\b", ql): return "person"
    if re.match(r"(when|what time)\b", ql): return "when"
    if re.search(r"\bhow (many|much|long|heavy|big|large|tall|far|often)\b|\bwhat (size|share|fraction|percent|weight|score)\b", ql): return "number"
    return None

def type_ok(atype, sent):
    if atype == "person": return bool(re.search(r"\b(Mr|Mrs|Ms|Dr)\.", sent)) or bool(re.search(r"(?<=[a-z,] )[A-Z][a-z]{2,}", sent.replace("Regional Maker League", "")))
    if atype == "when": return bool(WHEN.search(sent))
    if atype == "number": return bool(NUM.search(sent))
    return True

def generate(question, ctx_chunks, gen, idf=None, max_idf=3.0):
    idf = idf or {}
    qt = set(tok(question)); w = {t: idf.get(t, max_idf) for t in qt}; wsum = sum(w.values()) or 1.0
    cands = []
    for c in ctx_chunks:
        for s in split_sentences(c["text"]):
            if len(s) < 8: continue
            st = set(tok(s)); ov = qt & st
            cov = sum(w[t] for t in ov) / wsum
            cands.append(dict(sentence=s, chunk_id=c["chunk_id"], rank=c["rank"], coverage=cov,
                              logit=2.0 * len(ov) + 0.5 * sum(1.0 / (1 + 0.02 * len(tok(s))) for _ in ov) - 0.15 * (c["rank"] - 1)))
    def out(ans, abst, note, trace=None):
        return dict(answer=ans, abstained=abst, trace=trace or dict(candidates=[], seed=gen.seed, note=note))
    if not cands: return out("Not in the handbook.", True, "no context")
    best = max(cands, key=lambda c: c["logit"]); atype = answer_type(question)
    if best["coverage"] < gen.abstain_threshold:
        return out("Not in the handbook.", True, f"abstain: IDF-weighted coverage {best['coverage']:.2f} < threshold {gen.abstain_threshold}")
    if not any(type_ok(atype, c["sentence"]) for c in cands if c["coverage"] >= gen.abstain_threshold):
        return out("Not in the handbook.", True, f"abstain: question expects a {atype} but no well-matched sentence contains one")
    T = gen.temperature
    rng = np.random.default_rng((gen.seed * 1000003) ^ zlib.crc32(question.encode()))
    remaining = list(range(len(cands))); chosen = []; first = None
    for slot in range(gen.max_sentences):
        if not remaining: break
        L = np.array([cands[i]["logit"] for i in remaining]); order = np.argsort(-L, kind="stable")
        if T <= 1e-6: p = np.zeros(len(L)); p[order[0]] = 1.0
        else: e = np.exp((L - L.max()) / T); p = e / e.sum()
        keep = np.zeros(len(L), bool); keep[order[:gen.top_k]] = True
        nuc = np.zeros(len(L), bool); cum = 0.0
        for i in order:
            nuc[i] = True; cum += p[i]
            if cum >= gen.top_p: break
        allowed = keep & nuc
        if slot == 0: first = (list(remaining), p.copy(), keep, nuc, allowed)
        if T <= 1e-6: pick = int(order[0])
        else:
            q = np.where(allowed, p, 0.0); pick = int(rng.choice(len(q), p=q / q.sum()))
        chosen.append(remaining.pop(pick))
    rem0, p0, keep0, nuc0, al0 = first
    for j, i in enumerate(rem0):
        cands[i].update(prob=float(p0[j]), in_top_k=bool(keep0[j]), in_top_p=bool(nuc0[j]), allowed=bool(al0[j]))
    for c in cands: c.setdefault("prob", 0.0); c.setdefault("in_top_k", False); c.setdefault("in_top_p", False); c.setdefault("allowed", False); c["chosen"] = False
    for i in chosen: cands[i]["chosen"] = True
    ans = " ".join(cands[i]["sentence"] for i in sorted(chosen, key=lambda i: (cands[i]["rank"], -cands[i]["logit"])))
    top = sorted(cands, key=lambda c: -c["logit"])[:12]
    note = ("T=0 → greedy argmax in every slot; top_p/top_k have no effect." if T <= 1e-6 else
            f"{gen.max_sentences} slots; each: softmax(logit/{T}) → top-k={gen.top_k} → top-p={gen.top_p} → sample. Bars show slot 1.")
    return dict(answer=ans, abstained=False, trace=dict(candidates=top, seed=gen.seed, n_candidates=len(cands), note=note + f" Coverage of best sentence {best['coverage']:.2f}."))
