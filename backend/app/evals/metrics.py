"""Retrieval + generation metrics. Gold spans are matched under normalize_for_match so all loaders are comparable.
Relevance of a chunk to a span: all numeric tokens of the span must be present, and >= THR of its content tokens."""
import math, re
from collections import Counter
import numpy as np
from ..ingest.normalize import norm_tokens

THR = 0.6
STOPW = {"the", "a", "an", "of", "to", "in", "is", "are", "and", "or", "for", "by", "at", "on", "may", "who", "that", "this", "with",
         "as", "be", "it", "from", "any", "can", "was", "were", "has", "have", "their", "they", "which", "when", "than", "more", "no"}
CONTENT = lambda s: [t for t in norm_tokens(s) if t not in STOPW]
isnum = lambda t: any(ch.isdigit() for ch in t)

def mtokens(text):
    """Metric tokenizer: like norm_tokens, but decimals ('3.40') and thousands ('1,953') stay ONE token so numbers do not shatter into fragments."""
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    t = re.sub(r"(?<=\d)\.(?=\d)", "dot", t)
    return norm_tokens(t)

def span_covered(span_tokens, chunk_tokens, thr=THR):
    """A chunk covers a span when (a) every number of the span is present, (b) >= thr of its content tokens are present and
    (c) a span with fewer than two non-numeric content tokens must appear as one contiguous phrase (stop words removed)."""
    ct = [t for t in span_tokens if t not in STOPW]
    if not ct: return False
    cset = set(chunk_tokens)
    if any(isnum(t) and t not in cset for t in ct): return False
    if sum(t in cset for t in ct) / len(ct) < thr: return False
    if sum(not isnum(t) for t in ct) < 2:
        cf = [t for t in chunk_tokens if t not in STOPW]; n = len(ct)
        return any(cf[i:i + n] == ct for i in range(len(cf) - n + 1))
    return True

def retrieval_metrics(context_texts, spans, ks=(1, 3, 5), thr=THR):
    """context_texts: fixed-depth ranked list of the texts a generator would receive."""
    st = [mtokens(s["text"]) for s in spans]; cs = [mtokens(t) for t in context_texts]
    rel = [any(span_covered(s, c, thr) for s in st) for c in cs]
    out = {}; first = next((i for i, r in enumerate(rel) if r), None)
    out["mrr"] = 1 / (first + 1) if first is not None else 0.0
    nrel_total = max(sum(rel), 1)
    for k in ks:
        # recall@k: a span counts as covered only if a SINGLE chunk in the top-k covers it (no bag-of-words union)
        out[f"hit@{k}"] = float(any(rel[:k]))
        out[f"recall@{k}"] = float(np.mean([any(span_covered(s, c, thr) for c in cs[:k]) for s in st])) if st else 0.0
        out[f"ctx_precision@{k}"] = sum(rel[:k]) / max(len(rel[:k]), 1)
        dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rel[:k]))
        idcg = sum(1 / math.log2(i + 2) for i in range(min(k, nrel_total)))
        out[f"ndcg@{k}"] = dcg / idcg if sum(rel) else 0.0
    return out

def squad_norm(s):
    """SQuAD-style normalisation that does not glue numbers together: punctuation becomes a space, but decimals ('2.7') and
    thousands separators ('1,953') survive ('14%-15%' -> '14 15', not '1415')."""
    s = s.lower(); s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s); s = re.sub(r"(?<=\d)\.(?=\d)", "\u2024", s)
    s = re.sub(r"[^\w\s\u2024]", " ", s).replace("\u2024", "."); s = re.sub(r"\b(a|an|the)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()
def f1(pred, gold):
    p, g = squad_norm(pred).split(), squad_norm(gold).split()
    c = sum((Counter(p) & Counter(g)).values())
    if not p or not g or c == 0: return 0.0
    pr, rc = c / len(p), c / len(g); return 2 * pr * rc / (pr + rc)
_PCT = re.compile(r"^\s*(\d[\d.,]*)\s*%\s*$")
def contains(answer, gold):
    """Whole-word match on normalised text. A gold such as '4%' additionally requires a percent marker after the number in the answer,
    so a bare '4' (or '2.7' inside '1.27') cannot match."""
    m = _PCT.match(gold)
    if m:
        num = re.escape(re.sub(r"(?<=\d),(?=\d{3})", "", m.group(1)))
        return re.search(r"(?<![\d.,])" + num + r"(?![\d])\s*(?:%|percent|per cent)", re.sub(r"(?<=\d),(?=\d{3})", "", answer.lower())) is not None
    g = squad_norm(gold)
    return bool(g) and re.search(r"(?<![\w.])" + re.escape(g) + r"(?![\w]|\.\d)", squad_norm(answer)) is not None

def faithfulness(answer, context):
    a = CONTENT(answer); c = set(CONTENT(context))
    return sum(t in c for t in a) / len(a) if a else 0.0
def relevance(q, a):
    qa, aa = Counter(CONTENT(q)), Counter(CONTENT(a))
    num = sum(qa[t] * aa[t] for t in qa); den = math.sqrt(sum(v * v for v in qa.values()) * sum(v * v for v in aa.values()))
    return num / den if den else 0.0

def generation_metrics(item, resp):
    ans, abst = resp["answer"], resp["abstained"]
    ctx = " ".join(c["text"] for c in resp["context"])      # exactly what the generator saw
    nan = float("nan")
    m = dict(answer_words=float(len(ans.split())), abstained=float(abst),
             faithfulness=nan if abst else faithfulness(ans, ctx), answer_relevance=nan if abst else relevance(item["standalone"], ans))
    if item["answerable"]:
        golds = [item["answer"]] + item["aliases"]; na = squad_norm(ans)
        m["em"] = float(any(squad_norm(g) == na for g in golds))
        m["f1"] = 0.0 if abst else max(f1(ans, g) for g in golds)
        m["contains"] = 0.0 if abst else float(any(contains(ans, g) for g in golds))
        m["false_refusal"] = float(abst)
    else:
        m["abstain_acc"] = float(abst)
    m["correct"] = m["contains"] if item["answerable"] else m["abstain_acc"]   # pooled; report the two parts separately
    return m

def evaluate_item(item, resp, candidates):
    out = generation_metrics(item, resp)
    if item["answerable"]: out.update(retrieval_metrics(candidates, item["supporting_spans"]))
    out["latency_ms"] = resp["timings_ms"].get("total", 0); out["cost_usd"] = resp["usage"].get("cost_usd", 0.0)
    return out
