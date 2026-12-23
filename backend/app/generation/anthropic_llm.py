"""Optional Anthropic backend. Only used when ANTHROPIC_API_KEY is set."""
import json, re
from ..config import GEN_MODEL, JUDGE_MODEL
from .. import keys
PRICE = {"claude-sonnet-5-5": (3.0, 15.0), "claude-haiku-5-5": (1.0, 5.0)}  # USD / Mtok, indicative; verify against current pricing. Other models: cost reported as 0 (unknown).
MODELS = ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2"]
def available(): return keys.has("anthropic")
_client = (None, None)
def client():
    global _client
    k = keys.get("anthropic")
    if not k: raise RuntimeError("Anthropic key missing")
    if _client[0] != k:
        import anthropic; _client = (k, anthropic.Anthropic(api_key=k))
    return _client[1]

def _call(model, messages, system, temperature, top_p, top_k, max_tokens=400):
    kw = dict(model=model, max_tokens=max_tokens, system=system, messages=messages, temperature=temperature)
    extra = {k: v for k, v in (("top_p", top_p), ("top_k", top_k)) if v is not None}
    try:
        r = client().messages.create(**kw, **extra)
    except Exception as e:  # newer models may reject temperature+top_p/top_k combos: retry plain
        if extra and ("400" in str(e) or "invalid_request" in str(e)):
            r = client().messages.create(**kw)
        else: raise
    pi, po = PRICE.get(model, (0, 0))
    u = r.usage
    return r.content[0].text, dict(input_tokens=u.input_tokens, output_tokens=u.output_tokens,
                                   cost_usd=(u.input_tokens * pi + u.output_tokens * po) / 1e6)

SYSTEM = "Answer ONLY from the provided context. Cite chunk ids like [abc123]. If the context lacks the answer, reply exactly: Not in the document."
def answer(question, ctx_chunks, gen, history=None):
    model = gen.model or GEN_MODEL
    ctx = "\n\n".join(f"[{c['chunk_id']}] {c.get('parent_text') or c['text']}" for c in ctx_chunks)
    msgs = (history or []) + [{"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {question}"}]
    sampling = gen.send_sampling_to_api
    text, usage = _call(model, msgs, SYSTEM, gen.temperature, gen.top_p if sampling else None, gen.top_k if sampling else None)
    return dict(answer=text, abstained=bool(re.search(r"not in the (document|handbook)", text.lower())), trace=dict(candidates=[], seed=gen.seed, note="Real LLM: sampling happens inside the model. The Anthropic API does not expose token probabilities, so none can be shown.", token_probs=None, prob_summary=None), usage=usage)

class Helper:
    """Rewriter / HyDE / reranker bound to the model selected in the UI (not always the judge model)."""
    _cache: dict = {}
    def __init__(self, model=""): self.model = model or GEN_MODEL
    def _t(self, prompt, max_tokens):
        k = (self.model, prompt)
        if k not in self._cache: self._cache[k] = _call(self.model, [{"role": "user", "content": prompt}], "", 0.0, None, None, max_tokens)[0]
        return self._cache[k]
    def rewrite_queries(self, q, n):
        t = self._t(f"Give {n} short search-query paraphrases of: {q}\nOne per line.", 120)
        return [q] + [l.strip("-• ").strip() for l in t.splitlines() if l.strip()][:n - 1]
    def hypothetical(self, q): return self._t(f"Write a 2-sentence plausible answer passage for: {q}", 120)
    def relevance(self, q, passage):
        t = self._t("Question: {q}\n\nPassage: {p}\n\nOn a scale from 0 (irrelevant) to 10 (contains the exact answer), how well does the passage answer the question? Reply with only the number.".format(q=q, p=passage[:1500]), 6)
        m = re.search(r"\d+(?:\.\d+)?", t or ""); return min(10.0, float(m.group(0))) if m else 0.0

def rewrite_queries(question, n):
    t, _ = _call(JUDGE_MODEL, [{"role": "user", "content": f"Give {n} short search-query paraphrases of: {question}\nOne per line."}], "", 0.3, None, None, 120)
    return [question] + [l.strip("-• ").strip() for l in t.splitlines() if l.strip()][:n - 1]
def hypothetical(question):
    t, _ = _call(JUDGE_MODEL, [{"role": "user", "content": f"Write a 2-sentence plausible answer passage for: {question}"}], "", 0.3, None, None, 120)
    return t
def judge(question, gold, answer, context):
    p = (f"Question: {question}\nReference: {gold}\nAnswer: {answer}\nContext: {context[:1500]}\n"
         'Rate 1-5 correctness, faithfulness (supported by context), relevance. Reply JSON only: {"correctness":n,"faithfulness":n,"relevance":n}')
    t, u = _call(JUDGE_MODEL, [{"role": "user", "content": p}], "", 0.0, None, None, 80)
    return json.loads(t[t.index("{"): t.rindex("}") + 1]), u
_rel_cache: dict = {}
def relevance(q, passage):
    if (q, passage) not in _rel_cache:
        t, _ = _call(JUDGE_MODEL, [{"role": "user", "content": "Question: {q}\n\nPassage: {p}\n\nOn a scale from 0 (irrelevant) to 10 (contains the exact answer), how well does the passage answer the question? Reply with only the number.".format(q=q, p=passage[:1500])}], "", 0.0, None, None, 6)
        m = re.search(r"\d+(?:\.\d+)?", t or ""); _rel_cache[(q, passage)] = min(10.0, float(m.group(0))) if m else 0.0
    return _rel_cache[(q, passage)]
