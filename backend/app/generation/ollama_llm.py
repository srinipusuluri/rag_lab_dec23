"""Local Ollama backend (chat + models list). Everything stays on this machine."""
import os, re, time
import re
import httpx
from . import probs
HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
if not HOST.startswith("http"): HOST = "http://" + HOST
SYSTEM = "Answer ONLY from the provided context. Cite chunk ids like [abc123]. If the context lacks the answer, reply exactly: Not in the document."
EMBED_HINT = re.compile(r"embed|bge|minilm|e5|gte|arctic|bert|nomic|mxbai|snowflake", re.I)
_tags_cache = (0.0, {})

class OllamaError(RuntimeError): pass

def tags(max_age=8.0) -> dict:
    """{model_name: details} of installed models, or {} when the server is unreachable."""
    global _tags_cache
    if time.time() - _tags_cache[0] < max_age: return _tags_cache[1]
    try:
        r = httpx.get(f"{HOST}/api/tags", timeout=3); r.raise_for_status()
        data = {m["name"]: dict(size=m.get("size", 0), family=m.get("details", {}).get("family", ""), params=m.get("details", {}).get("parameter_size", ""), digest=m.get("digest", "")[:12]) for m in r.json().get("models", [])}
    except Exception: data = {}
    _tags_cache = (time.time(), data); return data

def available() -> bool: return bool(tags())
def is_embedding(name, d): return bool(EMBED_HINT.search(name) or EMBED_HINT.search(d.get("family", "")))
def llm_models(): return {k: v for k, v in tags().items() if not is_embedding(k, v)}
def embed_models(): return {k: v for k, v in tags().items() if is_embedding(k, v)}

def chat(model, messages, system=SYSTEM, temperature=0.0, top_p=None, top_k=None, seed=0, num_predict=300):
    opts = dict(temperature=temperature, seed=seed, num_predict=num_predict)
    if top_p is not None: opts["top_p"] = top_p
    if top_k is not None: opts["top_k"] = top_k
    body = dict(model=model, stream=False, think=False, logprobs=True, top_logprobs=5, options=opts, messages=([{"role": "system", "content": system}] if system else []) + messages)
    try:
        r = httpx.post(f"{HOST}/api/chat", json=body, timeout=300)
        if r.status_code == 400 and "think" in r.text.lower():       # model without thinking support
            body.pop("think"); r = httpx.post(f"{HOST}/api/chat", json=body, timeout=300)
        r.raise_for_status()
    except httpx.HTTPError as e: raise OllamaError(f"Ollama request failed for {model}: {e}")
    j = r.json(); text = re.sub(r"<think>.*?</think>", "", j["message"]["content"], flags=re.S).strip()
    return text, dict(input_tokens=j.get("prompt_eval_count", 0), output_tokens=j.get("eval_count", 0), cost_usd=0.0, _logprobs=probs.from_response(j))

def answer(question, ctx_chunks, gen, history=None):
    if gen.model not in llm_models(): raise OllamaError(f"Ollama model {gen.model!r} is not installed (installed: {', '.join(llm_models()) or 'none / server not running'})")
    ctx = "\n\n".join(f"[{c['chunk_id']}] {c.get('parent_text') or c['text']}" for c in ctx_chunks)
    msgs = (history or []) + [{"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {question}"}]
    text, usage = chat(gen.model, msgs, temperature=gen.temperature, top_p=gen.top_p, top_k=gen.top_k, seed=gen.seed)
    tp = usage.pop("_logprobs", None)
    note = f"Real LLM ({gen.model}): temperature/top_p/top_k are applied inside Ollama." + ("" if tp else " Token probabilities were not returned: this Ollama server does not support logprobs (added in Ollama 0.12.11).")
    return dict(answer=text, abstained=bool(re.search(r"not in the (document|handbook)", text.lower())), trace=dict(candidates=[], seed=gen.seed, note=note, token_probs=tp, prob_summary=probs.summary(tp)), usage=usage)

class Helper:
    # (relevance() below grades passages for the LLM reranker)
    """Query rewriting / pseudo-passage helper bound to one Ollama model (for multi_query and hyde)."""
    def __init__(self, model): self.model = model
    _cache: dict = {}
    def rewrite_queries(self, q, n):
        key = ("rw", self.model, q, n)
        if key not in self._cache: self._cache[key] = self._rewrite(q, n)
        return list(self._cache[key])
    def hypothetical(self, q):
        key = ("hy", self.model, q)
        if key not in self._cache: self._cache[key] = self._hyp(q)
        return self._cache[key]
    def _rewrite(self, q, n):
        t, _ = chat(self.model, [{"role": "user", "content": f"Give {n} short search-query paraphrases of: {q}\nOne per line, no numbering."}], system="", num_predict=120)
        return [q] + [l.strip("-•0123456789. ").strip() for l in t.splitlines() if l.strip()][:n - 1]
    def _hyp(self, q):
        t, _ = chat(self.model, [{"role": "user", "content": f"Write a 2-sentence plausible answer passage for: {q}"}], system="", num_predict=120); return t
    _rel_cache: dict = {}
    def relevance(self, q, passage):
        key = (self.model, q, passage)
        if key not in self._rel_cache:
            t, _ = chat(self.model, [{"role": "user", "content": "Question: {q}\n\nPassage: {p}\n\nOn a scale from 0 (irrelevant) to 10 (contains the exact answer), how well does the passage answer the question? Reply with only the number.".format(q=q, p=passage[:1500])}], system="", num_predict=6)
            m = re.search(r"\d+(?:\.\d+)?", t or ""); self._rel_cache[key] = min(10.0, float(m.group(0))) if m else 0.0
        return self._rel_cache[key]

