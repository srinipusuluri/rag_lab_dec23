"""Hugging Face Inference Providers backend (OpenAI-compatible router) + feature-extraction embeddings.
Needs an HF token (UI field or HF_TOKEN). Retrieved text is sent to Hugging Face."""
import re
import httpx
from . import probs
from .. import keys
CHAT_URL = "https://router.huggingface.co/v1/chat/completions"
EMB_URL = "https://router.huggingface.co/hf-inference/models/{model}/pipeline/feature-extraction"
SYSTEM = "Answer ONLY from the provided context. Cite chunk ids like [abc123]. If the context lacks the answer, reply exactly: Not in the document."
LLM_MODELS = ["meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen2.5-7B-Instruct", "mistralai/Mistral-7B-Instruct-v0.3", "google/gemma-2-9b-it", "HuggingFaceH4/zephyr-7b-beta"]
EMBED_MODELS = ["BAAI/bge-small-en-v1.5", "sentence-transformers/all-MiniLM-L6-v2", "intfloat/multilingual-e5-large"]
_MODEL_RE = re.compile(r"^[\w.-]{1,60}/[\w.:-]{1,80}$")
class _M:
    @staticmethod
    def match(s): return bool(s) and ".." not in s and _MODEL_RE.match(s)
MODEL_RE = _M()
class HFError(RuntimeError): pass

def _headers():
    k = keys.get("hf")
    if not k: raise HFError("Hugging Face token missing: paste it in the UI (or set HF_TOKEN)")
    return {"Authorization": f"Bearer {k}"}

def _check(r, what):
    if r.status_code in (401, 403): raise HFError(f"Hugging Face rejected the token for {what} (HTTP {r.status_code}); check the key and model access")
    if r.status_code == 404: raise HFError(f"Hugging Face model not found / not served by Inference Providers: {what}")
    if r.status_code >= 400: raise HFError(f"Hugging Face error {r.status_code} for {what}: {r.text[:200]}")

def chat(model, messages, system=SYSTEM, temperature=0.0, top_p=None, seed=0, max_tokens=300):
    if not MODEL_RE.match(model or ""): raise HFError(f"invalid Hugging Face model id {model!r} (expected org/name)")
    body = dict(model=model, max_tokens=max_tokens, temperature=max(temperature, 0.01) if temperature else 0.0, seed=seed,
                messages=([{"role": "system", "content": system}] if system else []) + messages)
    if top_p is not None and top_p < 1: body["top_p"] = top_p      # HF providers do not expose top_k
    try:
        r = httpx.post(CHAT_URL, json={**body, "logprobs": True, "top_logprobs": 5}, headers=_headers(), timeout=120)
        if r.status_code in (400, 422): r = httpx.post(CHAT_URL, json=body, headers=_headers(), timeout=120)   # provider without logprobs
    except httpx.HTTPError as e: raise HFError(f"Hugging Face request failed for {model}: {type(e).__name__}")
    _check(r, model)
    try: j = r.json(); u = j.get("usage") or {}; content = (j["choices"][0]["message"]["content"] or "").strip()
    except Exception: raise HFError(f"unexpected response shape from Hugging Face for {model}")
    return content, dict(input_tokens=u.get("prompt_tokens", 0), output_tokens=u.get("completion_tokens", 0), cost_usd=0.0, _logprobs=probs.from_response(j))

def answer(question, ctx_chunks, gen, history=None):
    ctx = "\n\n".join(f"[{c['chunk_id']}] {c.get('parent_text') or c['text']}" for c in ctx_chunks)
    msgs = (history or []) + [{"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {question}"}]
    text, usage = chat(gen.model, msgs, temperature=gen.temperature, top_p=gen.top_p, seed=gen.seed)
    tp = usage.pop("_logprobs", None)
    note = f"Real LLM ({gen.model} via Hugging Face): temperature/top_p applied by the provider; top_k is not supported and is ignored." + ("" if tp else " The provider did not return token probabilities for this model.")
    return dict(answer=text, abstained=bool(re.search(r"not in the (document|handbook)", text.lower())), trace=dict(candidates=[], seed=gen.seed, note=note, token_probs=tp, prob_summary=probs.summary(tp)), usage=usage)

def embed(model, texts):
    if not MODEL_RE.match(model or ""): raise HFError(f"invalid Hugging Face model id {model!r}")
    out = []
    for i in range(0, len(texts), 32):
        try: r = httpx.post(EMB_URL.format(model=model), json=dict(inputs=texts[i:i + 32]), headers=_headers(), timeout=120)
        except httpx.HTTPError as e: raise HFError(f"Hugging Face embedding request failed for {model}: {type(e).__name__}")
        _check(r, model)
        try: j = r.json()
        except Exception: raise HFError(f"non-JSON embedding response from Hugging Face for {model}")
        if not isinstance(j, list) or len(j) != len(texts[i:i + 32]): raise HFError(f"unexpected embedding response from Hugging Face for {model}: {str(j)[:120]}")
        out += j
    return out

class Helper:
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
        t, _ = chat(self.model, [{"role": "user", "content": f"Give {n} short search-query paraphrases of: {q}\nOne per line, no numbering."}], system="", max_tokens=120)
        return [q] + [l.strip("-•0123456789. ").strip() for l in t.splitlines() if l.strip()][:n - 1]
    def _hyp(self, q):
        t, _ = chat(self.model, [{"role": "user", "content": f"Write a 2-sentence plausible answer passage for: {q}"}], system="", max_tokens=120); return t
    _rel_cache: dict = {}
    def relevance(self, q, passage):
        key = (self.model, q, passage)
        if key not in self._rel_cache:
            t, _ = chat(self.model, [{"role": "user", "content": "Question: {q}\n\nPassage: {p}\n\nOn a scale from 0 (irrelevant) to 10 (contains the exact answer), how well does the passage answer the question? Reply with only the number.".format(q=q, p=passage[:1500])}], system="", max_tokens=6)
            m = re.search(r"\d+(?:\.\d+)?", t or ""); self._rel_cache[key] = min(10.0, float(m.group(0))) if m else 0.0
        return self._rel_cache[key]

