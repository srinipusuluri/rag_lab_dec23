"""Token-probability extraction for real LLM backends (when the provider returns logprobs)."""
import math
def _p(lp): return math.exp(lp) if lp is not None else None

def from_response(j):
    """Accepts Ollama (>=0.12.11: top-level message logprobs) or OpenAI-style (choices[0].logprobs.content) payloads.
    Returns list of dict(token, p, alts=[[token, p], ...]) or None when the server returned none."""
    items = None
    if isinstance(j.get("logprobs"), list): items = j["logprobs"]
    elif isinstance(j.get("message"), dict) and isinstance(j["message"].get("logprobs"), list): items = j["message"]["logprobs"]
    else:
        try: items = j["choices"][0]["logprobs"]["content"]
        except (KeyError, IndexError, TypeError): items = None
    if not items: return None
    out = []
    for it in items:
        alts = [[a.get("token", ""), round(_p(a.get("logprob")) or 0, 6)] for a in (it.get("top_logprobs") or [])]
        lp = it.get("logprob"); out.append(dict(token=it.get("token", ""), p=_p(lp) or 0.0, lp=lp, alts=alts))
    return out

def summary(tp):
    lps = [t["lp"] for t in (tp or []) if t.get("lp") is not None]
    if not lps: return None
    ps = [math.exp(x) for x in lps]
    return dict(n_tokens=len(lps), mean_p=round(sum(ps) / len(ps), 4), min_p=float(f"{min(ps):.3g}"), perplexity=round(math.exp(-sum(lps) / len(lps)), 3))
