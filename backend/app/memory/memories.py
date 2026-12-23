"""Memory types for the LangGraph demo. Each type decides what 'view' of past conversation the query rewriter sees."""
import re
from ..retrieval.indexes import tok

TYPES = ["none", "window", "buffer", "summary", "entity", "semantic", "combo"]
EXPLAIN = {
 "none": "Stateless: every turn is independent. Follow-ups like 'the second one' cannot be resolved. 0 extra tokens.",
 "window": "Keeps only the last k turns (LangChain trim_messages / ConversationBufferWindowMemory). Cheap and bounded, but forgets anything older than k turns.",
 "buffer": "Keeps the whole transcript (ConversationBufferMemory). Perfect recall, but token cost grows every turn.",
 "summary": "Keeps a running compressed summary (ConversationSummaryMemory). Bounded size, but lossy: enumerations and exact wording are dropped, so ordinals fail.",
 "entity": "Tracks structured facts: last enumerated list, last topic, named entities (ConversationEntityMemory). Compact and precise for referring expressions.",
 "semantic": "Long-term memory in a LangGraph Store (namespace per user, persists ACROSS threads); facts are looked up by namespace (no vector index in this demo). Remembers user facts like 'I'm on the Electronics team'.",
 "combo": "Window + entity + semantic together: what a production agent typically uses.",
}
ORD = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "fourth": 3, "4th": 3, "last": -1}
LIST_RE = re.compile(r"\b[Tt]he ([A-Z][a-z]+) team")

def extract_list(text):
    out = []
    for m in LIST_RE.finditer(text or ""):
        n = m.group(1) + " team"
        if n not in out: out.append(n)
    return out if len(out) >= 2 else []

def empty_mem():
    return dict(turns=[], summary="", last_list=[], last_topic="", entities={})

def update_memory(mem, q, answer, context_text, mtype, window_k=2):
    """Pure function: returns new mem dict after a turn."""
    mem = dict(mem); mem["turns"] = mem["turns"] + [dict(q=q, a=answer, lst=extract_list(answer + " " + context_text))]  # offline mock answers are single sentences, so the cited context stands in for a synthesized LLM answer
    if mtype in ("entity", "combo"):
        lst = extract_list(answer + " " + context_text)  # entity memory also mines retrieved context
        if lst: mem["last_list"] = lst
        mem["last_topic"] = q
        ents = dict(mem["entities"])
        for e in re.findall(r"\b(?:Mr\.|Room|Regional)?\s?[A-Z][a-z]+(?: [A-Z][a-z]+)*(?: \d+)?", answer):
            if len(e) > 3 and e.lower() not in ("the", "there", "each", "only", "members"): ents[e.strip()] = ents.get(e.strip(), 0) + 1
        mem["entities"] = ents
    if mtype == "summary":
        mem["summary"] = (mem["summary"] + f" | Q: {q} A: {answer.split('.')[0][:80]}")[-400:]
    return mem

def view(mem, mtype, window_k=2):
    """What the rewriter may see for this memory type."""
    v = dict(last_question="", last_list=[], summary="", facts=[])
    turns = mem["turns"]
    if mtype == "none": return v
    if mtype in ("window", "combo"): turns = turns[-window_k:]
    if mtype in ("window", "buffer", "combo"):
        v["last_question"] = turns[-1]["q"] if turns else ""
        for t in reversed(turns):
            if t["lst"]: v["last_list"] = t["lst"]; break
    if mtype == "summary":
        v["summary"] = mem["summary"]
        last = mem["summary"].split("| Q:")[-1] if mem["summary"] else ""
        v["last_question"] = last.split(" A:")[0].strip()
    if mtype in ("entity", "combo"):
        v["last_list"] = mem["last_list"] or v["last_list"]
        v["last_question"] = mem["last_topic"] or v["last_question"]
    return v

def rewrite(question, v, facts):
    """Deterministic offline coreference rewriter. Returns (rewritten, note)."""
    q, notes = question, []
    m = re.search(r"\b(the )?(first|second|third|fourth|last|1st|2nd|3rd|4th)( one)?\b", q, re.I)
    if m and v["last_list"]:
        idx = ORD[m.group(2).lower()]
        try: q = q[:m.start()] + "the " + v["last_list"][idx] + q[m.end():]; notes.append(f"ordinal→{v['last_list'][idx]}")
        except IndexError: pass
    if re.search(r"\bmy (team|sub-?team)\b", q, re.I) and facts:
        team = next((f["value"] for f in facts if f["key"] == "user_team"), None)
        if team: q = re.sub(r"\bmy (team|sub-?team)\b", f"the {team}", q, flags=re.I); notes.append(f"semantic memory→{team}")
    elliptical = re.search(r"\b(it|they|them|that|those|this|its|their)\b", q, re.I) or q.lower().startswith(("and ", "what about", "how about")) or len(tok(q)) <= 3
    if elliptical and v["last_question"] and not notes:
        q = f"{q} {v['last_question']}"; notes.append("appended previous question")
    return q, "; ".join(notes) or "unchanged"

def state_tokens(mem, mtype, window_k=2):
    v = view(mem, mtype, window_k)
    return len((" ".join(t["q"] + " " + t["a"] for t in (mem["turns"][-window_k:] if mtype == "window" else mem["turns"] if mtype in ("buffer", "combo") else []))).split()) \
        + len(v["summary"].split()) + len(" ".join(v["last_list"]).split())
