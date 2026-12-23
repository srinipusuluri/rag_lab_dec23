"""LangGraph pipeline: load_memory → rewrite_query → retrieve → generate → update_memory (checkpointed per thread_id)."""
import operator, time, re
from typing import Annotated, Any, TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from . import memories as M
from ..schemas import RagConfig
from ..pipeline import run_rag

class MemState(TypedDict, total=False):
    question: str; memory_type: str; window_k: int; user_id: str; rag_config: dict
    mem: dict; view: dict; facts: list; rewritten_query: str; rewrite_note: str
    retrieved_ids: list; answer: str; ctx_text: str; resp: dict
    trace: Annotated[list, operator.add]

saver = InMemorySaver(); store = InMemoryStore()

def _t(node, t0, **kw): return [dict(node=node, ms=round((time.perf_counter() - t0) * 1000, 2), **kw)]

def load_memory(s):
    t0 = time.perf_counter(); mt = s["memory_type"]; mem = s.get("mem") or M.empty_mem()
    facts = []
    if mt in ("semantic", "combo"):
        items = store.search(("mem", s["user_id"]), limit=20)
        facts = [i.value for i in items]
    v = M.view(mem, mt, s.get("window_k", 2))
    return dict(mem=mem, view=v, facts=facts, trace=_t("load_memory", t0, out=f"{len(mem['turns'])} turns, {len(facts)} facts"))

def rewrite_query(s):
    t0 = time.perf_counter(); q, note = M.rewrite(s["question"], s["view"], s["facts"])
    return dict(rewritten_query=q, rewrite_note=note, trace=_t("rewrite_query", t0, out=q, note=note))

def route(s): return "has_memory" if s["memory_type"] != "none" and s["mem"]["turns"] or s["facts"] else "no_memory"

def retrieve_generate(s):  # retrieve + generate share one RAG call; timings split from its response
    t0 = time.perf_counter(); q = s.get("rewritten_query") or s["question"]
    resp = run_rag(q, RagConfig(**s["rag_config"]))
    tm = resp["timings_ms"]
    return dict(resp=resp, answer=resp["answer"], ctx_text=" ".join(r["text"] for r in resp["retrieved"]),
                trace=[dict(node="retrieve", ms=tm["retrieve"], out=f"{len(resp['retrieved'])} chunks"), dict(node="generate", ms=tm["generate"], out=resp["answer"][:80])])

def update_memory(s):
    t0 = time.perf_counter(); mt = s["memory_type"]
    mem = M.update_memory(s["mem"], s["question"], s["answer"], s["ctx_text"], mt if mt != "window" else "buffer", s.get("window_k", 2)) if mt != "none" else s["mem"]
    m = re.search(r"\b(?:i'm|i am)\s+(?:on|in|part of)\s+the\s+(build|code|electronics|outreach)\b", s["question"], re.I)
    if m and mt in ("semantic", "combo"):
        store.put(("mem", s["user_id"]), "user_team", dict(key="user_team", value=m.group(1).capitalize() + " team", text=s["question"]))
    return dict(mem=mem, trace=_t("update_memory", t0, out=f"{len(mem['turns'])} turns stored"))

def build_graph():
    g = StateGraph(MemState)
    for n, f in [("load_memory", load_memory), ("rewrite_query", rewrite_query), ("retrieve_generate", retrieve_generate), ("update_memory", update_memory)]:
        g.add_node(n, f)
    g.add_edge(START, "load_memory")
    g.add_conditional_edges("load_memory", route, {"has_memory": "rewrite_query", "no_memory": "retrieve_generate"})
    g.add_edge("rewrite_query", "retrieve_generate"); g.add_edge("retrieve_generate", "update_memory"); g.add_edge("update_memory", END)
    return g.compile(checkpointer=saver, store=store)

graph = build_graph()

def chat(thread_id, user_id, message, memory_type, window_k, rag_config: RagConfig):
    cfg = {"configurable": {"thread_id": thread_id}}
    prev = graph.get_state(cfg).values
    inp = dict(question=message, memory_type=memory_type, window_k=window_k, user_id=user_id, rag_config=rag_config.model_dump(),
               mem=prev.get("mem"), rewritten_query="", trace=[])
    # trace is cumulative via operator.add; reset by diffing
    n0 = len(prev.get("trace", []))
    out = graph.invoke(inp, cfg)
    st = graph.get_state(cfg)
    return dict(answer=out["answer"], rewritten_query=out["rewritten_query"] or message, rewrite_note=out.get("rewrite_note", "skipped (no memory/history)"),
                node_trace=out["trace"][n0:], memory_view=dict(view=out["view"], turns=out["mem"]["turns"], summary=out["mem"]["summary"], last_list=out["mem"]["last_list"],
                last_topic=out["mem"]["last_topic"], entities=out["mem"]["entities"], long_term=[i.value for i in store.search(("mem", user_id), limit=20)],
                state_tokens=M.state_tokens(out["mem"], memory_type, window_k)), checkpoint_id=st.config["configurable"]["checkpoint_id"],
                retrieved=[dict(chunk_id=r["chunk_id"], section=None, text=r["text"]) for r in out["resp"]["context"]])

def history(thread_id):
    cfg = {"configurable": {"thread_id": thread_id}}
    return [dict(checkpoint_id=h.config["configurable"]["checkpoint_id"], step=h.metadata.get("step"), next=list(h.next),
                 values={k: (v if k in ("question", "rewritten_query", "answer", "memory_type") else "…") for k, v in h.values.items() if k in ("question", "rewritten_query", "answer", "memory_type")}) for h in graph.get_state_history(cfg)]

def thread_state(thread_id):
    v = graph.get_state({"configurable": {"thread_id": thread_id}}).values
    return {k: v[k] for k in v if k not in ("resp", "ctx_text")}

def reset(thread_id): saver.delete_thread(thread_id)
def reset_store(user_id):
    for i in store.search(("mem", user_id), limit=100): store.delete(("mem", user_id), i.key)

SCRIPTS = {
 "ordinal": dict(label="Ordinal follow-up", turns=["What sub-teams are there?", "What does the second one do?"], expect="Code team"),
 "elliptical": dict(label="Elliptical follow-up", turns=["When are meetings?", "And the extra session?"], expect="meetings", field="rewritten"),
 "pronoun": dict(label="Pronoun follow-up", turns=["How much are yearly dues?", "Who can waive them?"], expect="dues", field="rewritten"),
 "long_range": dict(label="Long-range reference (4 turns)", turns=["What sub-teams are there?", "How much are yearly dues?", "When are meetings?", "What does the second one do?"], expect="Code team"),
 "cross_thread": dict(label="Cross-thread user fact", turns=["Remember I'm on the Electronics team.", "What does my team handle?"], expect="Electronics", cross_thread=True),
}
def run_demo(script_id, types, rag_config: RagConfig, window_k=1):
    sc = SCRIPTS[script_id]; out = []
    rag_config = rag_config.model_copy(deep=True); rag_config.generation.max_sentences = max(rag_config.generation.max_sentences, 5); rag_config.retrieval.k = min(rag_config.retrieval.k, 3)
    for mt in types:
        uid = f"demo-{script_id}-{mt}"; reset_store(uid); rows = []
        for i, msg in enumerate(sc["turns"]):
            tid = f"demo-{script_id}-{mt}" + (f"-{i}" if sc.get("cross_thread") else "")
            reset(tid) if i == 0 else None
            r = chat(tid, uid, msg, mt, window_k, rag_config)
            rows.append(dict(turn=i + 1, user=msg, rewritten_query=r["rewritten_query"], answer=r["answer"][:200], note=r["rewrite_note"]))
        last = rows[-1]; hay = last["rewritten_query"] if sc.get("field") == "rewritten" else last["rewritten_query"] + " " + last["answer"]
        ok = sc["expect"].lower() in hay.lower()
        out.append(dict(memory_type=mt, turns=rows, correct=ok, state_tokens=r["memory_view"]["state_tokens"]))
    return dict(script=dict(id=script_id, **{k: v for k, v in sc.items() if k != "turns"}, turns=sc["turns"]), by_type=out)
