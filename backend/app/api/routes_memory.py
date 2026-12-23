from ..pipeline import ConfigError
from fastapi import APIRouter, HTTPException
from ..schemas import MemoryChatRequest, MemoryDemoRequest
from ..memory import graph as G, memories as M
r = APIRouter(prefix="/api/memory")
@r.post("/chat")
def chat(req: MemoryChatRequest):
    try: return G.chat(req.thread_id, req.user_id, req.message, req.memory_type, req.window_k, req.rag_config)
    except ConfigError as e: raise HTTPException(400, str(e))
@r.get("/graph")
def graph():
    g = G.graph.get_graph()
    return dict(mermaid=g.draw_mermaid(), nodes=[n for n in g.nodes], edges=[dict(source=e.source, target=e.target, conditional=e.conditional) for e in g.edges])
@r.get("/types")
def types(): return dict(types=M.TYPES, explanations=M.EXPLAIN, scripts={k: dict(label=v["label"], turns=v["turns"]) for k, v in G.SCRIPTS.items()})
@r.get("/threads/{tid}/state")
def state(tid: str): return G.thread_state(tid)
@r.get("/threads/{tid}/history")
def hist(tid: str): return G.history(tid)
@r.post("/threads/{tid}/reset")
def reset(tid: str): G.reset(tid); return dict(ok=True)
@r.post("/demo")
def demo(req: MemoryDemoRequest):
    if req.script_id not in G.SCRIPTS: raise HTTPException(404, "unknown script")
    try: return G.run_demo(req.script_id, req.memory_types, req.rag_config)
    except ConfigError as e: raise HTTPException(400, str(e))
