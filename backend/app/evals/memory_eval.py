"""Memory evaluation on RAW follow-ups (no oracle de-contextualisation): replay the history, then the follow-up, through
the LangGraph app under each memory type. Scores retrieval (hit@3 on the retrieved context) and answer (contains)."""
import json, time
import pandas as pd
from ..config import DATA, RESULTS
from ..schemas import RagConfig, GenCfg, RetrievalCfg, ChunkerCfg
from ..memory import graph as G
from .gold import load_gold
from .metrics import retrieval_metrics, contains
from ..hashing import sha256_file

TYPES = ["none", "window", "buffer", "summary", "entity", "semantic", "combo"]
CFG = RagConfig(loader_id="pdf_pdfplumber_font", chunker=ChunkerCfg(size=300, overlap=40), retrieval=RetrievalCfg(k=3),
                generation=GenCfg(abstain_threshold=0.0, max_sentences=3))

def run(window_k=1):
    rows = []
    fu = [g for g in load_gold() if g["type"] == "followup"]
    convs = [json.loads(l) for l in open(DATA / "gold" / "conversations_sample_v1.jsonl")]
    for mt in TYPES:
        for g in fu:
            tid, uid = f"mev-{g['id']}-{mt}", f"mev-{g['id']}-{mt}"; G.reset(tid); G.reset_store(uid)
            for h in g["history"]: G.chat(tid, uid, h, mt, window_k, CFG)
            r = G.chat(tid, uid, g["question"], mt, window_k, CFG)
            rm = retrieval_metrics([x["text"] for x in r["retrieved"]], g["supporting_spans"], ks=(3,))
            golds = [g["answer"]] + g["aliases"]
            rows.append(dict(memory_type=mt, set="gold_followups", id=g["id"], hit3=rm["hit@3"], contains=float(any(contains(r["answer"], x) for x in golds)),
                             rewrite_ok=float("nan"), state_tokens=r["memory_view"]["state_tokens"]))
        for c in convs:
            uid = f"mev-{c['id']}-{mt}"; G.reset_store(uid); r = None
            for i, t in enumerate(c["turns"]):
                tid = f"mev-{c['id']}-{mt}" + (f"-{i}" if t.get("new_thread") else "")
                if i == 0: G.reset(tid)
                r = G.chat(tid, uid, t["user"], mt, window_k, CFG)
                if t.get("expect"): ok = t["expect"].lower() in r["rewritten_query"].lower()     # rewrite success: antecedent recovered
            rows.append(dict(memory_type=mt, set="conversations", id=c["id"], hit3=float("nan"), contains=float("nan"), rewrite_ok=float(ok), state_tokens=r["memory_view"]["state_tokens"]))
    df = pd.DataFrame(rows)
    rid = f"memory-{time.strftime('%Y%m%d-%H%M%S')}"; d = RESULTS / rid; d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / "per_item.csv", index=False)
    s = df.groupby(["memory_type", "set"]).agg(n=("id", "count"), hit3=("hit3", "mean"), answer_contains=("contains", "mean"), rewrite_ok=("rewrite_ok", "mean"), state_tokens=("state_tokens", "mean")).reset_index()
    s["memory_type"] = pd.Categorical(s.memory_type, TYPES); s = s.sort_values(["set", "memory_type"]); s.to_csv(d / "summary.csv", index=False)
    (d / "manifest.json").write_text(json.dumps(dict(run_id=rid, kind="memory", window_k=window_k, config=CFG.model_dump(), gold_sha256=sha256_file(DATA / "gold" / "gold_v1.jsonl"),
        conversations_sha256=sha256_file(DATA / "gold" / "conversations_sample_v1.jsonl"), note="Deterministic regex rewriter; extractive generator; n is tiny (4 gold follow-ups, 6 scripted conversations)."), indent=2))
    return rid
