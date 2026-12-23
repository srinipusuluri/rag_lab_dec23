"""Sweep runner: grid over RagConfig paths x seeds x gold items. Writes results/<run_id>/."""
import hashlib, itertools, json, platform, sys, threading, time, uuid, subprocess
from importlib import metadata
from pathlib import Path
import numpy as np, pandas as pd, yaml
from ..config import RESULTS, DATA, ROOT
from ..hashing import config_hash, sha256_file
from ..schemas import RagConfig
from ..pipeline import run_rag, set_path, candidate_contexts
from ..registry import get_doc
from ..pipeline import ConfigError, ProviderError
from .gold import load_gold, FILES
from .metrics import evaluate_item
from . import stats

BINARY = {"hit@1", "hit@3", "hit@5", "em", "contains", "correct", "false_refusal", "abstained", "abstain_acc"}
TIMING_COLS = ["latency_ms", "cost_usd"]
RUNS: dict = {}
_run_lock = threading.Lock()

def apply_overrides(base: RagConfig, ov: dict) -> RagConfig:
    cfg = base; special = {}
    for p, v in ov.items():
        if p in ("loader", "llm", "chunker.overlap_pct"): special[p] = v; continue
        cfg = set_path(cfg, p, v)
    if "loader" in special:
        doc, lid = special["loader"].split("|"); cfg = set_path(set_path(cfg, "doc_ids", [doc]), "loader_id", lid)
    if "llm" in special:
        be, model = special["llm"].split("|", 1); cfg = set_path(set_path(cfg, "generation.backend", be), "generation.model", model)
    if "chunker.overlap_pct" in special:
        cfg = set_path(cfg, "chunker.overlap", int(round(cfg.chunker.size * special["chunker.overlap_pct"] / 100)))
    if cfg.chunker.overlap >= cfg.chunker.size: cfg = set_path(cfg, "chunker.overlap", max(cfg.chunker.size // 2, 0))
    if cfg.retrieval.method == "hierarchical" and cfg.chunker.strategy != "parent_child":
        cfg = set_path(cfg, "chunker.strategy", "parent_child")   # NOTE: hierarchical uses a different chunk set; disclosed in the paper
    return cfg

def expand_grid(base: RagConfig, grid: dict, max_configs=500):
    keys = list(grid); out = []
    for combo in itertools.product(*[grid[k] for k in keys]):
        ov = dict(zip(keys, combo)); cfg = apply_overrides(base, ov)
        label = " | ".join(f"{k.split('.')[-1]}={str(v).replace('|', ':').rstrip(':')}" for k, v in ov.items())
        out.append(dict(label=label, overrides=ov, config=cfg))
    labels = [o["label"] for o in out]
    assert len(set(labels)) == len(labels), "config labels must be unique"
    return out[:max_configs]

def load_experiments():
    return {f.stem: yaml.safe_load(open(f)) for f in sorted((ROOT / "experiments").glob("*.yaml"))}

def code_hash():
    h = hashlib.sha256()
    for p in sorted((ROOT / "backend" / "app").rglob("*.py")): h.update(p.read_bytes())
    return h.hexdigest()[:16]
CODE_HASH = code_hash()      # hashed when the process loaded the code, i.e. the code that actually ran (not what is on disk when the run ends)

def pkg_versions():
    names = ["fastapi", "pydantic", "numpy", "scipy", "scikit-learn", "pandas", "rank-bm25", "pypdf", "pdfplumber", "pdfminer.six", "python-docx",
             "beautifulsoup4", "lxml", "markdownify", "jsonpath-ng", "langchain-core", "langchain-text-splitters", "langgraph", "matplotlib"]
    out = {}
    for n in names:
        try: out[n] = metadata.version(n)
        except Exception: pass
    return out

def failure_metrics(item):
    """Metrics for a question whose pipeline call failed: every success metric is 0."""
    m = dict(answer_words=0.0, abstained=0.0, faithfulness=0.0, answer_relevance=0.0, correct=0.0)
    if item["answerable"]:
        m.update(em=0.0, f1=0.0, contains=0.0, false_refusal=0.0, mrr=0.0)
        for k in (1, 3, 5): m.update({f"hit@{k}": 0.0, f"recall@{k}": 0.0, f"ctx_precision@{k}": 0.0, f"ndcg@{k}": 0.0})
    else: m["abstain_acc"] = 0.0
    return m

def run_sweep(base, grid, split="all", seeds=(0,), max_configs=500, run_id=None, progress=None, name="custom", gold_name="v1", baseline=None, metrics=None):
    run_id = run_id or f"{name}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
    gold = load_gold(split, gold_name); cfgs = expand_grid(base, grid, max_configs); rows = []
    if baseline and baseline not in [c["label"] for c in cfgs]: raise ValueError(f"baseline {baseline!r} matches no config label; labels: {[c['label'] for c in cfgs][:6]}...")
    total = len(cfgs) * len(gold) * len(seeds); done = 0; t0 = time.time()
    for c in cfgs:
        cand_cache = {}
        for seed in seeds:
            cfg = set_path(c["config"], "generation.seed", seed)
            for item in gold:
                answer = ""
                try:
                    resp = run_rag(item["standalone"], cfg)
                    if item["id"] not in cand_cache: cand_cache[item["id"]] = candidate_contexts(item["standalone"], cfg)
                    m = evaluate_item(item, resp, cand_cache[item["id"]]); err = ""; answer = resp["answer"][:400]
                except ProviderError as e: m, err = failure_metrics(item), f"{type(e).__name__}: {e}"[:300]
                except ConfigError: raise      # misconfiguration (missing key, model not installed, ...) is systematic: abort instead of scoring garbage
                except Exception as e:         # transient failure: score it as a FAILURE (never silently drop the question) and record it
                    m, err = failure_metrics(item), f"{type(e).__name__}: {e}"[:300]
                rows.append(dict(label=c["label"], config_hash=config_hash(c["config"].model_dump()), seed=seed, qid=item["id"], qtype=item["type"], answerable=item["answerable"], error=err, answer=answer, **m))
                done += 1
                if progress: progress(done, total, time.time() - t0)
    df = pd.DataFrame(rows)
    d = RESULTS / run_id; d.mkdir(parents=True, exist_ok=True)
    df[["label", "seed", "qid"] + [c for c in TIMING_COLS if c in df]].to_csv(d / "timings.csv", index=False)   # non-deterministic columns kept apart
    df = df.drop(columns=[c for c in TIMING_COLS if c in df])
    df.to_csv(d / "per_question.csv", index=False)
    summ = summarize(df); summ.to_csv(d / "summary.csv", index=False)
    labels = list(dict.fromkeys(df.label))
    if baseline and baseline not in labels: raise ValueError(f"baseline {baseline!r} matches no config label; labels are: {labels[:6]}...")
    base_label = baseline or labels[0]
    sig = significance(df, base_label, **({"metrics": tuple(metrics)} if metrics else {})); pd.DataFrame(sig).to_csv(d / "significance.csv", index=False)
    from ..retrieval.retrievers import SYN
    manifest = dict(run_id=run_id, name=name, created=time.strftime("%Y-%m-%dT%H:%M:%S"), split=split, seeds=list(seeds), n_items=len(gold),
        baseline=base_label, significance_metrics=list(metrics) if metrics else None, n_errors=int((df["error"].fillna("") != "").sum()), configs=[dict(label=c["label"], hash=config_hash(c["config"].model_dump()), config=c["config"].model_dump()) for c in cfgs],
        gold_set=gold_name, gold_sha256=sha256_file(DATA / "gold" / FILES[gold_name]), corpus_docs={d: get_doc(d)["sha256"] for c in cfgs[:1] for d in c["config"].doc_ids},
        synonym_table_sha256=hashlib.sha256(json.dumps(SYN, sort_keys=True).encode()).hexdigest()[:16], code_sha256=CODE_HASH,
        python=sys.version.split()[0], platform=platform.platform(), bootstrap_seed=1234, packages=pkg_versions(),
        llm_backends=sorted({f"{c['config'].generation.backend}:{c['config'].generation.model}".rstrip(":") for c in cfgs}),
        embeddings=sorted({c["config"].retrieval.embedding for c in cfgs}),
        ollama_models={k: dict(digest=v.get("digest"), size_gb=round(v["size"] / 1e9, 2), params=v.get("params")) for k, v in __import__("app.generation.ollama_llm", fromlist=["x"]).tags().items()
                       if any(k in (c["config"].generation.model, c["config"].retrieval.embedding.split(":", 1)[-1]) for c in cfgs)},
        elapsed_s=round(time.time() - t0, 1))
    (d / "manifest.json").write_text(json.dumps(manifest, indent=2))
    from .exports import write_exports; write_exports(d, df, summ, sig, manifest)
    return run_id

def summarize(df):
    mets = [c for c in df.columns if c not in ("label", "config_hash", "seed", "qid", "qtype", "answerable", "error", "answer")]
    out = []
    for label, g in df.groupby("label", sort=False):
        row = dict(label=label, config_hash=g["config_hash"].iloc[0], n_errors=int((g["error"].fillna("") != "").sum()), n=g["qid"].nunique(), n_answerable=g[g.answerable]["qid"].nunique(), n_unanswerable=g[~g.answerable]["qid"].nunique())
        per_q = g.groupby("qid")[mets].mean(numeric_only=True)    # average seeds first, then bootstrap across questions
        for m in mets:
            x = per_q[m].dropna().values            # each metric is computed over the questions where it is defined
            mean, lo, hi = stats.bootstrap_ci(x) if len(x) else (np.nan,) * 3
            row[m], row[m + "_lo"], row[m + "_hi"] = mean, lo, hi
        if g.seed.nunique() > 1 and "f1" in g: row["f1_seed_std"] = float(g.groupby("seed")["f1"].mean().std())
        out.append(row)
    return pd.DataFrame(out)

def significance(df, base_label, metrics=("hit@3", "mrr", "f1", "contains", "abstain_acc")):
    labels = list(dict.fromkeys(df.label)); rows = []
    for m in metrics:
        if m not in df: continue
        pq = df.groupby(["label", "qid"])[m].mean().unstack(0)
        if base_label not in pq: continue
        ps, tmp = [], []
        for l in labels:
            if l == base_label: continue
            ok = pq[[base_label, l]].dropna(); a, b = ok[l].values, ok[base_label].values
            if len(ok) == 0: continue
            binary = m in BINARY and set(np.unique(np.concatenate([a, b]))) <= {0.0, 1.0}
            p = stats.paired_test(a, b, binary=binary); d, lo, hi = stats.delta_ci(a, b)
            tmp.append(dict(a=l, b=base_label, metric=m, n=len(ok), delta=d, ci_lo=lo, ci_hi=hi, p=p, test="mcnemar" if binary else "permutation")); ps.append(p)
        if ps:
            for r, adj in zip(tmp, stats.holm(ps)): r["p_holm"] = adj
            rows += tmp
    return rows

def start_background(req_name, base, grid, split, seeds, max_configs, gold_name="v1", baseline=None, metrics=None):
    if not _run_lock.acquire(blocking=False): raise RuntimeError("another eval run is in progress")
    run_id = f"{req_name}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
    if len(RUNS) > 50:
        for k in [k for k, v in RUNS.items() if v["status"] != "running"][:25]: RUNS.pop(k, None)
    RUNS[run_id] = dict(status="running", done=0, total=0, eta_s=None)
    def prog(d, t, el): RUNS[run_id].update(done=d, total=t, eta_s=round(el / d * (t - d), 1))
    def work():
        try:
            run_sweep(base, grid, split, seeds, max_configs, run_id, prog, req_name, gold_name, baseline, metrics); RUNS[run_id]["status"] = "done"
        except Exception as e: RUNS[run_id].update(status="error", error=f"{type(e).__name__}: {e}")
        finally: _run_lock.release()
    threading.Thread(target=work, daemon=True).start()
    return run_id
