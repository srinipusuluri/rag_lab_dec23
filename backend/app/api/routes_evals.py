import io, json, re, zipfile
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
import pandas as pd
from ..schemas import EvalRunRequest
from ..config import RESULTS
from ..evals.gold import load_gold, FILES
from ..evals import runner
from ..schemas import RagConfig
from ..pipeline import ConfigError, validate_providers
r = APIRouter(prefix="/api/evals")
@r.get("/gold")
def gold(split: str = "all", name: str = "v1"):
    if name not in FILES or split not in ("all", "dev", "test"): raise HTTPException(400, "unknown gold set or split")
    return load_gold(split, name)
@r.get("/experiments")
def experiments(): return runner.load_experiments()
@r.post("/run")
def run(req: EvalRunRequest):
    base, grid, name, gname, baseline, metrics = req.base, req.grid, "custom", "v1", None, None
    if req.experiment_id:
        e = runner.load_experiments().get(req.experiment_id)
        if not e: raise HTTPException(404, "unknown experiment")
        base = runner.apply_overrides(RagConfig(), e.get("base", {})); grid = e["grid"]; name = req.experiment_id
        req.seeds = e.get("seeds", req.seeds); req.split = e.get("split", req.split); gname = e.get("gold", "v1"); baseline = e.get("baseline"); metrics = e.get("metrics")
    try:
        for c in runner.expand_grid(base, grid, req.max_configs): validate_providers(c["config"])   # paths, values AND provider availability
    except (ConfigError, ValueError, KeyError, AssertionError) as ex: raise HTTPException(400, f"invalid grid: {ex}")
    try: return dict(run_id=runner.start_background(name, base, grid, req.split, req.seeds, req.max_configs, gname, baseline, metrics))
    except RuntimeError as ex: raise HTTPException(409, str(ex))
@r.get("/runs")
def runs():
    ids = sorted([p.name for p in RESULTS.glob("*") if (p / "manifest.json").exists()], reverse=True)
    return [dict(run_id=i, status="done") for i in ids] + [dict(run_id=k, **v) for k, v in runner.RUNS.items() if v["status"] != "done"]
RID = re.compile(r"^[A-Za-z0-9_-]+$")
def _rid(rid):
    if not RID.match(rid): raise HTTPException(400, "bad run id")
    return rid
@r.get("/runs/{rid}")
def status(rid: str):
    _rid(rid)
    if rid in runner.RUNS and runner.RUNS[rid]["status"] != "done": return dict(run_id=rid, **runner.RUNS[rid])
    if (RESULTS / rid / "manifest.json").exists(): return dict(run_id=rid, status="done")
    raise HTTPException(404)
def _clean(df): return json.loads(df.to_json(orient="records"))
@r.get("/runs/{rid}/results")
def results(rid: str):
    d = RESULTS / _rid(rid)
    if not (d / "summary.csv").exists(): raise HTTPException(404, "results not ready")
    summ = pd.read_csv(d / "summary.csv"); per = pd.read_csv(d / "per_question.csv")
    return dict(manifest=json.loads((d / "manifest.json").read_text()), summary=_clean(summ), significance=_clean(pd.read_csv(d / "significance.csv")) if (d / "significance.csv").stat().st_size > 5 else [],
                per_question=_clean(per.groupby(["label", "qid", "qtype"], as_index=False).mean(numeric_only=True)))
@r.get("/runs/{rid}/export")
def export(rid: str, fmt: str = "zip"):
    d = RESULTS / _rid(rid)
    if not (d / "manifest.json").exists(): raise HTTPException(404, "unknown run")
    if fmt == "csv": return Response((d / "summary.csv").read_text(), media_type="text/csv")
    if fmt == "latex": return Response((d / "tables" / "summary.tex").read_text(), media_type="text/plain")
    if fmt == "json": return Response((d / "manifest.json").read_text(), media_type="application/json")
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for p in d.rglob("*"):
            if p.is_file(): z.write(p, p.relative_to(d))
    return Response(b.getvalue(), media_type="application/zip")
