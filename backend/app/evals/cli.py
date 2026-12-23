"""python -m app.evals.cli e1_loaders [e2_chunking ...]  (or 'all')"""
import sys, time
from . import runner
from ..schemas import RagConfig
def main(names):
    if names == ["memory"]:
        from .memory_eval import run; print("memory:", run()); return
    exps = runner.load_experiments()
    names = list(exps) if names == ["all"] or not names else names
    if "all" in sys.argv[1:]:
        from .memory_eval import run; print("memory:", run())
    for n in names:
        e = exps[n]; base = runner.apply_overrides(RagConfig(), e.get("base", {})); t = time.time()
        try:
            from ..pipeline import validate_providers
            for c in runner.expand_grid(base, e["grid"]): validate_providers(c["config"])
        except Exception as ex:
            print(f"{n}: SKIPPED — {ex}"); continue
        rid = runner.run_sweep(base, e["grid"], e.get("split", "all"), e.get("seeds", [0]), name=n, gold_name=e.get("gold", "v1"), baseline=e.get("baseline"), metrics=e.get("metrics"))
        print(f"{n}: {rid} ({time.time()-t:.1f}s)")
if __name__ == "__main__": main(sys.argv[1:])
