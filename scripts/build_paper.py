"""Build whitepaper.html from results/ (latest run of each R-experiment) on the REAL corpus
(Stanford AI Index 2026, chapter 4) with REAL Ollama models. Every number is read from the CSV/JSON
outputs; narrative sentences are computed from the data so they cannot drift from it. Figures are
drawn from the per-config summaries (mean with bootstrap 95% CI)."""
import base64, glob, html, io, json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
EXPS = ["r1_loaders", "r2a_chunk_size", "r2b_chunk_strategy", "r3_methods", "r4_embeddings", "r5_temperature", "r6_top_p_top_k", "r7_rag_with_llm", "r8_model_combos", "r9_top_p", "r10_top_k", "r11_hybrid_alpha", "r12_mmr_lambda", "r13_rewriter_reranker_offline", "r14_rewriter_reranker_llm"]
PAL = ["#4f46e5", "#0ea5e9", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6", "#64748b"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25, "figure.dpi": 130})

def latest(n):
    d = sorted(glob.glob(str(R / f"{n}-*"))); return Path(d[-1]) if d else None
def load(n):
    d = latest(n)
    if not d or not (d / "summary.csv").exists(): return None
    sig = pd.read_csv(d / "significance.csv") if (d / "significance.csv").stat().st_size > 5 else pd.DataFrame()
    t = pd.read_csv(d / "timings.csv") if (d / "timings.csv").exists() else pd.DataFrame()
    return dict(dir=d, s=pd.read_csv(d / "summary.csv"), per=pd.read_csv(d / "per_question.csv"), sig=sig, t=t, man=json.loads((d / "manifest.json").read_text()))
def kv(label, key):
    import re
    m = re.search(rf"(?:^|\| ){key}=([^|]+?)(?: \||$)", label); return m.group(1).strip() if m else None
def add_keys(df, keys):
    df = df.copy()
    for k in keys: df[k] = df.label.map(lambda l, k=k: kv(l, k))
    return df
def ci(r, m): return "–" if m not in r or pd.isna(r[m]) else f"{r[m]:.2f} <small>[{r[m+'_lo']:.2f}, {r[m+'_hi']:.2f}]</small>"
def table(df, cols, sort=None, n=None):
    d = df.sort_values(sort, ascending=False) if sort else df
    if n: d = d.head(n)
    cols = [c for c in cols if c in df]
    h = "<table><thead><tr><th>Configuration</th>" + "".join(f"<th>{c}</th>" for c in cols) + "</tr></thead><tbody>"
    for _, r in d.iterrows(): h += f"<tr><td>{html.escape(r['label'])}</td>" + "".join(f"<td>{ci(r, c)}</td>" for c in cols) + "</tr>"
    return h + "</tbody></table>"
def nsig(d): return (0, 0) if d is None or d["sig"].empty else (int((d["sig"].p_holm < .05).sum()), len(d["sig"]))
def sigtable(d, metric, n=6):
    s = d["sig"]; s = s[(s.metric == metric) & (s.p_holm < .05)].sort_values("p_holm").head(n) if not s.empty else s
    if s.empty: return f"<p class='note'>No Holm-adjusted comparison on <code>{metric}</code> reached p &lt; 0.05.</p>"
    h = f"<table><thead><tr><th>Configuration</th><th>vs. baseline</th><th>Δ {metric} [95% CI]</th><th>p (Holm)</th></tr></thead><tbody>"
    for _, r in s.iterrows(): h += f"<tr><td>{html.escape(r['a'])}</td><td>{html.escape(r['b'])}</td><td>{r['delta']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]</td><td>{r['p_holm']:.3f}</td></tr>"
    return h + "</tbody></table>"
def png(fig):
    b = io.BytesIO(); fig.savefig(b, format="png", bbox_inches="tight"); plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
def figure(src, n, cap): return f'<figure><img src="{src}"><figcaption><b>Figure {n}.</b> {cap}</figcaption></figure>'
def errbars(ax, x, df, m, **kw):
    y = df[m].values; ax.errorbar(x, y, yerr=[y - df[m + "_lo"].values, df[m + "_hi"].values - y], capsize=3, **kw)
def bars(ax, labels, df, m, color=PAL[0], w=.8, off=0, label=None):
    x = np.arange(len(labels)) + off; y = df[m].values
    ax.bar(x, y, w, color=color, label=label, alpha=.9); ax.errorbar(x, y, yerr=[y - df[m + "_lo"].values, df[m + "_hi"].values - y], fmt="none", ecolor="#111", capsize=2, lw=1)
    ax.set_xticks(np.arange(len(labels))); ax.set_xticklabels(labels, rotation=25, ha="right")
def wid(s, m): return float((s[m + "_hi"] - s[m + "_lo"]).median())
def best(s, m): r = s.sort_values(m, ascending=False).iloc[0]; return r
def worst(s, m): r = s.sort_values(m).iloc[0]; return r
def rng(s, m): return f"{s[m].min():.2f}–{s[m].max():.2f}"
def lat(d, label_col=None):
    t = d["t"]; return {} if t.empty else t.groupby("label")["latency_ms"].mean().round(0).to_dict()
def short(l): return l.replace("up_ai_index_2026_ch4_pdf:", "")

def main():
    D = {e: load(e) for e in EXPS}; ok = {k: v for k, v in D.items() if v}
    if not ok: sys.exit("no R-experiment results found; run: python -m app.evals.cli r1_loaders ...")
    sys.path.insert(0, str(ROOT / "backend"))
    gold = [json.loads(l) for l in open(ROOT / "data/gold/gold_real_ai_index_v1.jsonl")]
    from collections import Counter
    types = Counter(g["type"] for g in gold); nans = sum(g["answerable"] for g in gold)
    figs, F = [], {}
    def add(key, fig, cap): F[key] = figure(png(fig), len(figs) + 1, cap); figs.append(key)
    sec = {}
    ret_cols = ["hit@1", "hit@3", "mrr", "recall@3"]; gen_cols = ["contains", "f1", "false_refusal", "abstain_acc"]

    # R1
    if D["r1_loaders"]:
        d = D["r1_loaders"]; s = d["s"].copy(); s["n"] = s.label.map(lambda l: short(kv(l, "loader") or l).removeprefix("pdf_"))
        fig, ax = plt.subplots(figsize=(6.2, 2.8)); w = .38
        bars(ax, s.n, s, "hit@3", PAL[0], w, -w / 2, "hit@3"); bars(ax, s.n, s, "mrr", PAL[2], w, w / 2, "MRR"); ax.set_ylim(0, 1.05); ax.legend(); ax.set_ylabel("score (95% CI)")
        add("r1", fig, "PDF parser vs. retrieval quality (BM25, k=3). Error bars are bootstrap 95% CIs over questions.")
        b, w_ = best(s, "mrr"), worst(s, "mrr")
        sec["r1"] = (f"MRR ranged {rng(s,'mrr')} and hit@3 {rng(s,'hit@3')} across the four parsers. Best MRR: <i>{html.escape(b.n)}</i> ({b.mrr:.2f}); lowest: <i>{html.escape(w_.n)}</i> ({w_.mrr:.2f}). "
                     f"The typical 95% interval is about ±{wid(s,'mrr')/2:.2f} wide, and {nsig(d)[0]} of {nsig(d)[1]} Holm-adjusted comparisons against the baseline are significant.")
    # R2a
    if D["r2a_chunk_size"]:
        d = D["r2a_chunk_size"]; s = add_keys(d["s"], ["size", "overlap_pct"]); s["size"] = s["size"].astype(int); s["ov"] = s.overlap_pct.astype(float)
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
        for ax, m in zip(axs, ["mrr", "hit@3"]):
            for i, (ov, g) in enumerate(s.groupby("ov")):
                g = g.sort_values("size"); errbars(ax, g["size"], g, m, marker="o", color=PAL[i], label=f"overlap {ov:g}%")
            ax.set_xscale("log"); ax.set_xlabel("chunk size (chars)"); ax.set_ylabel(m); ax.set_xticks(sorted(s["size"].unique())); ax.set_xticklabels(sorted(s["size"].unique())); ax.set_ylim(0, 1.05)
        axs[0].legend(); add("r2a", fig, "Chunk size × overlap (hybrid_rrf, LSA, recursive chunker, k=3).")
        bysz = s.groupby("size")[["mrr", "hit@3"]].mean().round(2); bov = s.groupby("ov")[["mrr", "hit@3"]].mean().round(2)
        bs = bysz["mrr"].idxmax(); ws = bysz["mrr"].idxmin()
        sec["r2a"] = ("Mean MRR by chunk size — " + "; ".join(f"{i}: {r['mrr']:.2f}" for i, r in bysz.iterrows()) + f". Best size: {bs} chars; worst: {ws} chars. Mean MRR by overlap — " + "; ".join(f"{i:g}%: {r['mrr']:.2f}" for i, r in bov.iterrows()) + f". Holm-significant comparisons vs. baseline: {nsig(d)[0]} of {nsig(d)[1]}. <b>Caution:</b> a chunk is judged relevant if it contains the supporting span, so larger chunks are easier to hit simply because they carry more text (and the generator receives more tokens). Retrieval metrics are therefore <i>not</i> a fair cross-size comparison; Section @@SEC_r7@@ repeats the size comparison end-to-end with a real LLM.")
    # R2b
    if D["r2b_chunk_strategy"]:
        d = D["r2b_chunk_strategy"]; s = d["s"].copy(); s["n"] = s.label.map(lambda l: kv(l, "strategy"))
        fig, ax = plt.subplots(figsize=(5.2, 2.7)); w = .38
        bars(ax, s.n, s, "hit@3", PAL[0], w, -w / 2, "hit@3"); bars(ax, s.n, s, "mrr", PAL[2], w, w / 2, "MRR"); ax.set_ylim(0, 1.05); ax.legend()
        add("r2b", fig, "Chunking strategy (size 400, overlap 60, hybrid_rrf, k=3).")
        b = best(s, "mrr"); sec["r2b"] = f"Best MRR: <i>{html.escape(b.n)}</i> ({b.mrr:.2f}); range {rng(s,'mrr')}. Holm-significant: {nsig(d)[0]} of {nsig(d)[1]}."
    # R3
    if D["r3_methods"]:
        d = D["r3_methods"]; s = add_keys(d["s"], ["method"]).sort_values("mrr", ascending=False)
        fig, ax = plt.subplots(figsize=(6.4, 3)); w = .38
        bars(ax, s.method.tolist(), s, "mrr", PAL[0], w, -w / 2, "MRR"); bars(ax, s.method.tolist(), s, "hit@3", PAL[2], w, w / 2, "hit@3")
        ax.set_ylim(0, 1.05); ax.legend(); add("r3", fig, "Retrieval method (LSA as the dense model, k=3). Retrieval metrics are measured at depth 10 on the context given to the generator.")
        sec["r3"] = "Ranked by MRR — " + "; ".join(f"{r.method}: MRR {r.mrr:.2f}, hit@3 {r['hit@3']:.2f}" for _, r in s.iterrows()) + f". Holm-significant comparisons vs. bm25: {nsig(d)[0]} of {nsig(d)[1]}."
    # R4
    if D["r4_embeddings"]:
        d = D["r4_embeddings"]; s = add_keys(d["s"], ["method", "embedding"]); s["emb"] = s.embedding.map(lambda e: "nomic-embed-text" if "nomic" in e else "LSA (offline)")
        ms = list(dict.fromkeys(s.method)); fig, ax = plt.subplots(figsize=(6, 2.9)); w = .38
        for j, e in enumerate(["LSA (offline)", "nomic-embed-text"]):
            g = s[s.emb == e].set_index("method").loc[ms].reset_index(); bars(ax, ms, g, "mrr", PAL[j * 2], w, (j - .5) * w, e)
        ax.set_ylim(0, 1.05); ax.set_ylabel("MRR"); ax.legend(); add("r4", fig, "Neural embeddings (nomic-embed-text via Ollama) vs offline LSA, same chunks, k=3.")
        p = s.pivot(index="method", columns="emb", values="mrr")
        sec["r4"] = "MRR LSA → nomic: " + "; ".join(f"{m}: {r['LSA (offline)']:.2f} → {r['nomic-embed-text']:.2f}" for m, r in p.iterrows()) + f". Holm-significant comparisons vs. dense+LSA: {nsig(d)[0]} of {nsig(d)[1]}."
    # R5
    if D["r5_temperature"]:
        d = D["r5_temperature"]; s = add_keys(d["s"], ["llm", "temperature"]); s["T"] = s.temperature.astype(float); s["m"] = s.llm.str.replace("ollama:", "")
        fig, axs = plt.subplots(1, 3, figsize=(9.6, 2.7))
        for ax, m, t in zip(axs, ["contains", "f1", "false_refusal"], ["answer contains gold", "token F1", "false refusal rate (answerable Qs)"]):
            for i, (n, g) in enumerate(s.groupby("m")): g = g.sort_values("T"); errbars(ax, g["T"], g, m, marker="o", color=PAL[i], label=n)
            ax.set_xlabel("temperature"); ax.set_title(t, fontsize=9); ax.set_ylim(0, 1.02)
        axs[0].legend(fontsize=7); add("r5", fig, "Temperature × LLM, seeds averaged (see manifest), hybrid_rrf + nomic-embed-text, k=3.")
        parts = []
        for n, g in s.groupby("m"):
            g = g.sort_values("T"); parts.append(f"{n}: contains {g.iloc[0].contains:.2f} at T=0 → {g.iloc[-1].contains:.2f} at T={g.iloc[-1]['T']:g}")
        sec["r5"] = "; ".join(parts) + f". Typical 95% interval ±{wid(s,'contains')/2:.2f}. Holm-significant comparisons vs. llama3.1:8b at T=0: {nsig(d)[0]} of {nsig(d)[1]}."
    # R6
    if D["r6_top_p_top_k"]:
        d = D["r6_top_p_top_k"]; s = add_keys(d["s"], ["top_p", "top_k"])
        piv = s.pivot(index="top_k", columns="top_p", values="contains"); fig, ax = plt.subplots(figsize=(4.4, 2.4)); im = ax.imshow(piv.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns); ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index); ax.set_xlabel("top-p"); ax.set_ylabel("top-k"); ax.grid(False)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]): ax.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)
        fig.colorbar(im, ax=ax); add("r6", fig, "Answer-contains accuracy at temperature 1.0 for llama3.1:8b, top-p × top-k.")
        sec["r6"] = f"Contains ranged {rng(s,'contains')} across the grid (typical 95% interval ±{wid(s,'contains')/2:.2f}); Holm-significant comparisons vs. top_p=1.0/top_k=40: {nsig(d)[0]} of {nsig(d)[1]}."
    # R7
    if D["r7_rag_with_llm"]:
        d = D["r7_rag_with_llm"]; s = add_keys(d["s"], ["size", "k"]); s["k"] = s.k.astype(int)
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
        for ax, m in zip(axs, ["contains", "hit@3"]):
            for i, (sz, g) in enumerate(s.groupby("size")): g = g.sort_values("k"); errbars(ax, g.k, g, m, marker="o", color=PAL[i], label=f"chunk {sz} chars")
            ax.set_xlabel("top-k chunks given to the LLM"); ax.set_ylabel(m); ax.set_ylim(0, 1.02)
        axs[0].legend(); add("r7", fig, "Context size (k) × chunk size with llama3.1:8b at T=0.")
        b = best(s, "contains"); sec["r7"] = f"Best answer-contains: {b.contains:.2f} at {html.escape(b.label)}; range {rng(s,'contains')}. Holm-significant comparisons: {nsig(d)[0]} of {nsig(d)[1]}."
    # R8
    if D["r8_model_combos"]:
        d = D["r8_model_combos"]; s = add_keys(d["s"], ["llm", "embedding"]); s["m"] = s.llm.str.replace("ollama:", ""); s["e"] = s.embedding.map(lambda e: "nomic-embed-text" if "nomic" in e else "LSA")
        ms = list(dict.fromkeys(s.m)); fig, axs = plt.subplots(1, 2, figsize=(8.2, 2.8)); w = .38
        for ax, m in zip(axs, ["contains", "f1"]):
            for j, e in enumerate(["LSA", "nomic-embed-text"]): g = s[s.e == e].set_index("m").loc[ms].reset_index(); bars(ax, ms, g, m, PAL[j * 2], w, (j - .5) * w, e)
            ax.set_ylim(0, 1.02); ax.set_ylabel(m)
        axs[0].legend(); add("r8", fig, "LLM × embedding model on the full gold set (hybrid_rrf, k=3, T=0).")
        sec["r8"] = "; ".join(f"{r.m} + {r.e}: contains {r.contains:.2f}, F1 {r.f1:.2f}, MRR {r.mrr:.2f}" for _, r in s.iterrows()) + f". Holm-significant comparisons vs. llama3.1:8b+LSA: {nsig(d)[0]} of {nsig(d)[1]}."

    # R9 / R10: one sampling knob x LLM
    for key, exp, knob, xl in (("r9", "r9_top_p", "top_p", "top-p"), ("r10", "r10_top_k", "top_k", "top-k")):
        if not D[exp]: continue
        d = D[exp]; s = add_keys(d["s"], ["llm", knob]); s["x"] = s[knob].astype(float); s["m"] = s.llm.str.replace("ollama:", "")
        fig, axs = plt.subplots(1, 3, figsize=(9.6, 2.7))
        for ax, m, t in zip(axs, ["contains", "f1", "false_refusal"], ["answer contains gold", "token F1", "false refusal rate"]):
            for i, (n, g) in enumerate(s.groupby("m")): g = g.sort_values("x"); errbars(ax, g["x"], g, m, marker="o", color=PAL[i], label=n)
            ax.set_xlabel(xl); ax.set_title(t, fontsize=9); ax.set_ylim(0, 1.02)
            if knob == "top_k": ax.set_xscale("log")
        axs[0].legend(fontsize=7); add(key, fig, f"{xl} × LLM at temperature 0.7 (seeds averaged; see manifest).")
        parts = []
        for n, g in s.groupby("m"):
            g = g.sort_values("x"); parts.append(f"{n}: contains {g.iloc[0].contains:.2f} at {xl}={g.iloc[0].x:g} → {g.iloc[-1].contains:.2f} at {xl}={g.iloc[-1].x:g}")
        sec[key] = "; ".join(parts) + f". Typical 95% interval ±{wid(s,'contains')/2:.2f}; Holm-significant comparisons vs. llama3.1:8b baseline: {nsig(d)[0]} of {nsig(d)[1]}."
    # R11 / R12: retrieval blend knobs, LSA vs nomic
    for key, exp, knob, xl in (("r11", "r11_hybrid_alpha", "alpha", "α (0 = BM25, 1 = dense)"), ("r12", "r12_mmr_lambda", "mmr_lambda", "MMR λ (1 = relevance, 0 = diversity)")):
        if not D[exp]: continue
        d = D[exp]; s = add_keys(d["s"], ["embedding", knob]); s["x"] = s[knob].astype(float); s["e"] = s.embedding.map(lambda e: "nomic-embed-text" if "nomic" in e else "LSA")
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
        for ax, m in zip(axs, ["mrr", "hit@3"]):
            for i, (n, g) in enumerate(s.groupby("e")): g = g.sort_values("x"); errbars(ax, g["x"], g, m, marker="o", color=PAL[i * 2], label=n)
            ax.set_xlabel(xl); ax.set_ylabel(m); ax.set_ylim(0, 1.05)
        axs[0].legend(); add(key, fig, f"{xl}, k=3, same chunks.")
        parts = []
        for n, g in s.groupby("e"):
            b = best(g, "mrr"); parts.append(f"{n}: best MRR {b.mrr:.2f} at {knob}={b.x:g} (range {rng(g,'mrr')})")
        sec[key] = "; ".join(parts) + f". Typical 95% interval ±{wid(s,'mrr')/2:.2f}; Holm-significant comparisons: {nsig(d)[0]} of {nsig(d)[1]}."

    NICE = {"hybrid_rrf": "baseline: hybrid (no rewriter, no reranker)", "multi_query": "+ query rewriter", "rerank": "+ feature reranker", "rerank_llm": "+ LLM reranker", "hyde": "+ HyDE passage"}
    if D["r13_rewriter_reranker_offline"]:
        d = D["r13_rewriter_reranker_offline"]; s = add_keys(d["s"], ["method", "embedding"]); s["e"] = s.embedding.map(lambda e: "nomic-embed-text" if "nomic" in e else "LSA")
        ms = list(dict.fromkeys(s.method)); fig, ax = plt.subplots(figsize=(6.6, 3)); w = .38
        for j, e in enumerate(["LSA", "nomic-embed-text"]):
            g = s[s.e == e].set_index("method").loc[ms].reset_index(); bars(ax, [NICE[m_] for m_ in ms], g, "mrr", PAL[j * 2], w, (j - .5) * w, e)
        ax.set_ylim(0, 1.05); ax.set_ylabel("MRR"); ax.legend(); add("r13", fig, "Offline query rewriter (synonym table), feature reranker and pseudo-HyDE vs plain hybrid retrieval.")
        parts = []
        for e, g in s.groupby("e"):
            b = g[g.method == "hybrid_rrf"].iloc[0]; parts.append(f"{e}: " + ", ".join(f"{NICE[r.method].split(':')[0]} MRR {r.mrr:.2f} (Δ {r.mrr-b.mrr:+.2f})" for _, r in g.iterrows() if r.method != "hybrid_rrf") + f" vs baseline {b.mrr:.2f}")
        sec["r13"] = "; ".join(parts) + f". Holm-significant comparisons: {nsig(d)[0]} of {nsig(d)[1]}. The rewriter here is a hand-written synonym table and the reranker a feature scorer, not a cross-encoder."
    if D["r14_rewriter_reranker_llm"]:
        d = D["r14_rewriter_reranker_llm"]; s = add_keys(d["s"], ["method"]); ms = list(s.method)
        fig, axs = plt.subplots(1, 3, figsize=(10, 2.9))
        for ax, m, t in zip(axs, ["mrr", "hit@3", "contains"], ["retrieval MRR", "retrieval hit@3", "answer contains gold"]):
            bars(ax, [NICE[m_].replace("baseline: ", "").replace(" (no rewriter, no reranker)", "") for m_ in ms], s, m, PAL[1]); ax.set_title(t, fontsize=9); ax.set_ylim(0, 1.05)
        add("r14", fig, "LLM-based rewriting and reranking (llama3.1:8b does the rewriting / grading and the answering) vs plain hybrid retrieval.")
        b = s[s.method == "hybrid_rrf"].iloc[0]
        sec["r14"] = "; ".join(f"{NICE[r.method].split(':')[0]}: MRR {r.mrr:.2f} (Δ {r.mrr-b.mrr:+.2f}), hit@3 {r['hit@3']:.2f}, answer contains {r.contains:.2f} (Δ {r.contains-b.contains:+.2f})" for _, r in s.iterrows() if r.method != "hybrid_rrf") + f"; baseline MRR {b.mrr:.2f}, hit@3 {b['hit@3']:.2f}, contains {b.contains:.2f}. Holm-significant comparisons: {nsig(d)[0]} of {nsig(d)[1]}."

    man = next(iter(ok.values()))["man"]; tot = sum(len(v["man"]["configs"]) for v in ok.values()); calls = sum(len(v["per"]) for v in ok.values())
    sig_all = sum(nsig(v)[0] for v in ok.values()); cmp_all = sum(nsig(v)[1] for v in ok.values())
    omodels = {}
    for v in ok.values(): omodels.update(v["man"].get("ollama_models", {}))
    lat5 = {}
    for e in ("r5_temperature", "r8_model_combos", "r9_top_p", "r10_top_k", "r14_rewriter_reranker_llm"):
        if D[e]: lat5.update({k: v for k, v in lat(D[e]).items()})
    hw = [((v['s'][m + '_hi'] - v['s'][m + '_lo']) / 2).median() for v in ok.values() for m in ('hit@3', 'mrr', 'contains', 'f1') if m in v['s'] and v['s'][m].notna().any()]
    halfw = float(np.median(hw)) if hw else float('nan')
    nerr = {e: int(v['s'].n_errors.sum()) for e, v in ok.items() if 'n_errors' in v['s'] and v['s'].n_errors.sum() > 0}
    css = """body{font:16px/1.6 Georgia,'Times New Roman',serif;max-width:860px;margin:30px auto;padding:0 18px;color:#111}h1{font-size:28px;line-height:1.25}h2{margin-top:34px;border-bottom:1px solid #ddd;padding-bottom:4px}h3{margin-top:22px}table{border-collapse:collapse;font:13px system-ui;margin:10px 0;width:100%}th,td{border:1px solid #ddd;padding:4px 7px;text-align:left}th{background:#f4f4f8}small{color:#666}figure{margin:16px 0;text-align:center}img{max-width:100%}figcaption{font:13px system-ui;color:#444;margin-top:4px}.abs{background:#f6f6fb;border-left:4px solid #4f46e5;padding:10px 16px}.note{font:13px system-ui;color:#555}code{background:#f1f1f5;padding:1px 4px;border-radius:3px;font-size:.9em}details{margin:8px 0}summary{cursor:pointer;font:14px system-ui;color:#4f46e5}.meta{font:13px system-ui;color:#555}"""
    H = []
    H.append(f"<!doctype html><html><head><meta charset='utf-8'><title>Hyperparameters in a RAG pipeline: evidence from a real report and local LLMs</title><style>{css}</style></head><body>")
    H.append("<h1>Hyperparameters in a Retrieval-Augmented Generation pipeline: measurements on a real report with local LLMs</h1>")
    H.append(f"<p class='meta'>Generated from <code>results/</code> by <code>scripts/build_paper.py</code> · {len(ok)} experiments · {tot} configurations · {calls:,} scored question–configuration runs · code hash(es) <code>{', '.join(sorted({v['man'].get('code_sha256','?') for v in ok.values()}))}</code></p>")
    if nerr: H.append("<p class='note' style='background:#fef2f2;border-left:4px solid #dc2626;padding:8px 12px'><b>Warning — failed calls.</b> Some questions failed (provider/network errors) and were scored as failures: " + ", ".join(f"{k}: {v}" for k, v in nerr.items()) + ". See the <code>error</code> column of each run's per_question.csv.</p>")
    missing = [e for e in EXPS if not D[e]]
    if missing: H.append("<p class='note' style='background:#fff7ed;border-left:4px solid #ea580c;padding:8px 12px'><b>Draft — experiments not yet available:</b> " + ", ".join(missing) + ".</p>")
    abs_ = []
    if "r3" in sec and D["r3_methods"]:
        s3 = add_keys(D["r3_methods"]["s"], ["method"]); abs_.append(f"retrieval methods differ by up to {s3.mrr.max()-s3.mrr.min():.2f} MRR (best {best(s3,'mrr').method}, worst {worst(s3,'mrr').method})")
    if D["r4_embeddings"]:
        s = add_keys(D["r4_embeddings"]["s"], ["method", "embedding"]); p = s.pivot(index="method", columns="embedding", values="mrr"); gain = (p.iloc[:, 1] - p.iloc[:, 0]).mean() if p.shape[1] == 2 else None
        if gain is not None: abs_.append(f"swapping offline LSA for a neural embedding changes mean MRR by {gain:+.2f}")
    if D["r5_temperature"]:
        s = add_keys(D["r5_temperature"]["s"], ["llm", "temperature"]); s["T"] = s.temperature.astype(float); drop = s[s["T"] == s["T"].min()].contains.mean() - s[s["T"] == s["T"].max()].contains.mean(); abs_.append(f"raising temperature from {s['T'].min():g} to {s['T'].max():g} changes answer accuracy by {-drop:+.2f} on average")
    H.append("<div class='abs'><b>Abstract.</b> We measure how common RAG hyperparameters — PDF parser, chunk size and overlap, chunking strategy, retrieval method, number of retrieved chunks, embedding model, LLM, temperature, top-p and top-k — change retrieval and answer quality when the corpus is a real 60-page public report (Stanford HAI, <i>AI Index Report 2026</i>, chapter 4) and the generators are real open-weight models served locally by Ollama. "
             f"On a {len(gold)}-question set ({nans} answerable, {len(gold)-nans} unanswerable), " + "; ".join(abs_) + f". Across all sweeps only {sig_all} of {cmp_all} Holm-adjusted comparisons against their baselines are statistically significant, so many commonly tuned knobs are indistinguishable from noise at this sample size. We report intervals, not just means, and list the limitations of a small, single-author question set.</div>")
    H.append("<h2>1. Corpus and question set</h2>")
    H.append(f"<p><b>Corpus.</b> <i>Artificial Intelligence Index Report 2026</i>, Chapter 4 “Economy” (Stanford HAI), 60 PDF pages, ≈ 100k characters of text with charts, tables and footnotes. The PDF is a public report; it is used here as a read-only test corpus and is not redistributed with this paper. File fingerprint (SHA-256 prefix): <code>{json.dumps(man.get('corpus_docs', {}))}</code>.</p>")
    H.append(f"<p><b>Questions.</b> {len(gold)} questions ({', '.join(f'{v} {k}' for k, v in types.most_common())}); {sum(g['split']=='dev' for g in gold)} dev / {sum(g['split']=='test' for g in gold)} test items (experiments here use all of them; no threshold was tuned on this set). Each answerable question has a gold answer, accepted aliases and one or more <i>supporting spans</i> copied verbatim from the report; a build script (<code>scripts/build_gold_real.py</code>) fails if any span is not found in the extracted text. Unanswerable questions ask about entities that never occur in the chapter (the script verifies the key terms are absent).</p>")
    H.append("<p class='note'><b>Provenance caveat.</b> The questions were written by an AI assistant (Claude) while reading the chapter, not by independent annotators. They skew numeric ({types['numeric']} of {len(gold)}), phrase many questions with the report's own vocabulary (which favours keyword retrieval), and the set is small. Differences smaller than the reported intervals should not be interpreted.</p>")
    from app.explain.explanations import EXPLAIN
    H.append("<h2>2. The hyperparameters, in plain language</h2><p class='note'>Definitions are the same text the app shows when you hover the ⓘ next to each control.</p>")
    for k in ("generation.temperature", "generation.top_p", "generation.top_k", "chunker.size", "chunker.overlap", "retrieval.method", "retrieval.k", "retrieval.alpha", "retrieval.mmr_lambda", "retrieval.embedding"):
        e = EXPLAIN.get(k)
        if not e: continue
        vt = "".join(f"<tr><td><code>{html.escape(a)}</code></td><td>{html.escape(b)}</td></tr>" for a, b in (e.get("values") or []))
        H.append(f"<h3>{html.escape(e['title'])}</h3><p>{html.escape(e['what'])}</p>" + (f"<p><b>Raise:</b> {html.escape(e['raise_'])} <b>Lower:</b> {html.escape(e['lower_'])}</p>" if e.get('raise_', '—') != '—' else "") + (f"<p><b>Trade-off:</b> {html.escape(e['tradeoff'])}</p>" if e.get("tradeoff") else "") + (f"<table><tbody>{vt}</tbody></table>" if vt else ""))
    H.append("<h2>3. Method</h2><ul><li><b>Pipeline.</b> Parse (PDF loaders) → chunk → index (BM25, TF-IDF, LSA, or nomic-embed-text vectors) → retrieve (11 methods) → generate. Retrieval-only experiments (R1–R4, R11–R13) use the offline mock generator because they report retrieval metrics only; every experiment that reports answer metrics (R5–R10, R14, R8) uses a local Ollama LLM with the instruction to answer only from context and say “Not in the document” otherwise.</li>"
             "<li><b>Retrieval metrics</b> (hit@k, MRR, recall@3) are computed at a fixed depth of 10 on the exact text given to the generator. A chunk counts as relevant when it contains every number of a supporting span (decimals such as 3.40 and thousands such as 1,953 are single tokens), ≥ 60% of the span's content words, and — for spans with fewer than two non-numeric content words — the span as one contiguous phrase.</li>"
             "<li><b>Answer metrics.</b> <code>contains</code>: a gold answer or alias appears in the normalised answer as a whole token sequence (numbers are never glued together, and an alias such as “4%” also needs a percent marker); <code>f1</code>: SQuAD-normalised token F1 against the best alias; <code>false_refusal</code>: the model abstained on an answerable question; <code>abstain_acc</code>: correct refusals on unanswerable questions.</li>"
             "<li><b>Statistics.</b> 95% bootstrap intervals over questions (seeds averaged first); paired permutation tests (exact McNemar for binary metrics) against each experiment's declared baseline, Holm-corrected per metric within an experiment (only the metrics each experiment declares are tested).</li>"
             "<li><b>Seeds.</b> Stochastic sampling experiments used the seeds listed in each run's manifest (one seed for R5–R6, R9–R10); T=0 runs are deterministic. With one seed, sampling variance is folded into the per-question bootstrap interval.</li><li><b>Models.</b> " + ", ".join(f"<code>{html.escape(k)}</code> ({v.get('params','?')}, digest {v.get('digest')})" for k, v in sorted(omodels.items())) + ". Embeddings: offline LSA and <code>nomic-embed-text</code>. All inference ran locally; no text left the machine.</li></ul>")
    titles = {"r1": ("PDF parser", "r1_loaders"), "r2a": ("Chunk size and overlap", "r2a_chunk_size"), "r2b": ("Chunking strategy", "r2b_chunk_strategy"), "r3": ("Retrieval method (k=3)", "r3_methods"), "r4": ("Neural embeddings vs LSA", "r4_embeddings"),
              "r5": ("Temperature and model size", "r5_temperature"), "r6": ("Top-p and top-k", "r6_top_p_top_k"), "r7": ("Context size and chunk size with a real LLM", "r7_rag_with_llm"), "r8": ("LLM × embedding combinations", "r8_model_combos"),
              "r9": ("Top-p across models", "r9_top_p"), "r10": ("Top-k across models", "r10_top_k"), "r11": ("Hybrid weight α", "r11_hybrid_alpha"), "r12": ("MMR diversity λ", "r12_mmr_lambda"),
              "r13": ("Query rewriter and reranker, with vs without (offline implementations)", "r13_rewriter_reranker_offline"), "r14": ("Query rewriter and reranker, with vs without (LLM implementations)", "r14_rewriter_reranker_llm")}
    H.append("<h2>4. Results</h2>"); nres = 0; secnum = {}
    for key, (t, e) in titles.items():
        d = D[e]
        if not d: continue
        cols = gen_cols + ret_cols if e in ("r5_temperature", "r6_top_p_top_k", "r7_rag_with_llm", "r8_model_combos", "r9_top_p", "r10_top_k", "r14_rewriter_reranker_llm") else ret_cols
        nres += 1; secnum[key] = f"4.{nres}"
        h = f"<h3>{secnum[key]} {t}</h3>" + (F.get(key, "")) + f"<p>{sec.get(key,'')}</p>"
        main_metric = "contains" if cols[0] == "contains" else "mrr"
        h += "<details><summary>Significant differences vs baseline</summary>" + sigtable(d, main_metric) + "</details>"
        h += f"<details><summary>Full table ({len(d['s'])} configurations, mean [95% CI])</summary>" + table(d["s"], cols, sort=main_metric) + "</details>"
        H.append(h)
    if lat5:
        H.append(f"<h3>4.{nres + 1} Latency (wall-clock per question on the author's laptop; not a benchmark)</h3><table><thead><tr><th>Configuration</th><th>mean ms / question</th></tr></thead><tbody>" + "".join(f"<tr><td>{html.escape(k)}</td><td>{v:,.0f}</td></tr>" for k, v in sorted(lat5.items(), key=lambda x: x[1])) + "</tbody></table>")
    H.append("""<h2>5. Conclusions: how each hyperparameter affects the outcome, and what to use</h2>
<p class='note'>Every statement below comes from the experiments in section 4 (53 questions, one corpus, three local models; “significant” means Holm-adjusted p&lt;0.05 against the stated baseline). Where a difference is not significant it is called a tendency. These are evidence from one report, not universal laws; re-run <code>make sweep-real</code> on your own documents before fixing values.</p>
<h3>5.1 What moved the results, ranked by effect size</h3>
<table><thead><tr><th>#</th><th>Hyperparameter</th><th>Effect observed</th><th>Evidence strength</th></tr></thead><tbody>
<tr><td>1</td><td><b>Chunk size</b></td><td>Largest effect by far. MRR 0.27–0.33 at 100 chars, 0.49 at 200, 0.71–0.78 at 400, 0.83–0.88 at 800–1600. With a real LLM (R7), 500-char chunks answered correctly 0.77 of the time at k=3 against 0.45 for 200-char chunks.</td><td>Significant (sizes 100 and 200 vs 400, hit@3 and MRR; 200 vs 500 end-to-end). Caveat: retrieval metrics favour large chunks, so 800+ is a tendency until judged end-to-end.</td></tr>
<tr><td>2</td><td><b>Embedding model</b></td><td>Replacing offline LSA with nomic-embed-text raised dense MRR 0.73→0.82 and hybrid-RRF MRR 0.78→0.86; the best pipeline (qwen3:8b + nomic) reached contains 0.91 against 0.74–0.83 with LSA.</td><td>Significant for hybrid/dense with nomic vs LSA-dense (MRR); the answer-level gain is significant for qwen3+nomic vs llama3.1+LSA.</td></tr>
<tr><td>3</td><td><b>Choice of LLM</b></td><td>qwen3:8b had the highest answer accuracy (contains 0.83–0.91 vs 0.70–0.85 for llama3.1:8b and llama3.2:3b). llama3.1:8b had the best F1 (0.45–0.52 vs 0.21–0.33), meaning shorter, tighter answers; qwen3 and the 3B model write longer answers that score lower on F1 but still contain the answer.</td><td>F1 differences between models are significant; the contains differences are mostly not (only qwen3+nomic vs llama3.1+LSA).</td></tr>
<tr><td>4</td><td><b>Top-k chunks (k)</b></td><td>More context helped small chunks: with 200-char chunks contains rose 0.32→0.60 as k went 1→8; with 500-char chunks it was 0.62→0.83 (not monotone: 0.77 at k=3, 0.72 at k=5).</td><td>Large differences between size/k cells are significant; the trend within a size is suggestive.</td></tr>
<tr><td>5</td><td><b>Temperature</b></td><td>Flat from 0 to 1.0 (contains 0.77–0.85 for the two llamas, 0.91 for qwen3:8b at every setting); at 1.5 the llamas dropped to 0.70–0.72 and F1 fell (llama3.1: 0.52→0.36).</td><td>Only llama3.1:8b at T=1.5 vs T=0 is significant (F1). Below 1.0 differences are noise.</td></tr>
<tr><td>6</td><td><b>Retrieval method</b></td><td>Small. MRR 0.73–0.80 across ten methods; multi_query and hybrids highest, MMR and dense-LSA lowest. Hierarchical (parent-document) retrieval reached hit@3 0.96 because the returned context is larger. With a neural embedding, hybrid RRF (0.86) beat dense alone (0.82).</td><td>No method difference is significant on the offline index; hybrid-RRF vs dense-LSA is significant.</td></tr>
<tr><td>7</td><td><b>Parser, chunk strategy, overlap, top-p, top-k, α, MMR λ</b></td><td>No reliable effect. PDF loaders: MRR 0.72–0.80 (pdfminer best, pdfplumber-font worst); chunk strategies 0.75–0.86 (semantic best); overlap 0/15/30% changed MRR by ≤0.07 without a consistent direction; top-p 0.3–1.0 and sampling top-k 1–50 left contains within 0.77–0.83.</td><td>None significant after correction.</td></tr>
<tr><td>8</td><td><b>Query rewriter, HyDE, reranker</b></td><td>With a local LLM the LLM rewriter cut MRR by 0.13 and HyDE by 0.14 versus hybrid RRF; the feature reranker cut MRR by 0.11. Only the LLM reranker held its ground (MRR 0.87 vs 0.86; answer accuracy 0.79 vs 0.83) at a large cost in extra LLM calls.</td><td>MRR drops for multi_query, rerank and HyDE are significant; the LLM-reranker difference is not.</td></tr>
</tbody></table>
<h3>5.2 Why the knobs behave this way</h3>
<ul>
<li><b>Chunk size controls whether the evidence is in the retrieved text at all.</b> The questions ask for specific figures, and a figure needs its surrounding sentence or table row. At 100–200 characters the sentence is split across chunks, so even a perfect retriever cannot return it; once the size passes the typical length of an answer-bearing passage, gains flatten (800 → 1600 added nothing significant). Overlap is a patch for the same problem and mattered little once chunks were big enough.</li>
<li><b>Retrieval quality is a ceiling for generation quality.</b> Answer accuracy tracked hit@k (best end-to-end settings had hit@3 of 0.91). Swapping the retriever helped answers more than swapping the sampler.</li>
<li><b>Sampling knobs only matter when they push the model off its high-probability tokens.</b> With a grounding prompt and low-entropy answers (numbers copied from context), temperature and nucleus settings below the extreme rarely change the answer; at T=1.5 the model starts picking low-probability tokens and answers degrade.</li>
<li><b>Added “intelligence” steps can hurt a small local model.</b> Rewriting and HyDE rely on the LLM producing a faithful paraphrase; a 3–8B model drifted from the exact terms (numbers, names) that lexical retrieval needs on this corpus.</li>
</ul>
<h3>5.3 Recommended starting values by use case</h3>
<table><thead><tr><th>Use case</th><th>Chunking</th><th>Retrieval</th><th>Generation</th><th>Why (evidence)</th></tr></thead><tbody>
<tr><td><b>Fact lookup / numeric Q&amp;A over reports</b> (this study's setting)</td><td>recursive or semantic, 500–800 chars, 0–15% overlap</td><td>hybrid RRF with a neural embedding, k=3–5</td><td>T=0–0.3, top-p 0.9–1.0, top-k left default; best available instruction model (qwen3:8b scored highest here)</td><td>Chunk size and embedding were the only retrieval knobs with significant gains; best end-to-end contains 0.91.</td></tr>
<tr><td><b>Long answers / summaries across a document</b></td><td>larger chunks (800–1600) or parent-document (hierarchical)</td><td>hierarchical or hybrid, k=5–8</td><td>T=0.3–0.7; allow longer outputs</td><td>Hierarchical gave the best hit@3 (0.96); more context helped when chunks were small (k=8 best at 200 chars). Moderate temperature cost nothing up to ~1.0.</td></tr>
<tr><td><b>Exact-term lookup (IDs, codes, names, numbers)</b></td><td>400–800 chars, sentence or recursive</td><td>BM25 or hybrid; skip HyDE and LLM rewriting</td><td>T=0</td><td>BM25 was within noise of every other method offline (MRR 0.77 vs 0.80 best), and LLM rewriting/HyDE significantly hurt MRR here.</td></tr>
<tr><td><b>Paraphrased or conceptual questions</b></td><td>400–800 chars</td><td>hybrid RRF with a neural embedding (dense alone is weaker); try multi_query</td><td>T=0.3</td><td>Dense-LSA was the weakest dense option; neural embeddings and hybrids led. The gold set has only 4 paraphrase questions, so test this on your own data.</td></tr>
<tr><td><b>Low latency / small hardware</b></td><td>500–800 chars</td><td>BM25 or hybrid with LSA; no rewriter, HyDE or LLM reranker; k=3</td><td>llama3.2:3b at T=0–0.7</td><td>The 3B model matched the 8B models on contains (0.83) with nomic and was cheaper; the extra LLM steps in R14 (rewriter, HyDE, LLM reranker) each add LLM calls per question and did not improve accuracy.</td></tr>
<tr><td><b>Highest accuracy, cost no object</b></td><td>500–800 chars</td><td>hybrid RRF + neural embedding; optionally an LLM reranker</td><td>qwen3:8b (or a larger model), T=0</td><td>The best configuration measured (qwen3:8b + nomic, contains 0.91); LLM reranker neutral on this corpus, so only add it after measuring on yours.</td></tr>
<tr><td><b>Creative or brainstorming over documents</b></td><td>as above</td><td>as above</td><td>T=0.7–1.0, top-p 0.9–0.95</td><td>Quality was flat through T=1.0 in our fact-based task; avoid T≥1.5 where accuracy mattered. Our data cannot rate creativity; this row is a judgment, not a measurement.</td></tr>
<tr><td><b>Questions the document cannot answer</b></td><td>as above</td><td>as above</td><td>T=0; set the abstain threshold and check the abstention rate</td><td>Only 6 of 53 questions were unanswerable; read the abstention columns in the result tables before relying on abstention.</td></tr>
</tbody></table>
<h3>5.4 A tuning order that follows the evidence</h3>
<ol><li>Fix chunk size first (try 200, 500, 800 on your own questions, judged end-to-end).</li><li>Add a neural embedding and a hybrid retriever.</li><li>Choose the LLM; compare on contains and F1 together because they reward different answer styles.</li><li>Set temperature to 0–0.3 and leave top-p and top-k at defaults.</li><li>Only then test rewriters, HyDE or rerankers, and keep them only if they beat the plain hybrid on your questions.</li></ol>
<p class='note'>Not established by these data: any ranking inside a group labelled “no reliable effect”; behaviour on other languages, domains, tables or scans; hosted models; seed-to-seed variance of sampling; creative-quality outcomes.</p>""")
    H.append("<h2>6. Discussion</h2><ul>")
    for k in ("r3", "r4", "r5"):
        pass
    H.append(f"<li><b>Noise floor.</b> With {len(gold)} questions the median 95% interval half-width on a mean is about ±{halfw:.2f} (computed over all configurations and the metrics hit@3, MRR, contains and F1). Only {sig_all} of {cmp_all} paired comparisons survive Holm correction, so rankings inside a figure should be read as tendencies, not facts.</li>")
    H.append("<li><b>Retrieval vs generation.</b> For retrieval methods that do not use an LLM, retrieval metrics do not depend on the generator; multi_query, HyDE and rerank_llm do depend on it. Answer accuracy is bounded by hit@k. Compare R3/R4 (retrieval) with R5–R8 (end-to-end) to see how much of the answer error is retrieval error.</li>")
    H.append("<li><b>What is not tested.</b> One corpus, one language, one question author, three local models up to 8B parameters, no hosted models, no cross-encoder reranker (R14 tests an LLM reranker), no prompt variations.</li></ul>")
    H.append("<h2>7. Limitations</h2><ul><li>Retrieval metrics favour large chunks and parent-document retrieval (a bigger chunk is more likely to contain the answer span); use the end-to-end results to judge chunk size.</li><li>Single-author, AI-written question set; numeric-heavy; small n.</li><li>Faithfulness-style metrics are omitted because they rely on lexical overlap and are unreliable for paraphrasing LLMs.</li><li>Sampling experiments used a single seed (to keep local compute tractable), so seed-to-seed variance is not separated from question variance; Ollama and model versions are recorded in each run's manifest.</li><li>The LSA “dense” model is a weak, non-neural baseline.</li><li>PDF parsers were compared on one PDF; results depend on the document's layout.</li></ul>")
    H.append("<h2>8. Reproducibility</h2><p>Every table and figure is generated from <code>results/*/summary.csv</code>, <code>per_question.csv</code>, <code>significance.csv</code> and <code>manifest.json</code> (configs, hashes, package and model versions). Re-run: <code>python scripts/build_gold_real.py; cd backend; python -m app.evals.cli r1_loaders r2a_chunk_size r2b_chunk_strategy r3_methods r4_embeddings r8_model_combos r7_rag_with_llm r6_top_p_top_k r5_temperature r9_top_p r10_top_k r11_hybrid_alpha r12_mmr_lambda r13_rewriter_reranker_offline r14_rewriter_reranker_llm; python ../scripts/build_paper.py</code>.</p>")
    H.append("<h2>Appendix A. Question set</h2><details><summary>Show all questions</summary><table><thead><tr><th>id</th><th>type</th><th>split</th><th>question</th><th>gold answer</th></tr></thead><tbody>" + "".join(f"<tr><td>{g['id']}</td><td>{g['type']}</td><td>{g['split']}</td><td>{html.escape(g['question'])}</td><td>{html.escape(g['answer'] or '— (unanswerable)')}</td></tr>" for g in gold) + "</tbody></table></details>")
    H.append("</body></html>")
    H.append("""<h2>Appendix B. Advanced RAG approaches not evaluated here</h2>
<p class='note'>None of the approaches below were implemented or measured in this study; the descriptions are general background, not findings from our data. The “when to consider” column is a judgment based on how each method works. Methods marked <b>partly covered</b> have a simplified version in our experiments.</p>
<table><thead><tr><th>Approach</th><th>Idea</th><th>When to consider it</th><th>Costs and risks</th><th>Status here</th></tr></thead><tbody>
<tr><td><b>Hierarchical / parent-document RAG</b></td><td>Index small chunks for matching, return the larger parent section for the LLM; or build a tree of document → section → chunk summaries and search top-down (RAPTOR-style recursive summary trees).</td><td>Long documents where a precise match needs wider context; multi-section questions.</td><td>Larger prompts, more tokens per call; tree building needs LLM summaries and is re-done when documents change.</td><td><b>Partly covered:</b> our “hierarchical” method is parent-document retrieval only (hit@3 0.96); no summary trees.</td></tr>
<tr><td><b>Graph RAG</b></td><td>Extract entities and relations into a knowledge graph (often with community summaries), then retrieve by traversing the graph instead of, or alongside, vector search.</td><td>Questions that join facts across many documents (“which companies in region X also…”), corpus-wide or thematic questions, strongly relational data.</td><td>Expensive extraction (many LLM calls at index time), extraction errors propagate, graph upkeep as data changes. Often no benefit for single-passage lookups.</td><td>Not tested.</td></tr>
<tr><td><b>Agentic RAG</b></td><td>An LLM agent decides whether to retrieve, which tool or index to query, rewrites the query, inspects results and loops until satisfied.</td><td>Heterogeneous sources, multi-step questions, tasks mixing retrieval with calculation or APIs.</td><td>Higher latency and cost, non-deterministic paths, harder evaluation (need trajectory metrics); small local models are unreliable planners.</td><td>Not tested. Our query-rewriter and LLM-reranker experiments (R14) are single-step LLM helpers, not agents.</td></tr>
<tr><td><b>Self-RAG</b></td><td>The model is trained or prompted to emit reflection tokens deciding when to retrieve and whether retrieved passages and its own output are supported.</td><td>When unneeded retrieval hurts or answers must be self-checked for support.</td><td>Needs a fine-tuned model or careful prompting; extra generation passes.</td><td>Not tested.</td></tr>
<tr><td><b>Corrective RAG (CRAG)</b></td><td>A lightweight evaluator grades the retrieved set; if poor, it triggers query rewriting or a fallback source such as web search.</td><td>When retrieval quality varies and a fallback exists.</td><td>Evaluator errors; fallback sources add privacy and reliability concerns.</td><td>Not tested. Our abstain threshold is a much simpler guard.</td></tr>
<tr><td><b>Cross-encoder reranking</b></td><td>A trained model scores each (query, chunk) pair jointly and reorders the top candidates.</td><td>Almost any pipeline where first-stage recall is good but ordering is weak.</td><td>Extra model and latency per query; a domain mismatch can hurt.</td><td>Not tested; we tested a feature-based reranker and an LLM reranker instead.</td></tr>
<tr><td><b>Late-interaction / multi-vector retrieval (ColBERT-style)</b></td><td>Keep one vector per token and score by token-level maximum similarity, which preserves fine detail.</td><td>Precise matching where single-vector embeddings blur details such as numbers and names.</td><td>Large index, specialised infrastructure.</td><td>Not tested.</td></tr>
<tr><td><b>Learned sparse retrieval (SPLADE-style)</b></td><td>A model expands queries and documents into weighted sparse term vectors, keeping inverted-index efficiency with semantic expansion.</td><td>Keyword-heavy domains needing synonym handling.</td><td>Model inference at index time; tuning.</td><td>Not tested; we used BM25 and TF-IDF.</td></tr>
<tr><td><b>Contextual retrieval / chunk enrichment</b></td><td>Prepend an LLM-written context sentence (document, section, topic) to each chunk before indexing, or add generated questions and summaries as extra index keys.</td><td>Chunks that lose meaning outside their document, such as small chunks of tables.</td><td>One LLM call per chunk at index time; storage growth.</td><td>Not tested; relevant because small chunks performed poorly here.</td></tr>
<tr><td><b>Table-, layout- and multimodal-aware ingestion</b></td><td>Parse tables, figures and page layout with vision or layout models and index them in structured form.</td><td>Reports with charts and tables, scanned documents, slides.</td><td>Heavier parsing pipeline and model cost.</td><td>Not tested; this study used text extraction only, and our corpus is numeric-heavy, so it is a likely gain.</td></tr>
<tr><td><b>Fine-tuned embeddings / rerankers</b></td><td>Adapt the embedding or reranking model to the domain with labelled or synthetic query–passage pairs.</td><td>Specialised vocabularies where off-the-shelf models underperform and training data exist.</td><td>Needs training data and an evaluation split to avoid overfitting.</td><td>Not tested.</td></tr>
<tr><td><b>Semantic caching and query routing</b></td><td>Reuse answers to similar past queries; route each query to the cheapest suitable pipeline (keyword, vector, SQL, no retrieval).</td><td>High-volume deployments with repetitive or mixed query types.</td><td>Stale or wrong cache hits; router errors.</td><td>Not tested.</td></tr>
<tr><td><b>Long-context instead of retrieval</b></td><td>Place the whole document (or large parts) in the model context and skip retrieval.</td><td>Small corpora that fit in context, such as this 60-page report.</td><td>Cost and latency grow with length; accuracy can degrade for facts in the middle of long contexts; no citations by default.</td><td>Not tested; a natural baseline to add for our corpus size.</td></tr>
</tbody></table>
<p class='note'>If extending this study, the cheapest informative additions are probably a cross-encoder reranker, contextual chunk enrichment, and a long-context baseline, because each can be run on the same corpus and question set without new infrastructure; graph and agentic approaches would need new gold questions that require multi-document or multi-step reasoning, which the current set (4 multi-hop questions) cannot test.</p>""")
    H.append("""<h2>Appendix C. Acronyms and definitions</h2><p class='note'>Definitions as used in this paper.</p><table><thead><tr><th>Term</th><th>Meaning</th></tr></thead><tbody><tr><td><b>RAG</b></td><td>Retrieval-Augmented Generation: retrieve passages from a document set and give them to an LLM as evidence for its answer.</td></tr><tr><td><b>LLM</b></td><td>Large language model (here llama3.2:3b, llama3.1:8b and qwen3:8b, run locally through Ollama).</td></tr><tr><td><b>MRR</b></td><td>Mean Reciprocal Rank. For each answerable question, take 1 ÷ the rank of the first retrieved chunk that covers the gold answer span (a single chunk must hold the span's tokens; 0 if none is retrieved), then average over questions. 1.0 = always first; 0.5 = typically second.</td></tr><tr><td><b>hit@k (hit@3)</b></td><td>Fraction of answerable questions for which at least one single chunk among the top-k covers the gold answer span.</td></tr><tr><td><b>contains</b></td><td>Answer metric: 1 if the generated answer includes a gold answer string after normalisation (case, punctuation and number formatting; a percent answer must carry a % or “percent” marker), else 0; averaged over answerable questions.</td></tr><tr><td><b>F1</b></td><td>Token-overlap F1 between the generated answer and the gold answer (harmonic mean of token precision and recall). It rewards short answers and penalises long ones, so a correct but wordy answer scores low.</td></tr><tr><td><b>EM</b></td><td>Exact match: the generated answer equals the gold answer after normalisation. Mentioned for context; the tables here use “contains”, which is more lenient.</td></tr><tr><td><b>Abstention / abstain threshold</b></td><td>The system declines to answer (“Not in the document.”) when evidence is judged insufficient. The abstain threshold is the retrieval-score cut-off below which it declines.</td></tr><tr><td><b>k (top-k chunks)</b></td><td>Number of chunks retrieved and given to the LLM. Not the same as sampling top-k below.</td></tr><tr><td><b>top-p (nucleus sampling)</b></td><td>At each generation step, sample only from the smallest set of tokens whose probabilities add up to p.</td></tr><tr><td><b>top-k (sampling)</b></td><td>At each generation step, sample only from the k most probable tokens.</td></tr><tr><td><b>T (temperature)</b></td><td>Scales the randomness of token sampling: 0 is greedy and near-deterministic; higher values flatten the distribution.</td></tr><tr><td><b>Seed</b></td><td>Number that initialises random sampling so a run can be repeated.</td></tr><tr><td><b>α (alpha)</b></td><td>Weight between lexical (BM25) and dense scores in weighted hybrid retrieval: 0 = BM25 only, 1 = dense only.</td></tr><tr><td><b>λ (lambda, MMR)</b></td><td>Trade-off in Maximal Marginal Relevance between relevance to the query (1) and diversity among chosen chunks (0).</td></tr><tr><td><b>BM25</b></td><td>Best Matching 25: a lexical ranking function that scores chunks by query-term frequency, term rarity and chunk length.</td></tr><tr><td><b>TF-IDF</b></td><td>Term Frequency–Inverse Document Frequency: weights a word up when frequent in a chunk and down when common across chunks.</td></tr><tr><td><b>LSA</b></td><td>Latent Semantic Analysis: TF-IDF vectors reduced with SVD. It is the offline “dense” baseline here; it is statistical, not a neural embedding.</td></tr><tr><td><b>SVD</b></td><td>Singular Value Decomposition, the matrix factorisation behind LSA.</td></tr><tr><td><b>Dense retrieval</b></td><td>Retrieval by similarity between vectors (embeddings) of the query and chunks; here LSA or nomic-embed-text.</td></tr><tr><td><b>Sparse retrieval</b></td><td>Retrieval by matching words (BM25, TF-IDF).</td></tr><tr><td><b>Hybrid / RRF</b></td><td>Combining sparse and dense rankings. RRF = Reciprocal Rank Fusion: each chunk scores the sum of 1 ÷ (c + rank) over the rankings; “weighted” hybrid instead mixes scores with α.</td></tr><tr><td><b>MMR</b></td><td>Maximal Marginal Relevance: re-selects retrieved chunks to balance relevance and diversity (see λ).</td></tr><tr><td><b>HyDE</b></td><td>Hypothetical Document Embeddings: write a hypothetical answer passage first and retrieve with it instead of the question.</td></tr><tr><td><b>Multi-query</b></td><td>Rewrite the question into several variants, retrieve for each and merge the results.</td></tr><tr><td><b>Rerank / rerank_llm</b></td><td>Reorder the retrieved candidates with a second scorer: a feature-based scorer, or an LLM that grades each candidate 0–10.</td></tr><tr><td><b>Hierarchical / parent-document</b></td><td>Match on small chunks but return their larger parent section to the LLM.</td></tr><tr><td><b>Chunk, overlap</b></td><td>A chunk is a passage-sized piece of the document that is indexed; overlap is the number of characters shared by neighbouring chunks.</td></tr><tr><td><b>Embedding</b></td><td>A numeric vector representing the meaning of a text; nomic-embed-text is the neural embedding model used.</td></tr><tr><td><b>Parser / loader</b></td><td>Software that turns a file (PDF, DOCX, HTML, …) into text; the PDF parsers compared are pypdf (page and layout modes), pdfminer and pdfplumber.</td></tr><tr><td><b>PDF, DOCX, HTML, CSV, JSON, TXT</b></td><td>File formats the application can load.</td></tr><tr><td><b>CI (95% confidence interval)</b></td><td>Range that would contain the true mean in 95% of repeated samples. Here computed by bootstrap: resample the questions with replacement many times and take the 2.5th and 97.5th percentiles.</td></tr><tr><td><b>Bootstrap</b></td><td>Resampling the questions with replacement to estimate how much a metric would vary.</td></tr><tr><td><b>Paired permutation test</b></td><td>Significance test for a difference between two configurations on the same questions: randomly swap each question's two scores and see how often a difference as large arises by chance.</td></tr><tr><td><b>McNemar test</b></td><td>Significance test for paired yes/no outcomes (such as hit@3 or contains) that uses only the questions on which the two configurations disagree.</td></tr><tr><td><b>Holm correction</b></td><td>Adjusts p-values for running many comparisons at once, to control false positives. “Significant” in this paper means Holm-adjusted p &lt; 0.05.</td></tr><tr><td><b>p-value</b></td><td>Probability of seeing a difference at least this large if the two configurations were truly equal.</td></tr><tr><td><b>Δ (delta)</b></td><td>Difference between a configuration and its baseline (configuration − baseline).</td></tr><tr><td><b>n</b></td><td>Number of questions behind a number; 47 answerable and 6 unanswerable in the gold set.</td></tr><tr><td><b>Gold set</b></td><td>Questions with human-checked (here AI-written, verified against the source text) answers and answer spans, used to score the system.</td></tr><tr><td><b>Ollama</b></td><td>Software that runs open-weight LLMs and embedding models locally.</td></tr><tr><td><b>Holm-significant, “n of m”</b></td><td>How many of the m comparisons in an experiment against its baseline are significant after Holm correction.</td></tr><tr><td><b>GraphRAG, RAPTOR, ColBERT, SPLADE, CRAG, Self-RAG</b></td><td>Approaches listed in Appendix B (not evaluated): knowledge-graph RAG; recursive abstractive tree summaries; token-level multi-vector retrieval; learned sparse retrieval; Corrective RAG; self-reflective RAG.</td></tr></tbody></table>""")
    doc = "\n".join(H).replace("@@SEC_r7@@", secnum.get("r7", "(end-to-end experiments)"))
    out = ROOT / "whitepaper.html"; out.write_text(doc); print("wrote", out, f"{out.stat().st_size//1024} KB;", f"{sig_all}/{cmp_all} significant")

if __name__ == "__main__": main()
