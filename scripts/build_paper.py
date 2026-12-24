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
    H.append("<h2>5. Discussion</h2><ul>")
    for k in ("r3", "r4", "r5"):
        pass
    H.append(f"<li><b>Noise floor.</b> With {len(gold)} questions the median 95% interval half-width on a mean is about ±{halfw:.2f} (computed over all configurations and the metrics hit@3, MRR, contains and F1). Only {sig_all} of {cmp_all} paired comparisons survive Holm correction, so rankings inside a figure should be read as tendencies, not facts.</li>")
    H.append("<li><b>Retrieval vs generation.</b> For retrieval methods that do not use an LLM, retrieval metrics do not depend on the generator; multi_query, HyDE and rerank_llm do depend on it. Answer accuracy is bounded by hit@k. Compare R3/R4 (retrieval) with R5–R8 (end-to-end) to see how much of the answer error is retrieval error.</li>")
    H.append("<li><b>What is not tested.</b> One corpus, one language, one question author, three local models up to 8B parameters, no hosted models, no cross-encoder reranker (R14 tests an LLM reranker), no prompt variations.</li></ul>")
    H.append("<h2>6. Limitations</h2><ul><li>Retrieval metrics favour large chunks and parent-document retrieval (a bigger chunk is more likely to contain the answer span); use the end-to-end results to judge chunk size.</li><li>Single-author, AI-written question set; numeric-heavy; small n.</li><li>Faithfulness-style metrics are omitted because they rely on lexical overlap and are unreliable for paraphrasing LLMs.</li><li>Sampling experiments used a single seed (to keep local compute tractable), so seed-to-seed variance is not separated from question variance; Ollama and model versions are recorded in each run's manifest.</li><li>The LSA “dense” model is a weak, non-neural baseline.</li><li>PDF parsers were compared on one PDF; results depend on the document's layout.</li></ul>")
    H.append("<h2>7. Reproducibility</h2><p>Every table and figure is generated from <code>results/*/summary.csv</code>, <code>per_question.csv</code>, <code>significance.csv</code> and <code>manifest.json</code> (configs, hashes, package and model versions). Re-run: <code>python scripts/build_gold_real.py; cd backend; python -m app.evals.cli r1_loaders r2a_chunk_size r2b_chunk_strategy r3_methods r4_embeddings r8_model_combos r7_rag_with_llm r6_top_p_top_k r5_temperature r9_top_p r10_top_k r11_hybrid_alpha r12_mmr_lambda r13_rewriter_reranker_offline r14_rewriter_reranker_llm; python ../scripts/build_paper.py</code>.</p>")
    H.append("<h2>Appendix A. Question set</h2><details><summary>Show all questions</summary><table><thead><tr><th>id</th><th>type</th><th>split</th><th>question</th><th>gold answer</th></tr></thead><tbody>" + "".join(f"<tr><td>{g['id']}</td><td>{g['type']}</td><td>{g['split']}</td><td>{html.escape(g['question'])}</td><td>{html.escape(g['answer'] or '— (unanswerable)')}</td></tr>" for g in gold) + "</tbody></table></details>")
    H.append("</body></html>")
    doc = "\n".join(H).replace("@@SEC_r7@@", secnum.get("r7", "(end-to-end experiments)"))
    out = ROOT / "whitepaper.html"; out.write_text(doc); print("wrote", out, f"{out.stat().st_size//1024} KB;", f"{sig_all}/{cmp_all} significant")

if __name__ == "__main__": main()
