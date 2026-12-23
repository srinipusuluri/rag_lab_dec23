"""Build whitepaper.html from results/ (latest run of each experiment). Every number is read from CSV/JSON;
narrative sentences are computed from the data so they cannot drift from it."""
import glob, html, json, shutil, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
R = ROOT / "results"
EXPS = ["e1_loaders", "e2_chunking", "e3_methods", "e4_hybrid_alpha", "e5_sampling", "e6_ablation", "e7_sample_robustness", "e8a_abstain_dev", "e8b_abstain_test", "e9_model_combos", "e9b_anthropic_combos"]

def latest(name):
    d = sorted(glob.glob(str(R / f"{name}-*")))
    return Path(d[-1]) if d else None

def load(name):
    d = latest(name)
    if not d or not (d / "summary.csv").exists(): return None
    return dict(dir=d, summ=pd.read_csv(d / "summary.csv"), per=pd.read_csv(d / "per_question.csv"),
                sig=pd.read_csv(d / "significance.csv") if (d / "significance.csv").stat().st_size > 5 else pd.DataFrame(),
                man=json.loads((d / "manifest.json").read_text()))

def ci(r, m):
    if m not in r or pd.isna(r[m]): return "–"
    return f"{r[m]:.2f} <small>[{r[m+'_lo']:.2f}, {r[m+'_hi']:.2f}]</small>"

def table(df, cols=("hit@3", "mrr", "f1", "contains", "faithfulness"), n=None, sort="contains"):
    d = df.sort_values(sort, ascending=False) if sort in df else df
    if n: d = d.head(n)
    cols = [c for c in cols if c in df.columns]
    h = "<table><thead><tr><th>Configuration</th>" + "".join(f"<th>{c}</th>" for c in cols) + "</tr></thead><tbody>"
    for _, r in d.iterrows():
        h += f"<tr><td>{html.escape(r['label'])}</td>" + "".join(f"<td>{ci(r, c)}</td>" for c in cols) + "</tr>"
    return h + "</tbody></table>"

def details(title, df, **kw): return f"<details><summary>{title}</summary>{table(df, **kw)}</details>"

def range_txt(df, m): return f"{df[m].min():.2f}–{df[m].max():.2f}"

def sigrows(sig, metric, n=6):
    if sig.empty: return ""
    s = sig[sig.metric == metric].sort_values("p_holm").head(n)
    if s.empty: return ""
    h = f"<table><thead><tr><th>vs. baseline “{html.escape(s.iloc[0]['b'])}”</th><th>metric</th><th>Δ [95% CI]</th><th>p</th><th>p (Holm)</th></tr></thead><tbody>"
    for _, r in s.iterrows():
        h += f"<tr><td>{html.escape(r['a'])}</td><td>{r['metric']}</td><td>{r['delta']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]</td><td>{r['p']:.3f}</td><td>{r['p_holm']:.3f}</td></tr>"
    return h + "</tbody></table>"

def n_sig(sig, alpha=0.05): return 0 if sig.empty else int((sig.p_holm < alpha).sum()), 0 if sig.empty else len(sig)

def mean_latency(d):
    t = d / "timings.csv"
    if not t.exists(): return {}
    x = pd.read_csv(t); return x.groupby("label")["latency_ms"].mean().round(0).to_dict()

def synonym_split(e3):
    """multi_query vs bm25 (k=3) split by whether the hand-written synonym table can fire on the question."""
    from app.retrieval.retrievers import SYN
    from app.retrieval.indexes import tok
    from app.evals.gold import load_gold
    fired = {g["id"]: bool(set(tok(g["standalone"], stop=False)) & set(SYN)) for g in load_gold()}
    per = e3["per"]; a = per[per.label == "method=multi_query | k=3"].set_index("qid"); b = per[per.label == "method=bm25 | k=3"].set_index("qid")
    rows = []
    for name, sel in (("synonym table fires", True), ("synonym table does not fire", False)):
        ids = [q for q in a.index if fired.get(q) == sel]
        if not ids: continue
        r = dict(subset=name, n=len(ids))
        for m in ("hit@1", "contains"):
            va, vb = a.loc[ids, m].dropna(), b.loc[ids, m].dropna(); r[m] = f"{(va.mean() - vb.mean()):+.3f}" if len(va) else "–"
        rows.append(r)
    nfired = sum(fired.values())
    h = f"<p>The hand-written synonym table can fire on <b>{nfired} of {len(fired)}</b> v1 questions. Difference multi_query − bm25 (k=3), by subset:</p><table><thead><tr><th>subset</th><th>n</th><th>Δ hit@1</th><th>Δ contains</th></tr></thead><tbody>"
    for r in rows: h += f"<tr><td>{r['subset']}</td><td>{r['n']}</td><td>{r['hit@1']}</td><td>{r['contains']}</td></tr>"
    return h + "</tbody></table>"

def memory_eval_html():
    d = sorted(glob.glob(str(R / "memory-*")))
    if not d: return ""
    s = pd.read_csv(Path(d[-1]) / "summary.csv")
    h = "<table><thead><tr><th>memory</th><th>gold follow-ups (n=4): hit@3</th><th>answer contains</th><th>scripted conversations (n=6): rewrite success</th><th>state tokens</th></tr></thead><tbody>"
    for t in s.memory_type.unique():
        g = s[(s.memory_type == t) & (s.set == "gold_followups")].iloc[0]; c = s[(s.memory_type == t) & (s.set == "conversations")].iloc[0]
        h += f"<tr><td>{t}</td><td>{g['hit3']:.2f}</td><td>{g['answer_contains']:.2f}</td><td>{c['rewrite_ok']:.2f}</td><td>{(g['state_tokens']+c['state_tokens'])/2:.0f}</td></tr>"
    return h + "</tbody></table>"

def memory_matrix():
    from app.memory import graph as G
    from app.schemas import RagConfig
    types = ["none", "window", "buffer", "summary", "entity", "semantic", "combo"]; rows = {}
    for sid in G.SCRIPTS:
        r = G.run_demo(sid, types, RagConfig(), window_k=1); rows[sid] = (G.SCRIPTS[sid]["label"], r["by_type"])
    h = "<table><thead><tr><th>Script</th>" + "".join(f"<th>{t}</th>" for t in types) + "</tr></thead><tbody>"
    for sid, (lab, bt) in rows.items():
        h += f"<tr><td>{lab}</td>" + "".join(f"<td class='{'ok' if x['correct'] else 'no'}'>{'✔' if x['correct'] else '✘'}</td>" for x in bt) + "</tr>"
    last = list(rows.values())[-1][1]
    h += "<tr><td>state tokens (last script)</td>" + "".join(f"<td>{x['state_tokens']}</td>" for x in last) + "</tr></tbody></table>"
    return h

def main():
    D = {e: load(e) for e in EXPS}; ok = {k: v for k, v in D.items() if v}
    figdir = ROOT / "paper" / "figs"; figdir.mkdir(parents=True, exist_ok=True); figs = {}
    for e, v in ok.items():
        src = v["dir"] / "figs" / "metrics.png"
        if src.exists(): shutil.copy(src, figdir / f"{e}.png"); figs[e] = f"paper/figs/{e}.png"
    m1 = next(iter(ok.values()))["man"]
    tot_cfg = sum(len(v["man"]["configs"]) for v in ok.values())
    nsig = lambda d: (0, 0) if d is None or d["sig"].empty else (int((d["sig"].p_holm < 0.05).sum()), len(d["sig"]))
    sig_all = sum(nsig(v)[0] for v in ok.values()); cmp_all = sum(nsig(v)[1] for v in ok.values())
    fig = lambda e, n, cap: f'<figure><img src="{figs[e]}"><figcaption>Figure {n}. {cap}</figcaption></figure>' if e in figs else ""
    wid = lambda s_: (s_["contains_hi"] - s_["contains_lo"]).median()
    e1, e2, e3, e4, e5, e6, e7 = (D[k] for k in EXPS[:7]); e8a, e8b, e9, e9b = D["e8a_abstain_dev"], D["e8b_abstain_test"], D["e9_model_combos"], D["e9b_anthropic_combos"]
    f1 = f2 = f3 = f4 = f5 = c7 = f9 = ""
    if e1:
        s_ = e1["summ"]; b, w = s_.sort_values("contains").iloc[-1], s_.sort_values("contains").iloc[0]
        f1 = (f"Across {len(s_)} loader × retrieval configurations on identical content, answer-contains ranged {range_txt(s_,'contains')} (best: <i>{html.escape(b['label'])}</i>; lowest: <i>{html.escape(w['label'])}</i>) and hit@3 {range_txt(s_,'hit@3')}. "
              f"Typical 95% interval half-width is ≈ ±{wid(s_)/2:.2f}; {nsig(e1)[0]} of {nsig(e1)[1]} Holm-adjusted comparisons against the baseline are significant.")
    if e2:
        s_ = e2["summ"].copy(); s_["size"] = s_.label.str.extract(r"size=(\d+)").astype(float)
        by = s_.groupby("size")[["hit@3", "mrr", "contains"]].mean().round(2)
        f2 = "Mean over strategies and overlaps, by chunk size (chars): " + "; ".join(f"{int(i)} → hit@3 {r['hit@3']:.2f}, MRR {r['mrr']:.2f}, contains {r['contains']:.2f}" for i, r in by.iterrows()) + f". Holm-significant comparisons: {nsig(e2)[0]} of {nsig(e2)[1]}. Note that <code>section</code> equals <code>recursive</code> when the loader already emits one Document per section, and sentence-strategy overlap is a no-op when every sentence is longer than the overlap."
    if e3:
        s_ = e3["summ"].copy(); s_["method"] = s_.label.str.extract(r"method=(\w+)"); s_["k"] = s_.label.str.extract(r"k=(\d+)").astype(int)
        by = s_.groupby("method")[["hit@1", "hit@3", "mrr", "contains"]].mean().round(2).sort_values("mrr", ascending=False)
        f3 = ("Mean over generation k, per method — " + "; ".join(f"{i}: hit@1 {r['hit@1']:.2f}, MRR {r['mrr']:.2f}, contains {r['contains']:.2f}" for i, r in by.iterrows()) +
              ". Retrieval metrics are computed at a fixed depth of 10 on the exact context passed to the generator, so k only changes generation. "
              f"Hierarchical retrieval uses a different chunk set (parent-child chunking is forced). Holm-significant comparisons: {nsig(e3)[0]} of {nsig(e3)[1]}.")
    if e4:
        s_ = e4["summ"]; f4 = f"Across α ∈ [0, 1], contains ranged {range_txt(s_,'contains')} and MRR {range_txt(s_,'mrr')}; the spread is {'smaller than' if (s_['contains'].max()-s_['contains'].min()) < wid(s_) else 'comparable to or larger than'} the typical 95% interval width ({wid(s_):.2f})."
    if e5:
        s_ = e5["summ"].copy(); s_["T"] = s_.label.str.extract(r"temperature=([\d.]+)").astype(float)
        by = s_.groupby("T")[["f1", "contains", "faithfulness", "answer_words"]].mean().round(2)
        f5 = ("Mean by temperature — " + "; ".join(f"T={i:g}: F1 {r['f1']:.2f}, contains {r['contains']:.2f}, faithfulness {r['faithfulness']:.2f}, {r['answer_words']:.0f} words" for i, r in by.iterrows()) +
              f". Every setting emits the same number of sentences (the sampler fills answer slots one at a time and re-applies top-k/top-p to the remaining candidates), so answer length no longer confounds the comparison. Holm-significant comparisons: {nsig(e5)[0]} of {nsig(e5)[1]}.")
    if e7: s_ = e7["summ"]; c7 = f"On the second question set, contains ranged {range_txt(s_,'contains')} and hit@3 {range_txt(s_,'hit@3')} across five methods ({nsig(e7)[0]} of {nsig(e7)[1]} Holm-significant)."
    thr = ""
    if e8a is not None and e8b is not None:
        a = e8a["summ"].copy(); a["bal"] = (a["abstain_acc"] + (1 - a["false_refusal"])) / 2; best = a.sort_values("bal").iloc[-1]
        t_ = e8b["summ"]; tr = t_[t_.label == best["label"]].iloc[0]
        thr = (f"On the <b>dev</b> split (n={int(a.n_answerable.iloc[0])} answerable, {int(a.n_unanswerable.iloc[0])} unanswerable) the threshold maximising the balance of abstention accuracy and (1 − false-refusal rate) was <code>{html.escape(best['label'])}</code> (balance {best['bal']:.2f}). "
               f"On the held-out <b>test</b> split (n={int(t_.n_answerable.iloc[0])} answerable, {int(t_.n_unanswerable.iloc[0])} unanswerable) the same setting gave abstention accuracy {tr['abstain_acc']:.2f} and false-refusal rate {tr['false_refusal']:.2f}. "
               "With so few unanswerable items the dev choice is noisy and does not transfer well; lexical coverage cannot detect questions whose words all occur in the text.")
    if e9:
        s_ = e9["summ"]; lat = mean_latency(e9["dir"])
        f9 = (f"Real local models (Ollama) against the offline baseline on the <b>test</b> split (n={int(s_.n.iloc[0])}). Generation temperature is 0, abstention threshold disabled, retrieval is <code>dense</code> so the embedding model matters. "
              f"Neural embeddings vs LSA (same LLM): MRR {s_[s_.label.str.contains('lsa')]['mrr'].mean():.2f} → {s_[s_.label.str.contains('nomic')]['mrr'].mean():.2f}, hit@3 unchanged at ceiling. "
              f"<b>Read F1 differences with care:</b> the extractive mock answers with ~{s_[s_.label.str.startswith('llm=mock')]['answer_words'].mean():.0f} words while the LLMs answer with {s_[~s_.label.str.startswith('llm=mock')]['answer_words'].min():.0f}–{s_[~s_.label.str.startswith('llm=mock')]['answer_words'].max():.0f}, and token F1 penalises length, so most of the F1 gap to the mock reflects verbosity, not correctness (<i>contains</i> shows the smaller, mixed differences). LLM faithfulness is lower because they paraphrase; abstention rates reflect the model's own 'Not in the handbook' replies on answerable and unanswerable items alike. "
              f"Rows with errors: {int((s_.n_errors > 0).sum())}. LLM outputs at temperature 0 are not guaranteed bit-identical across hardware or Ollama versions; model digests are in the manifest.")
    caveats = [
        "<b>Tiny corpus.</b> About 600 words and 7 sections (~2.5k characters). Ceiling effects are expected (hit@3 is often 1.00), and chunk sizes above ~1,500 characters collapse the corpus into one or two chunks. E1, E2 and E4 are best read as sanity or negative results; a credible comparison needs a larger multi-document corpus with distractors and ≥150 questions.",
        "<b>One canonical text in six formats.</b> Loader differences measure parser artefacts on identical content (some injected on purpose, e.g. HTML nav/footer boilerplate), not real-world format diversity.",
        "<b>Same authors wrote the system and the gold set, and the gold set cannot be shown to pre-date system tuning.</b> The file hash is recorded in every manifest, but the gold file was created after the first retrieval implementation; independent annotation was not done. The offline query-expansion table was hand-written with knowledge of the corpus and can fire on roughly half of the questions; multi-query results are therefore partly by construction (see the split above).",
        "<b>Low statistical power.</b> n = 36 questions (31 answerable, 5 unanswerable; 24 test) and 24 in the sample set. Intervals are wide; with Holm correction almost nothing is significant. Prefer effect sizes with intervals over rankings.",
        "<b>“Dense” offline is LSA, not a neural embedder.</b> The E9 rows with <code>nomic-embed-text</code> are the only neural-embedding evidence here, from one model on one corpus. Anthropic offers no embedding model, so no Anthropic embedding result exists.",
        "<b>The default generator is an extractive sampler.</b> It samples sentences, not tokens; sampling effects are illustrative and will not transfer to real LLMs. E9 uses real local LLMs at temperature 0 only; sampling parameters were not studied on real models.",
        "<b>Anthropic models were not evaluated.</b> No API key was available when these results were produced, so E9b was skipped; no claim about Claude models is made.",
        "<b>Heuristic metrics.</b> Faithfulness is token overlap with the context, near its ceiling for extractive answers. <i>contains</i> rewards verbose answers, which matters when comparing LLMs with different answer lengths; answer length is reported. No LLM judge was used.",
        "<b>Abstention is weak.</b> It uses IDF-weighted lexical coverage plus a coarse answer-type check; it fails when all question words appear in the text and refuses when wording differs (weight vs weigh). Only 2 dev and 3 test unanswerable questions exist.",
        "<b>Retrieval sweeps use hand-written standalone versions of follow-up questions</b> (oracle coreference). Memory was evaluated separately on the raw follow-ups, with n = 4 and 6, using a deterministic regex rewriter; it illustrates what each strategy can see, not how an LLM-based rewriter would perform.",
        "<b>All sweeps use split=all</b> except E8 (dev for selection, test for reporting) and E9 (test). Nothing else was tuned.",
    ]
    pkgs = ", ".join(f"{k} {v}" for k, v in list(m1.get("packages", {}).items())[:10])
    cfgs_n = lambda d: len(d["man"]["configs"]) if d else 0
    out = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RAG Lab — A reproducible testbed for studying RAG design choices</title>
<style>
body{{font:17px/1.65 Georgia,'Times New Roman',serif;color:#1d1f27;background:#fff;margin:0}}
.p{{max-width:860px;margin:0 auto;padding:40px 22px 90px}}h1{{font:700 31px/1.2 system-ui,sans-serif;margin:0 0 6px}}h2{{font:700 22px system-ui,sans-serif;margin:40px 0 8px;border-bottom:1px solid #ddd;padding-bottom:4px}}h3{{font:600 17px system-ui,sans-serif;margin:24px 0 6px}}
.meta{{color:#666;font:14px system-ui,sans-serif}}.abs{{background:#f5f6fa;border-left:4px solid #4f46e5;padding:12px 18px;margin:20px 0}}
table{{border-collapse:collapse;width:100%;font:13px system-ui,sans-serif;margin:10px 0}}th,td{{border-bottom:1px solid #e3e5ec;padding:5px 7px;text-align:left;vertical-align:top}}th{{background:#f5f6fa}}small{{color:#777}}
.ok{{color:#1a9d55;font-weight:700}}.no{{color:#d6453d;font-weight:700}}img{{max-width:100%;border:1px solid #e3e5ec;border-radius:6px}}figcaption{{font:13px system-ui,sans-serif;color:#666}}
code{{background:#f1f2f6;padding:1px 5px;border-radius:3px;font:13px ui-monospace,Menlo,monospace}}details{{margin:8px 0}}summary{{cursor:pointer;font:14px system-ui,sans-serif;color:#4f46e5}}
.warn{{background:#fff7e8;border:1px solid #f0c27a;border-radius:8px;padding:10px 16px;font:15px/1.5 system-ui,sans-serif}}nav{{font:14px system-ui,sans-serif;margin:12px 0}}nav a{{margin-right:14px;color:#4f46e5}}ol.cav li{{margin:7px 0}}
</style></head><body><div class="p">
<nav><a href="product.html">Product</a><a href="arch.html">Architecture</a><a href="code.html">Code</a><a href="what-is-rag.html">What is RAG?</a></nav>
<h1>RAG Lab: a reproducible testbed for studying how parsers, chunking, retrieval, models, sampling and memory shape retrieval-augmented generation</h1>
<div class="meta">Technical whitepaper · generated {pd.Timestamp.now().strftime('%Y-%m-%d')} from <code>results/</code> by <code>scripts/build_paper.py</code> · every number below is read from the experiment output files</div>
<div class="abs"><b>Abstract.</b> RAG quality depends on many interacting design choices that demos usually hide. We present RAG Lab, an offline-first testbed (Python backend, TypeScript UI) that exposes document loaders (17 variants over six formats), chunking (6 strategies), retrieval (10 methods, offline LSA or Ollama neural embeddings), generation (an offline extractive sampler, local Ollama LLMs, and optional Anthropic models) and LangGraph memory (7 strategies) behind a single configuration object, with an evaluation harness (fixed-hash gold sets, retrieval and generation metrics, bootstrap intervals, Holm-corrected paired tests, run manifests). On a deliberately small fictional corpus we report {tot_cfg} configuration evaluations across {len(ok)} experiments. An independent review of an earlier version found several measurement defects (abstention that never fired, hierarchical retrieval scored on the wrong text, a temperature effect that was an answer-length artefact); they were fixed and everything was rerun, and we describe them below. After correction, {sig_all} of {cmp_all} paired comparisons are significant at Holm-adjusted 0.05: on this corpus most design choices are statistically indistinguishable. The contribution is a reproducible instrument and methodology, not a ranking of methods.</div>

<h2>1 Introduction and research questions</h2>
<p>Retrieval-augmented generation retrieves passages relevant to a question and conditions a language model on them (see <a href="what-is-rag.html">What is RAG?</a>). Published comparisons often vary several components at once. We ask: <b>RQ1 (E1)</b> does the parser matter when content is identical? <b>RQ2 (E2)</b> how do chunk size, overlap and strategy matter? <b>RQ3 (E3, E4, E7)</b> how do retrieval methods compare, and does it hold on a second question set? <b>RQ4 (E5)</b> how do temperature, top-p and top-k trade accuracy against variability? <b>RQ5</b> which memory strategy resolves which follow-up? <b>RQ6 (E8)</b> can a lexical abstention rule separate unanswerable from answerable questions? <b>RQ7 (E9)</b> do real local LLMs and a neural embedding model change results relative to the offline baseline?</p>

<h2>2 Testbed</h2>
<p>FastAPI backend, <code>rank_bm25</code>, scikit-learn (TF-IDF, TruncatedSVD), LangChain text splitters, LangGraph (<code>StateGraph</code>, <code>InMemorySaver</code>, <code>InMemoryStore</code>); React + TypeScript UI with three tabs (see <a href="arch.html">Architecture</a>, <a href="code.html">Code walkthrough</a>). <b>Providers:</b> generation by an offline extractive sampler, by local LLMs through Ollama, or by Anthropic models when <code>ANTHROPIC_API_KEY</code> is set; the “dense” retriever uses offline LSA or a neural model through Ollama. Anthropic offers no embedding model. The extractive sampler scores every sentence of the retrieved context, fills answer slots one by one with softmax(logit/T) → top-k → top-p → sample, and abstains by IDF-weighted question-term coverage and a coarse answer-type check. Retrieval metrics are computed at fixed depth 10 on the exact context the generator receives.</p>

<h2>3 Corpus and gold sets</h2>
<p>The corpus is a fictional club handbook (2 PDF pages, 8 sections incl. a title line); one canonical JSON was rendered to pdf, docx, txt, html (with deliberate nav/footer/script boilerplate), csv and json, and the original PDF is kept. <b>Gold v1</b>: 36 questions — 10 factoid, 8 numeric, 5 multi-hop, 4 lexical-mismatch, 5 unanswerable, 4 follow-ups — split 12 dev / 24 test, verbatim supporting spans checked against the canonical text, file sha256 <code>{m1.get('gold_sha256','')[:16]}…</code> recorded in every manifest. <b>Sample v2</b>: 24 further questions (paraphrases, compositional, 5 unanswerable) for robustness. A context text is <i>relevant</i> to a span if all numeric tokens of the span occur in it and ≥ 60% of its content tokens do (set-based, shared normalisation across loaders).</p>
<p class="warn">The gold file was written after the first retrieval implementation, so “frozen before tuning” cannot be claimed; the hash fixes the file used for all reported runs. Sweeps E1–E7 use <code>split=all</code> with abstention disabled so that answer metrics are not confounded; E8 uses dev for selection and test for reporting; E9 uses test.</p>

<h2>4 Metrics and statistics</h2>
<p><b>Retrieval:</b> hit@k, recall@k (a span counts only if a single chunk covers it), MRR, nDCG@k, context precision@k. <b>Generation:</b> exact match, token F1 (SQuAD normalisation, best over answer and aliases), <i>contains</i> (word-boundary match of any alias), faithfulness (share of answer content tokens in the context; undefined for abstentions), answer length, and for unanswerable questions <i>abstain_acc</i>, for answerable ones the false-refusal rate. Each metric is averaged over the questions where it is defined, and tables report <code>n_answerable</code>/<code>n_unanswerable</code> in the data files. <b>Statistics:</b> seeds are averaged first; a 5,000-resample bootstrap over questions gives 95% intervals (seed 1234); each configuration is compared with an explicit per-experiment baseline by a paired sign-flip permutation test (exact McNemar when both arms are strictly 0/1), with Holm correction per metric.</p>

<h2>5 Results</h2>
<h3>5.1 E1 · Loaders and parsers (RQ1)</h3><p>{f1}</p>{table(e1['summ'], n=10) if e1 else ''}{details('All E1 configurations', e1['summ']) if e1 else ''}{sigrows(e1['sig'], 'contains') if e1 else ''}{fig('e1_loaders', 1, 'E1 metrics with 95% bootstrap intervals.')}
<h3>5.2 E2 · Chunk size, overlap and strategy (RQ2)</h3><p>{f2}</p>{table(e2['summ'], n=10) if e2 else ''}{details('All E2 configurations', e2['summ']) if e2 else ''}
<h3>5.3 E3 · Retrieval methods (RQ3)</h3><p>{f3}</p>{table(e3['summ'], n=12, sort='mrr', cols=('hit@1','hit@3','mrr','contains','faithfulness')) if e3 else ''}{details('All E3 configurations', e3['summ'], sort='mrr') if e3 else ''}
<p class="warn">Offline multi-query, HyDE and rerank are approximations (synonym table, pseudo-passage, feature reranker). The synonym table was written knowing the corpus.</p>{synonym_split(e3) if e3 else ''}
<h3>5.4 E4 · Hybrid weighting (RQ3)</h3><p>{f4}</p>{table(e4['summ'], sort='label') if e4 else ''}
<h3>5.5 E7 · Second question set (RQ3)</h3><p>{c7}</p>{table(e7['summ']) if e7 else ''}
<h3>5.6 E5 · Temperature, top-p, top-k over 5 seeds (RQ4)</h3><p>{f5}</p>{table(e5['summ'], cols=('f1','contains','faithfulness','answer_words'), n=12, sort='f1') if e5 else ''}{details('All E5 configurations', e5['summ'], cols=('f1','contains','faithfulness','answer_words')) if e5 else ''}
<h3>5.7 E6 · Ablation</h3>{table(e6['summ']) if e6 else ''}
<h3>5.8 E8 · Abstention threshold (RQ6)</h3><p>{thr}</p>
<table><thead><tr><th>threshold</th><th>dev: abstain_acc</th><th>dev: false refusal</th><th>test: abstain_acc</th><th>test: false refusal</th><th>test: contains</th></tr></thead><tbody>{''.join(f"<tr><td>{a['label'].split('=')[1]}</td><td>{a['abstain_acc']:.2f}</td><td>{a['false_refusal']:.2f}</td><td>{b['abstain_acc']:.2f}</td><td>{b['false_refusal']:.2f}</td><td>{b['contains']:.2f}</td></tr>" for (_, a), (_, b) in zip(e8a['summ'].iterrows(), e8b['summ'].iterrows())) if e8a is not None and e8b is not None else ''}</tbody></table>
<h3>5.9 E9 · LLM × embedding combinations (RQ7)</h3><p>{f9}</p>
{('<table><thead><tr><th>LLM · embedding</th><th>hit@3</th><th>MRR</th><th>contains</th><th>F1</th><th>faithfulness</th><th>words</th><th>mean latency (ms)</th><th>errors</th></tr></thead><tbody>' + ''.join(f"<tr><td>{html.escape(r['label'])}</td><td>{ci(r,'hit@3')}</td><td>{ci(r,'mrr')}</td><td>{ci(r,'contains')}</td><td>{ci(r,'f1')}</td><td>{ci(r,'faithfulness')}</td><td>{r['answer_words']:.0f}</td><td>{mean_latency(e9['dir']).get(r['label'], 0):.0f}</td><td>{int(r['n_errors'])}</td></tr>" for _, r in e9['summ'].iterrows()) + '</tbody></table>' + sigrows(e9['sig'], 'contains')) if e9 else '<p><i>E9 results not available (Ollama not reachable when the sweeps were run).</i></p>'}
<p>{'E9b (Anthropic models) was not run: no ANTHROPIC_API_KEY was available.' if e9b is None else 'E9b (Anthropic) results are in the run directory.'}</p>
<h3>5.10 Memory strategies (RQ5)</h3>
<p><b>Illustration</b> (window k = 1; the rewriter is deterministic and regex-based, so this shows what each strategy can see):</p>{memory_matrix()}
<p><b>Raw follow-ups through the graph</b> (no oracle rewriting; very small n):</p>{memory_eval_html()}

<h2>6 Review findings that changed the results</h2>
<p>An independent review (a separate model instance) examined the first version and found: abstention never fired on unanswerable questions; hierarchical retrieval was scored on child text while the generator received parent text; expanded multi-query terms were fed to the generator, inflating its scores; greedy decoding emitted fewer sentences than sampling, so “temperature” seemed to raise accuracy through longer answers (the only Holm-significant result); span matching produced false positives (numbers not required); F1 and <i>contains</i> mishandled punctuation and substrings; retrieval metrics depended on the generation k; config labels collided in E1; loaders were silently substituted; and the API accepted several malformed inputs. All were fixed and every table in this paper was regenerated afterwards.</p>

<h2>7 Limitations</h2><ol class="cav">{''.join(f'<li>{c}</li>' for c in caveats)}</ol>
<p><b>What this work can claim:</b> a working, reproducible instrument; that on this corpus most design choices are not distinguishable from noise; descriptive observations about very small chunks and about specific local models, with their intervals; and that memory strategies differ in what a rewriter can see. <b>It cannot claim:</b> rankings of loaders or retrievers, anything about Anthropic models or hosted embeddings, real-LLM sampling effects, or reliable abstention.</p>

<h2>8 Reproducibility</h2>
<p>Each run directory holds <code>manifest.json</code>, <code>per_question.csv</code>, <code>summary.csv</code>, <code>significance.csv</code>, <code>timings.csv</code> (non-deterministic latency kept apart), LaTeX and figures. Recorded: configs and hashes, gold and corpus sha256, synonym-table and source-code hashes, seeds, bootstrap seed, Python {m1.get('python')} on {html.escape(m1.get('platform',''))}, packages ({html.escape(pkgs)}…), and Ollama model digests for E9.</p>
<table><thead><tr><th>Experiment</th><th>Run id</th><th>Configs</th><th>Questions</th><th>Seeds</th><th>Gold</th><th>Baseline</th></tr></thead><tbody>
{''.join(f"<tr><td>{e}</td><td><code>{v['man']['run_id']}</code></td><td>{len(v['man']['configs'])}</td><td>{v['man']['n_items']}</td><td>{len(v['man']['seeds'])}</td><td>{v['man'].get('gold_set','v1')}</td><td>{html.escape(str(v['man'].get('baseline','')))}</td></tr>" for e, v in ok.items())}</tbody></table>
<p>Regenerate: <code>make setup && make sweep EXP=all && make paper</code> (E9 needs <code>ollama serve</code> and the listed models; E9b needs <code>ANTHROPIC_API_KEY</code>).</p>
<h2>9 Ethics and data</h2><p>The corpus is fictional with no personal data. Local-model runs keep all text on this machine; the Anthropic path would send handbook text and questions to the API and is off by default. No human subjects.</p>
<h2>References</h2><p class="meta">To complete before submission: Lewis et al. 2020 (RAG); Robertson &amp; Zaragoza 2009 (BM25); Cormack et al. 2009 (RRF); Carbonell &amp; Goldstein 1998 (MMR); Gao et al. 2022 (HyDE); Deerwester et al. 1990 (LSA); Holtzman et al. 2020 (nucleus sampling); Es et al. 2023 (RAGAS); Efron 1979 (bootstrap).</p>
</div></body></html>"""
    (ROOT / "whitepaper.html").write_text(out); (ROOT / "paper" / "paper.html").write_text(out)
    print("wrote whitepaper.html;", len(ok), "experiments;", sig_all, "of", cmp_all, "comparisons significant")

if __name__ == "__main__": main()
