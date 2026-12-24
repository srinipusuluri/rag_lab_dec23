# RAG Lab — how RAG hyperparameters change document-search quality

**Aim.** Retrieval-Augmented Generation (RAG) pipelines have many settings — PDF parser, chunk size and overlap, chunking strategy, retrieval method, embedding model, number of chunks, LLM, temperature, top-p, top-k, query rewriting, reranking — and most tutorials pick them by habit. This project **measures** what each one does to *document-search quality* (does the right passage come back?) and *answer quality* (does the model answer correctly from it?), on a **real 60-page public report** with **real local LLMs**, with confidence intervals and significance tests so that noise is not mistaken for effects.

It is two things in one repo:
1. **An interactive lab** (FastAPI + React/TypeScript) where you change every knob and see retrieved chunks, highlighted matched words, score breakdowns, sampling traces and token probabilities. LangGraph memory demos are included.
2. **A reproducible study** (14 experiments, R1–R14) whose numbers feed a whitepaper.

## 📄 Read the documents

GitHub shows `.html` files as source, so the links below open them rendered through [htmlpreview.github.io](https://htmlpreview.github.io/) (a third-party viewer; large pages can take a few seconds). The second link on each row is the raw file in the repo.

| Document | View rendered | In the repo |
|---|---|---|
| **Whitepaper** — hyperparameter study, conclusions, recommended settings, appendices (advanced RAG, glossary) | [open](https://htmlpreview.github.io/?https://github.com/srinipusuluri/rag_lab_dec23/blob/main/whitepaper.html) | [whitepaper.html](whitepaper.html) · [PDF](whitepaper.pdf) |
| **What is RAG?** — how it works, with the pipeline diagram | [open](https://htmlpreview.github.io/?https://github.com/srinipusuluri/rag_lab_dec23/blob/main/what-is-rag.html) | [what-is-rag.html](what-is-rag.html) |
| **Architecture** — components and data flow | [open](https://htmlpreview.github.io/?https://github.com/srinipusuluri/rag_lab_dec23/blob/main/arch.html) | [arch.html](arch.html) |
| **Code guide** — modules, files, algorithms | [open](https://htmlpreview.github.io/?https://github.com/srinipusuluri/rag_lab_dec23/blob/main/code.html) | [code.html](code.html) |
| **Product overview** | [open](https://htmlpreview.github.io/?https://github.com/srinipusuluri/rag_lab_dec23/blob/main/product.html) | [product.html](product.html) |

The same pages are inside the app (tabs *Architecture, Code, Product, What is RAG, Whitepaper*). If you enable GitHub Pages for this repo (Settings → Pages → branch `main`, folder `/`), they will also be available at `https://srinipusuluri.github.io/rag_lab_dec23/<file>.html`.

## 🔬 What the study found (real report, local models)

Corpus: *AI Index Report 2026*, chapter 4 (Stanford HAI). 53 questions (47 answerable, 6 unanswerable). Models: llama3.2:3b, llama3.1:8b, qwen3:8b via Ollama; embeddings: offline LSA vs `nomic-embed-text`. "Significant" = Holm-adjusted p &lt; 0.05 against the experiment's baseline. Of 226 comparisons, 46 were significant — **most knobs are indistinguishable from noise at this sample size**.

| Rank | Hyperparameter | What happened | Evidence |
|---|---|---|---|
| 1 | **Chunk size** | MRR ≈ 0.3 at 100 chars → 0.49 at 200 → 0.71–0.78 at 400 → 0.83–0.88 at 800–1600. With an LLM, 500-char chunks answered 0.77 correctly at k=3 vs 0.45 for 200-char chunks. | significant |
| 2 | **Embedding model** | nomic-embed-text over offline LSA: dense MRR 0.73→0.82, hybrid 0.78→0.86. | significant (retrieval) |
| 3 | **LLM** | qwen3:8b most accurate (up to 0.91 contains); llama3.1:8b gives the tightest answers (best F1). | F1 differences significant |
| 4 | **Top-k chunks** | More context rescued small chunks (accuracy 0.32→0.60 as k 1→8 at 200 chars). | suggestive |
| 5 | **Temperature** | Flat from 0 to 1.0; degrades at 1.5 for the llamas. | only llama3.1 T=1.5 significant |
| 6 | **Retrieval method** | MRR 0.73–0.80 across ten methods; parent-document (hierarchical) had the best hit@3 (0.96). | not significant offline |
| 7 | Parser, chunk strategy, overlap, top-p, sampling top-k, hybrid α, MMR λ | No reliable effect. | none significant |
| 8 | **Query rewriter / HyDE / feature reranker** | With local LLMs these *lowered* MRR by 0.11–0.14; an LLM reranker was neutral. | drops significant |

**Recommended starting point for numeric fact lookup:** 500–800 character chunks, hybrid (RRF) retrieval with a neural embedding, k = 3–5, temperature 0–0.3, defaults for top-p/top-k. The whitepaper gives settings for other use cases (long answers, exact-term lookup, low latency, highest accuracy, …) and a tuning order. These are findings from one corpus and a small AI-written question set — re-run the sweeps on your own documents.

<p align="center">
<img src="results/r2a_chunk_size-20261223-132748-1c86/figs/metrics.png" alt="Chunk size × overlap: hit@3, F1, contains with bootstrap CIs" width="100%"><br>
<sub>R2a — chunk size × overlap (hit@3, contains, F1 with 95% bootstrap CIs)</sub>
</p>
<p align="center">
<img src="results/r4_embeddings-20261223-132822-d7ea/figs/metrics.png" alt="Embedding model comparison" width="100%"><br>
<sub>R4 — LSA vs nomic-embed-text across retrieval methods</sub>
</p>
<p align="center">
<img src="results/r5_temperature-20261223-144802-56ba/figs/metrics.png" alt="Temperature by LLM" width="100%"><br>
<sub>R5 — temperature × LLM</sub>
</p>

### The 14 experiments

| ID | Question studied |
|---|---|
| R1 | Which PDF parser (pypdf page/layout, pdfminer, pdfplumber)? |
| R2a / R2b | Chunk size × overlap; chunking strategy (fixed, recursive, sentence, semantic) |
| R3 | Ten retrieval methods (BM25, TF-IDF, dense, hybrid RRF/weighted, hierarchical, MMR, multi-query, rerank, HyDE) |
| R4 | Offline LSA vs neural embedding |
| R5 / R6 | Temperature × LLM; top-p × top-k |
| R7 | Chunk size × k with a real LLM |
| R8 | LLM × embedding combinations |
| R9 / R10 | Top-p and top-k on their own |
| R11 / R12 | Hybrid weight α; MMR λ |
| R13 / R14 | Query rewriter and reranker, with vs without (offline and LLM versions) |

Each run folder under [`results/`](results/) holds `summary.csv`, `per_question.csv`, `significance.csv`, `manifest.json` and a figure.

### Metrics in one line each
**hit@k** – a correct chunk is among the top k · **MRR** – 1 ÷ rank of the first correct chunk · **contains** – the answer includes the gold string · **F1** – token overlap with the gold answer · **CI** – bootstrap 95% interval over questions · **Holm** – multiple-comparison correction. Full glossary: Appendix C of the whitepaper.

## Quick start

The app runs fully offline by default (BM25, TF-IDF, LSA and an extractive "mock" generator). Local LLMs via **Ollama**, and hosted models via **Anthropic** or **Hugging Face**, are optional.

```bash
make setup     # venv, pip, npm ci, generate the six sample document formats
make dev       # backend http://localhost:18432 + UI http://localhost:5173
make test      # pytest + TypeScript build
```

Requirements: Python 3.11+ (developed on 3.14), Node 20+ (developed on 24). Set `BACKEND_PORT` to move the backend. Optional: [Ollama](https://ollama.com) running locally.

## What is in the UI

| Tab | What it does |
|---|---|
| **Chatbot & Hyperparameters** | Ask questions over a document and change every knob. Sub-tabs: *Chatbot* (answer, retrieved chunks with the **matched words highlighted**, per-method score bars, sampling trace, per-token probabilities for real LLMs when the provider returns them), *Parser inspector* (compare how each loader parses the same file), *Compare runs* (one question, one parameter varied, each column with a red note explaining how that value affects the result). Hover the ⓘ next to any control for what it does and what each value means. |
| **Memory** | The LangGraph graph (load memory → rewrite query → retrieve/generate → update memory), seven memory types (none, window, buffer, summary, entity, semantic, combo), state and checkpoint history, and a demo matrix. |
| **Evals** | Gold sets, one-click experiments, a leaderboard with 95% confidence intervals, Holm-corrected significance tests, a **Model combinations** panel (LLM × embedding grid), and CSV/PNG exports. |
| **Architecture / Code / Product / What is RAG / Whitepaper** | The project's HTML documents shown inside the app. |

### Models and keys

* **Mock + LSA (default)** – offline, deterministic. The "dense" retriever here is LSA (TF-IDF → SVD), *not* a neural model.
* **Ollama** – LLMs and embedding models installed locally are listed automatically (`ollama pull nomic-embed-text` for neural embeddings). Nothing leaves your machine.
* **Anthropic** and **Hugging Face** – pick one in the LLM (or embedding) dropdown and the UI asks for your key. The key is sent to the local backend and held **in its memory only** for the session; it is never written to disk, returned by the API, or saved in run manifests. Environment variables `ANTHROPIC_API_KEY` / `HF_TOKEN` also work. Retrieved text is sent to the provider you select. Anthropic offers no embedding model.
* Token probabilities need a provider that returns log-probabilities (Ollama ≥ 0.12.11, some Hugging Face providers). Anthropic does not expose them; the UI says when none were returned.

## Running experiments

Experiments are YAML files in `experiments/`; each declares a gold set, a baseline and a grid of settings. Results go to `results/<experiment>-<timestamp>/` (`summary.csv`, `per_question.csv`, `significance.csv`, `timings.csv`, `manifest.json`, figures).

```bash
make gold-real                # (re)build + verify the real-data question set from the PDF
make sweep-real               # R1–R14: real report + Ollama models (slow: hours)
make paper                    # whitepaper.html (all numbers read from results/)
make pdf                      # whitepaper.pdf via headless Chrome
make sweep EXP=e3_methods     # developer experiments on the fictional sample handbook (not in the paper)
```

| Series | Corpus | Generators | Questions | In the whitepaper? |
|---|---|---|---|---|
| **R1–R14** | **Real**: *AI Index Report 2026*, chapter 4 (Stanford HAI), `data/uploads/ai_index_2026_ch4.pdf` | offline mock for retrieval-only runs; Ollama llama3.2:3b, llama3.1:8b, qwen3:8b for answer metrics | `data/gold/gold_real_ai_index_v1.jsonl` (53; 47 answerable, 6 unanswerable) | **Yes – the only results reported** |
| E1–E9 | `data/source/handbook.pdf`, a **fictional** club handbook | offline mock, Ollama | `gold_v1.jsonl`, `gold_sample_v2.jsonl` | No – regression/demo data used to develop and test the harness |

R1–R14 cover: PDF parser, chunk size × overlap, chunking strategy, ten retrieval methods, LSA vs `nomic-embed-text`, temperature × LLM, top-p × top-k, top-p and top-k alone, hybrid weight α, MMR λ, query rewriter and reranker with vs without (offline and LLM versions), context size with a real LLM, and LLM × embedding combinations.

### How to read the results

* Metrics: hit@k, MRR, recall@3 (computed at fixed depth 10 on the exact context given to the generator); `contains`, token F1, false-refusal and abstention accuracy for answers.
* Statistics: bootstrap 95% CIs over questions; paired permutation / exact McNemar tests against each experiment's baseline, Holm-corrected within the experiment. **Most differences are not significant at these sample sizes** – the whitepapers report this.
* Known biases (stated in the papers): the real-data questions were written by an AI assistant, skew numeric and are few; retrieval metrics favour large chunks; the E-series corpus is fictional and tiny.
* The real corpus PDF is a third-party public report. It is used only as a test input and should not be redistributed with the repository; download it from Stanford HAI and place it in `data/uploads/`.

## Layout

```
backend/app/        FastAPI app: ingest/ chunking/ retrieval/ generation/ memory/ evals/ api/ explain/
backend/tests/      pytest suite (regression tests for every validator finding)
web/src/            React + TypeScript UI (tabs/Chat, Memory, Evals; components.tsx; App.tsx)
web/public/docs/    links to the HTML documents shown in the UI
experiments/        YAML experiment definitions (R1–R14 for the paper; E1–E9b developer sets)
data/               sample handbook (+ generated formats), gold sets, uploads
results/            real-data experiment outputs (CSV, manifests); E-series and scratch outputs are git-ignored
scripts/            dev server, format generator, gold-set builder, paper builders
```

## Security notes

The backend binds to localhost by default, has no authentication, and only accepts browser requests from `localhost` / `127.0.0.1` origins (CORS); do not expose it on a network. Uploads are size- and type-limited. API keys entered in the UI live in backend process memory only.
