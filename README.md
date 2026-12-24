# RAG Lab

A local workbench for studying how each choice in a Retrieval-Augmented Generation (RAG) pipeline changes the answer: **document parser → chunking → retrieval method → embedding model → LLM and sampling settings**. It has a Python (FastAPI) backend, a TypeScript (React + Vite) UI, LangGraph memory demos, and an evaluation harness that produces tables, graphs and a whitepaper.

It runs fully offline by default (BM25, TF-IDF, LSA and an extractive "mock" generator). Local LLMs via **Ollama**, and hosted models via **Anthropic** or **Hugging Face**, are optional.

## Quick start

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

## Documents

[what-is-rag.html](what-is-rag.html) · [arch.html](arch.html) · [code.html](code.html) · [product.html](product.html) · [whitepaper.html](whitepaper.html) · [whitepaper.pdf](whitepaper.pdf) (real report + local LLMs)

## Security notes

The backend binds to localhost by default, has no authentication, and only accepts browser requests from `localhost` / `127.0.0.1` origins (CORS); do not expose it on a network. Uploads are size- and type-limited. API keys entered in the UI live in backend process memory only.
