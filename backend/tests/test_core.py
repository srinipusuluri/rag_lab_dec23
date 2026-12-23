import numpy as np, pytest
from fastapi.testclient import TestClient
from app.main import app
from app.ingest.loaders import LOADERS, load
from app.registry import get_doc
from app.chunking.chunkers import chunk
from app.schemas import *
from app.pipeline import run_rag
from app.retrieval.fusion import rrf, weighted
from app.retrieval.indexes import LsaIndex
from app.evals import metrics, stats
from app.evals.gold import load_gold
from app.ingest.normalize import normalize_for_match
from app.memory import graph as G

client = TestClient(app)

@pytest.mark.parametrize("lid", list(LOADERS))
def test_every_loader_nonempty(lid):
    s = LOADERS[lid]; doc = "sample_pdf" if s.format == "pdf" else f"gen_{s.format}"
    r = load(get_doc(doc)["path"], lid)
    assert r["n_chars"] > 500 and not r["warnings"]

def test_html_boilerplate_difference():
    naive = load(get_doc("gen_html")["path"], "html_bs4_text")["text"]; clean = load(get_doc("gen_html")["path"], "html_structure")["text"]
    assert "Cookie Settings" in naive and "Cookie Settings" not in clean

def test_pdfplumber_finds_sections():
    r = load(get_doc("sample_pdf")["path"], "pdf_pdfplumber_font")
    assert {"Meetings", "Safety Rules", "Leadership"} <= set(r["sections_detected"])

def test_chunk_overlap_and_parents():
    docs = load(get_doc("gen_txt")["path"], "txt_raw")["documents"]
    ch = chunk(docs, ChunkerCfg(strategy="recursive", size=200, overlap=50))
    assert all(len(c["text"]) <= 200 for c in ch) and len(ch) > 5
    pc = chunk(docs, ChunkerCfg(strategy="parent_child", size=150, overlap=0, parent_size=600))
    assert all(c["parent_id"] and c["parent_text"] for c in pc)

def test_rrf_hand_example():
    out = rrf([[0, 1], [1, 0]], k=60); assert out[0] == pytest.approx(1/61 + 1/62) == pytest.approx(out[1])
    out = rrf([[2, 0], [2, 1]], k=60); assert out[2] > out[0]

def test_weighted_extremes():
    d, s = np.array([1., 0., .5]), np.array([0., 1., .5])
    assert weighted(d, s, 1.0).argmax() == 0 and weighted(d, s, 0.0).argmax() == 1

def test_lsa_dims_capped_on_tiny_corpus():
    LsaIndex(["a b c", "b c d", "c d e"], dims=64)

def test_bm25_room_214():
    r = run_rag("Where is Room 214?", RagConfig(retrieval=RetrievalCfg(method="bm25", k=2)))
    assert "214" in r["retrieved"][0]["text"]

def test_determinism_and_seed():
    c = RagConfig(generation=GenCfg(temperature=0.0)); assert run_rag("How much are yearly dues?", c)["answer"] == run_rag("How much are yearly dues?", c)["answer"]
    h = RagConfig(generation=GenCfg(temperature=1.2, seed=3)); assert run_rag("What does the Build team do?", h)["answer"] == run_rag("What does the Build team do?", h)["answer"]

def test_abstains_on_offtopic():
    assert run_rag("Who won the world cup?", RagConfig())["abstained"]

def test_topk1_is_greedy():
    a = run_rag("What does the Code team do?", RagConfig(generation=GenCfg(temperature=0.0, max_sentences=1)))["answer"]
    b = run_rag("What does the Code team do?", RagConfig(generation=GenCfg(temperature=1.5, top_k=1, max_sentences=1, seed=7)))["answer"]
    assert a == b

def test_metrics_fixture():
    spans = [dict(text="Yearly dues are 40 dollars")]
    m = metrics.retrieval_metrics(["unrelated text here", "Yearly dues are 40 dollars which pay for a shirt", "x"], spans)
    assert m["mrr"] == 0.5 and m["hit@1"] == 0 and m["hit@3"] == 1
    assert m["ndcg@3"] == pytest.approx(1 / np.log2(3))
    assert metrics.f1("40 dollars", "40 dollars") == 1.0 and metrics.f1("a b", "c d") == 0.0

def test_stats():
    x = np.random.default_rng(0).normal(0.5, 0.1, 50); mean, lo, hi = stats.bootstrap_ci(x); assert lo < mean < hi
    assert stats.paired_permutation(x, x) == 1.0
    assert stats.mcnemar([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert stats.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]

def test_gold_spans_match_canonical():
    import json; from app.config import DATA
    canon = json.load(open(DATA / "canonical/handbook.json")); allt = normalize_for_match(" ".join(p for s in canon["sections"] for p in s["paragraphs"]))
    g = load_gold(); assert len(g) == 36
    assert sum(not i["answerable"] for i in g) >= 5 and sum(i["type"] == "followup" for i in g) >= 4
    for i in g:
        for s in i["supporting_spans"]: assert normalize_for_match(s["text"]) in allt, i["id"]

def test_memory_ordinal_entity_vs_none():
    r = G.run_demo("ordinal", ["none", "entity"], RagConfig(), window_k=1)["by_type"]
    assert not r[0]["correct"] and r[1]["correct"]
    G.reset_store("x")

def test_api_smoke():
    assert client.get("/api/health").json()["status"] == "ok"
    cat = client.get("/api/catalog").json(); assert len(cat["retrievers"]) == 11
    r = client.post("/api/chat", json=dict(question="How much are yearly dues?", config=RagConfig().model_dump())).json(); assert "40" in r["answer"]
    p = client.post("/api/parse", json=dict(doc_id="gen_html", loader_ids=["html_bs4_text", "html_structure"])).json(); assert len(p["pairwise"]) == 1
    assert "mermaid" in client.get("/api/memory/graph").json()


# ---------------- regression tests for validator findings + provider selection ----------------
from app.textutil import split_sentences
from app.pipeline import ConfigError, validate_providers, candidate_contexts, context_text
from app.generation import ollama_llm, mock_llm

def test_abbreviation_not_split():
    assert split_sentences("Ask the advisor, Mr. Pusuluri, for a waiver. Nobody else is told.")[0].endswith("waiver.")

def test_span_match_requires_numbers():
    spans = [dict(text="from 3:45 PM to 5:30 PM")]
    assert metrics.retrieval_metrics(["Office hours are from noon to 2 PM."], spans)["hit@1"] == 0.0
    assert metrics.retrieval_metrics(["The club meets from 3:45 PM to 5:30 PM in Room 214."], spans)["hit@1"] == 1.0

def test_contains_word_boundary_and_punctuation():
    assert not metrics.contains("There are 400 members", "40") and metrics.contains("Dues are 40 dollars.", "40 dollars")
    assert not metrics.contains("Mayor spoke", "May")
    assert metrics.f1("Dues are 40 dollars.", "40 dollars") > 0.6

def test_number_of_answer_sentences_independent_of_sampling():
    for t, k, p in [(0.0, 50, 1.0), (1.0, 50, 1.0), (1.5, 1, 1.0), (1.0, 50, 0.3), (0.5, 5, 0.9)]:
        r = run_rag("What does the Build team do?", RagConfig(generation=GenCfg(temperature=t, top_k=k, top_p=p, seed=2, max_sentences=2, abstain_threshold=0.0)))
        assert sum(c["chosen"] for c in r["sampling_trace"]["candidates"]) == 2 or r["sampling_trace"]["n_candidates"] < 2

def test_unanswerable_deadline_abstains_but_answerable_does_not():
    cfg = RagConfig(generation=GenCfg(abstain_threshold=0.3))
    assert run_rag("What is the deadline for paying dues?", cfg)["abstained"]
    assert run_rag("How much are yearly dues?", cfg)["answer"].count("40") == 1

def test_hierarchical_scored_on_context_sent_to_generator():
    cfg = RagConfig(loader_id="pdf_pdfplumber_font", chunker=ChunkerCfg(strategy="parent_child", size=150, overlap=0), retrieval=RetrievalCfg(method="hierarchical", k=2))
    r = run_rag("When is the Regional Maker League held?", cfg)
    assert r["context"][0]["text"] == r["retrieved"][0]["parent_text"] != r["retrieved"][0]["text"]
    assert candidate_contexts("When is the Regional Maker League held?", cfg)[0] == r["context"][0]["text"]

def test_loader_format_mismatch_is_400_not_silent():
    c = client.post("/api/chat", json=dict(question="x?", config=RagConfig(loader_id="docx_styles").model_dump()))
    assert c.status_code == 400 and "reads docx" in c.text
    assert client.post("/api/parse", json=dict(doc_id="gen_csv", loader_ids=["html_structure"])).status_code == 400

def test_api_rejects_bad_input():
    assert client.get("/api/evals/runs/..%2f../export?fmt=zip").status_code in (400, 404)
    assert client.get("/api/evals/runs/nope/export").status_code == 404
    bad = RagConfig().model_dump(); bad["retrieval"]["nope"] = 1
    assert client.post("/api/chat", json=dict(question="x?", config=bad)).status_code == 422
    assert client.post("/api/evals/run", json=dict(grid={"retrieval.nope": [1]})).status_code == 400
    assert client.post("/api/documents/upload", files={"file": ("a.pdf", b"")}).status_code == 400

def test_provider_validation(monkeypatch):
    monkeypatch.setattr(ollama_llm, "tags", lambda max_age=8.0: {})
    with pytest.raises(ConfigError): validate_providers(RagConfig(generation=GenCfg(backend="ollama", model="llama3.2:3b")))
    with pytest.raises(ConfigError): validate_providers(RagConfig(retrieval=RetrievalCfg(embedding="ollama:nomic-embed-text:latest")))
    monkeypatch.setattr(ollama_llm, "tags", lambda max_age=8.0: {"llama3.2:3b": dict(size=1, family="llama", params="3B"), "nomic-embed-text:latest": dict(size=1, family="nomic-bert", params="")})
    validate_providers(RagConfig(generation=GenCfg(backend="ollama", model="llama3.2:3b"), retrieval=RetrievalCfg(embedding="ollama:nomic-embed-text:latest")))
    assert list(ollama_llm.llm_models()) == ["llama3.2:3b"] and list(ollama_llm.embed_models()) == ["nomic-embed-text:latest"]

def test_anthropic_requires_key(monkeypatch):
    from app.generation import anthropic_llm
    from app import keys
    monkeypatch.setattr(keys, "get", lambda p: None)
    with pytest.raises(ConfigError): validate_providers(RagConfig(generation=GenCfg(backend="anthropic", model="claude-haiku-5-5")))

def test_hf_requires_token_and_key_endpoint(monkeypatch):
    from app import keys
    monkeypatch.setattr(keys, "_session", {}); monkeypatch.delenv("HF_TOKEN", raising=False); monkeypatch.delenv("HUGGINGFACE_API_KEY", raising=False)
    with pytest.raises(ConfigError): validate_providers(RagConfig(generation=GenCfg(backend="hf", model="Qwen/Qwen2.5-7B-Instruct")))
    with pytest.raises(ConfigError): validate_providers(RagConfig(retrieval=RetrievalCfg(embedding="hf:BAAI/bge-small-en-v1.5")))
    assert client.post("/api/keys", json=dict(provider="hf", key="has space")).status_code == 400
    r = client.post("/api/keys", json=dict(provider="hf", key="hf_testtoken123")); assert r.status_code == 200 and "hf_testtoken123" not in r.text
    validate_providers(RagConfig(generation=GenCfg(backend="hf", model="Qwen/Qwen2.5-7B-Instruct"), retrieval=RetrievalCfg(embedding="hf:BAAI/bge-small-en-v1.5")))
    m = client.get("/api/models"); assert "hf_testtoken123" not in m.text and any(x["id"].startswith("hf|") and x["available"] for x in m.json()["llms"])
    with pytest.raises(ConfigError): validate_providers(RagConfig(generation=GenCfg(backend="hf", model="badid")))
    client.delete("/api/keys/hf"); assert not keys.has("hf")

def test_models_endpoint_has_offline_and_no_anthropic_embeddings():
    m = client.get("/api/models").json()
    assert any(x["id"] == "mock|" and x["available"] for x in m["llms"]) and any(x["id"] == "lsa" for x in m["embeddings"])
    assert all(not e["available"] for e in m["embeddings"] if e["provider"] == "anthropic")

def test_explanations_have_value_tables():
    from app.explain.explanations import EXPLAIN
    for k in ("chunker.size", "retrieval.method", "generation.temperature", "generation.top_p", "generation.top_k", "generation.abstain_threshold"):
        assert len(EXPLAIN[k]["values"]) >= 3, k


def test_highlight_segments_and_missing_terms():
    from app.pipeline import mark_terms
    segs = mark_terms("Yearly dues are 40 dollars. Meetings run Tuesdays.", {"dues", "yearly", "40"})
    assert "".join(s for s, _ in segs) == "Yearly dues are 40 dollars. Meetings run Tuesdays."
    assert [s for s, k in segs if k == 1] == ["Yearly", "dues", "40"]
    r = client.post("/api/chat", json=dict(question="What is the membership fee?", config=RagConfig().model_dump())).json()
    assert "fee" in r["unmatched_terms"] and all("".join(s for s, _ in c["segments"]) == c["text"] for c in r["retrieved"])

def test_token_probs_parsing():
    from app.generation import probs
    ol = dict(message=dict(content="Hi"), logprobs=[dict(token="Hi", logprob=-0.105, top_logprobs=[dict(token="Hi", logprob=-0.105), dict(token="Hello", logprob=-2.4)])])
    oa = dict(choices=[dict(logprobs=dict(content=[dict(token="A", logprob=-0.5, top_logprobs=[])]))])
    t = probs.from_response(ol); assert abs(t[0]["p"] - 0.9) < 0.01 and t[0]["alts"][1][0] == "Hello"
    assert probs.from_response(oa)[0]["token"] == "A" and probs.from_response(dict(message=dict(content="x"))) is None
    assert abs(probs.summary(t)["min_p"] - 0.9) < 0.01 and probs.summary(None) is None
    tiny = [dict(token="a", p=0.99, lp=-0.01, alts=[]), dict(token="b", p=6e-6, lp=-12.0, alts=[]), dict(token="c", p=0.82, lp=-0.2, alts=[])]
    sm = probs.summary(tiny); assert sm["min_p"] < 1e-5 and sm["perplexity"] > 50

def test_llm_reranker_orders_by_llm_grade(monkeypatch):
    from app.retrieval.retrievers import retrieve
    from app.schemas import RetrievalCfg
    chunks = [dict(chunk_id=str(i), text=t, section=None) for i, t in enumerate(["alpha beta gamma", "dues are forty dollars", "robot weighs ten pounds", "meets on tuesday"])]
    class Fake:
        def relevance(self, q, p): return 10.0 if "forty" in p else 1.0
    r = retrieve("how much are dues", chunks, RetrievalCfg(method="rerank_llm", k=2), "k-test", Fake())
    assert r["hits"][0]["idx"] == 1
    with pytest.raises(ValueError): retrieve("x", chunks, RetrievalCfg(method="rerank_llm"), "k-test2", None)
    with pytest.raises(ConfigError): validate_providers(RagConfig(retrieval=RetrievalCfg(method="rerank_llm")))


def test_metric_normalisation_keeps_numbers_apart():
    from app.evals.metrics import contains, mtokens, span_covered
    assert contains("Agents resolved 14%\u201315% more issues per hour.", "14%")
    assert contains("Between $100 billion\u2013$500 billion", "$500 billion")
    assert not contains("It rose 1.5 points", "15") and not contains("grew 27%", "2.7") and not contains("There were 4 studies", "4%")
    assert contains("productivity by 4 percent", "4%") and contains("1,953 companies", "1953")
    sp = mtokens("from $3.40 to $11.40")
    assert not span_covered(sp, mtokens("183 2019 2020 energy 3 40 11")) and span_covered(sp, mtokens("median tripled from $3.40 to $11.40 over"))

def test_highlight_matches_retrieval_tokenizer():
    from app.pipeline import mark_terms
    from app.retrieval.indexes import tok
    segs = mark_terms("Experienced open-source developers met at 3:30.", set(tok("open-source developers at 3:30")))
    hit = [s for s, k in segs if k == 1]; assert "open-source" in hit and "3:30" in hit

def test_candidate_contexts_uses_llm_helper():
    from app.pipeline import candidate_contexts, make_helper
    class Fake:
        def relevance(self, q, p): return 10.0 if "dues" in p.lower() else 0.0
        def rewrite_queries(self, q, n): return [q, "yearly dues"]
        def hypothetical(self, q): return "yearly dues are forty dollars"
    for m in ("rerank_llm", "multi_query", "hyde"):
        cfg = RagConfig(retrieval=RetrievalCfg(method=m, k=3))
        assert candidate_contexts("How much are yearly dues?", cfg, helper=Fake())
    assert make_helper(RagConfig()) is None

def test_cors_locked_and_key_not_echoed():
    r = client.options("/api/keys", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert r.headers.get("access-control-allow-origin") != "*" and "evil" not in r.headers.get("access-control-allow-origin", "")
    r = client.options("/api/keys", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"
    r = client.post("/api/keys", json=dict(provider="nope", key="hf_SECRET_VALUE_123")); assert r.status_code == 422 and "hf_SECRET_VALUE_123" not in r.text
    assert client.post("/api/keys", json=dict(provider="hf", key="x" * 500)).status_code == 400

def test_memory_chat_config_error_is_400(monkeypatch):
    from app import keys
    monkeypatch.setattr(keys, "get", lambda p: None)
    body = dict(thread_id="t-err", user_id="u", message="hello", memory_type="none", window_k=2, rag_config=RagConfig(generation=GenCfg(backend="hf", model="Qwen/Qwen2.5-7B-Instruct")).model_dump())
    assert client.post("/api/memory/chat", json=body).status_code == 400

def test_failed_questions_score_as_failures_and_baseline_must_match():
    from app.evals.runner import failure_metrics, run_sweep
    fm = failure_metrics(dict(answerable=True)); assert fm["contains"] == 0.0 and fm["hit@3"] == 0.0 and fm["mrr"] == 0.0
    with pytest.raises(ValueError): run_sweep(RagConfig(), {"retrieval.k": [1, 2]}, split="dev", name="pytest-bad-baseline", baseline="nope")
