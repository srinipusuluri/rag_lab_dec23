from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, ConfigDict

class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")

class ChunkerCfg(Strict):
    strategy: Literal["fixed", "recursive", "sentence", "section", "semantic", "parent_child"] = "recursive"
    size: int = Field(400, ge=20, le=5000)
    overlap: int = Field(60, ge=0, le=2000)
    parent_size: int = 1200

class RetrievalCfg(Strict):
    method: Literal["bm25", "tfidf", "dense", "hybrid_rrf", "hybrid_weighted", "hierarchical",
                    "mmr", "multi_query", "rerank", "rerank_llm", "hyde"] = "hybrid_rrf"
    k: int = Field(4, ge=1, le=30)
    alpha: float = 0.5
    rrf_k: int = 60
    mmr_lambda: float = 0.6
    fetch_k: int = 15
    n_queries: int = 3
    embedding: str = Field("lsa", pattern=r"^(lsa|(ollama|hf):[\w.:/-]{1,140})$")   # "dense" retriever backend

class GenCfg(Strict):
    backend: Literal["mock", "anthropic", "ollama", "hf"] = "mock"
    model: str = Field("", max_length=100)     # model id for the anthropic / ollama backends
    temperature: float = Field(0.0, ge=0, le=2)
    top_p: float = Field(1.0, gt=0, le=1)
    top_k: int = Field(50, ge=1, le=200)
    max_sentences: int = 2
    abstain_threshold: float = Field(0.3, ge=0, le=1)
    seed: int = 0
    send_sampling_to_api: bool = False

class RagConfig(Strict):
    doc_ids: list[str] = ["sample_pdf"]
    loader_id: str = "pdf_pypdf_page"
    chunker: ChunkerCfg = ChunkerCfg()
    retrieval: RetrievalCfg = RetrievalCfg()
    generation: GenCfg = GenCfg()

class ChatRequest(Strict):
    question: str = Field(..., min_length=1, max_length=2000)
    config: RagConfig = RagConfig()
    history: list[dict] = []

class ParseRequest(Strict):
    doc_id: str
    loader_ids: list[str]

class ChunkRequest(Strict):
    doc_id: str
    loader_id: str
    chunker: ChunkerCfg = ChunkerCfg()

class CompareRequest(Strict):
    question: str
    base_config: RagConfig = RagConfig()
    path: Optional[str] = None            # e.g. "retrieval.method"
    values: list[Any] = []
    variations: list[dict] = []           # [{label, overrides:{path:value}}]

class MemoryChatRequest(Strict):
    thread_id: str = Field("t1", max_length=64, pattern=r"^[\w.-]+$")
    user_id: str = Field("u1", max_length=64, pattern=r"^[\w.-]+$")
    message: str = Field(..., max_length=2000)
    memory_type: Literal["none", "window", "buffer", "summary", "entity", "semantic", "combo"] = "buffer"
    window_k: int = Field(2, ge=1, le=20)
    rag_config: RagConfig = RagConfig()

class MemoryDemoRequest(Strict):
    script_id: str
    memory_types: list[Literal["none", "window", "buffer", "summary", "entity", "semantic", "combo"]] = ["none", "window", "buffer", "summary", "entity", "semantic", "combo"]
    rag_config: RagConfig = RagConfig()

class EvalRunRequest(Strict):
    experiment_id: Optional[str] = None
    base: RagConfig = RagConfig()
    grid: dict[str, list[Any]] = {}
    split: str = "all"
    seeds: list[int] = [0]
    max_configs: int = Field(200, ge=1, le=500)
