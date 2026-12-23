export type Json = any
export interface ChunkerCfg { strategy: string; size: number; overlap: number; parent_size: number }
export interface RetrievalCfg { method: string; k: number; alpha: number; rrf_k: number; mmr_lambda: number; fetch_k: number; n_queries: number; embedding: string }
export interface GenCfg { backend: string; model: string; temperature: number; top_p: number; top_k: number; max_sentences: number; abstain_threshold: number; seed: number; send_sampling_to_api: boolean }
export interface RagConfig { doc_ids: string[]; loader_id: string; chunker: ChunkerCfg; retrieval: RetrievalCfg; generation: GenCfg }
export interface Retrieved { chunk_id: string; rank: number; score: number; scores: Record<string, number>; section: string | null; text: string; segments?: [string, number][]; matched_terms?: string[]; parent_text?: string | null; page?: number | null }
export interface Candidate { sentence: string; chunk_id: string; logit: number; prob: number; in_top_k: boolean; in_top_p: boolean; allowed: boolean; chosen: boolean }
export interface ChatResp {
  answer: string; abstained: boolean; citations: string[]; retrieved: Retrieved[]; expanded_queries?: string[] | null; notes: string[]
  query_terms?: string[]; unmatched_terms?: string[]
  sampling_trace: { candidates: Candidate[]; note?: string; seed: number; token_probs?: { token: string; p: number; alts: [string, number][] }[] | null; prob_summary?: { n_tokens: number; mean_p: number; min_p: number; perplexity: number } | null }
  timings_ms: Record<string, number>; usage: Record<string, number>; config_hash: string; n_chunks: number; hints: string[]; llm_backend: string
}
export interface Explain { title: string; what: string; raise_: string; lower_: string; tradeoff: string; typical: string; values?: [string, string][] }
export interface Catalog {
  formats: { format: string; doc_ids: string[]; loaders: { id: string; label: string; description: string }[] }[]
  chunkers: string[]; retrievers: string[]; defaults: RagConfig; explanations: Record<string, Explain>; anthropic_available: boolean
}
export interface Doc { doc_id: string; filename: string; format: string; source: string; bytes: number }

export interface ModelOpt { id: string; provider: string; model?: string; label: string; available: boolean; reason?: string | null; size_gb?: number }
export interface Models { llms: ModelOpt[]; embeddings: ModelOpt[]; ollama_available: boolean; anthropic_available: boolean; hf_available: boolean; key_source?: Record<string, string | null>; ollama_host: string }
