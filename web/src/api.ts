import type { Json, RagConfig } from './types'
async function j(path: string, body?: Json) {
  const r = await fetch('/api' + path, body === undefined ? undefined : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`)
  return r.json()
}
export const api = {
  setKey: (provider: string, key: string) => j('/keys', { provider, key }),
  clearKey: async (provider: string) => { const r = await fetch('/api/keys/' + provider, { method: 'DELETE' }); if (!r.ok) throw new Error(await r.text()); return r.json() },
  health: () => j('/health'), models: () => j('/models'), catalog: () => j('/catalog'), documents: () => j('/documents'),
  upload: async (f: File) => { const fd = new FormData(); fd.append('file', f); const r = await fetch('/api/documents/upload', { method: 'POST', body: fd }); if (!r.ok) throw new Error(await r.text()); return r.json() },
  parse: (doc_id: string, loader_ids: string[]) => j('/parse', { doc_id, loader_ids }),
  suggest: (doc_id: string, loader_id: string, chunker: Json) => j('/suggest', { doc_id, loader_id, chunker }),
  chunk: (doc_id: string, loader_id: string, chunker: Json) => j('/chunk', { doc_id, loader_id, chunker }),
  chat: (question: string, config: RagConfig) => j('/chat', { question, config }),
  compare: (question: string, base_config: RagConfig, path: string, values: Json[]) => j('/compare', { question, base_config, path, values }),
  memTypes: () => j('/memory/types'), memGraph: () => j('/memory/graph'),
  memChat: (b: Json) => j('/memory/chat', b), memHistory: (t: string) => j(`/memory/threads/${t}/history`), memState: (t: string) => j(`/memory/threads/${t}/state`),
  memReset: (t: string) => j(`/memory/threads/${t}/reset`, {}), memDemo: (b: Json) => j('/memory/demo', b),
  gold: (name = 'v1') => j('/evals/gold?name=' + name).catch(() => []), experiments: () => j('/evals/experiments'), runs: () => j('/evals/runs'),
  runEval: (b: Json) => j('/evals/run', b), runStatus: (id: string) => j(`/evals/runs/${id}`), runResults: (id: string) => j(`/evals/runs/${id}/results`),
}
