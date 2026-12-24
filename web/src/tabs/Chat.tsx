import { useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../api'
import { Bar, Err, Field, KeyBox, Marked, MatchLegend, TokenProbs, rowMatches, Select, Slider, pathSet } from '../components'
import type { Catalog, ChatResp, Doc, Models, RagConfig } from '../types'

type Props = { cfg: RagConfig; setCfg: (c: RagConfig) => void; cat: Catalog; docs: Doc[]; reloadDocs: () => void; models: Models | null; reloadModels: () => void }
const E = (cat: Catalog, k: string) => cat.explanations[k]
const KEYED = ['anthropic', 'hf']   // selectable before a key exists; the key box appears

function Controls({ cfg, setCfg, cat, docs, reloadDocs, models, reloadModels }: Props) {
  const set = (p: string, v: any) => setCfg(pathSet(cfg, p, v))
  const doc = docs.find(d => d.doc_id === cfg.doc_ids[0])
  const loaders = cat.formats.find(f => f.format === doc?.format)?.loaders ?? []
  const pickDoc = (id: string) => {
    const d = docs.find(x => x.doc_id === id)!; const ls = cat.formats.find(f => f.format === d.format)!.loaders
    setCfg({ ...cfg, doc_ids: [id], loader_id: ls[0].id })
  }
  const m = cfg.retrieval.method
  return (<div className="card">
    <h3>Document & parser</h3>
    <Select label="Document" v={cfg.doc_ids[0]} opts={docs.map(d => ({ value: d.doc_id, label: `${d.filename} (${d.format}, ${d.source})` }))} on={pickDoc} />
    <input type="file" accept=".pdf,.docx,.txt,.html,.csv,.json,.md" onChange={async e => { const f = e.target.files?.[0]; if (f) { try { await api.upload(f); reloadDocs() } catch (x: any) { alert('Upload failed: ' + x.message) } } }} />
    <Select label="Loader / parser" tip={{ ...E(cat, 'loader_id'), values: loaders.map(l => [l.id, l.description] as [string, string]) }} v={cfg.loader_id} opts={loaders.map(l => ({ value: l.id, label: l.label }))} on={v => set('loader_id', v)} />
    <div className="tip">{loaders.find(l => l.id === cfg.loader_id)?.description}</div>
    <h3 style={{ marginTop: 12 }}>Chunking</h3>
    <Select label="Strategy" tip={E(cat, 'chunker.strategy')} v={cfg.chunker.strategy} opts={cat.chunkers} on={v => set('chunker.strategy', v)} />
    <Slider label="Chunk size (chars)" tip={E(cat, 'chunker.size')} v={cfg.chunker.size} min={50} max={2000} step={10} on={v => set('chunker.size', v)} />
    <Slider label="Overlap (chars)" tip={E(cat, 'chunker.overlap')} v={cfg.chunker.overlap} min={0} max={500} step={5} on={v => set('chunker.overlap', v)} />
    <h3 style={{ marginTop: 12 }}>Retrieval</h3>
    <Select label="Method" tip={E(cat, 'retrieval.method')} v={m} opts={cat.retrievers.map(r => ({ value: r, label: ({ dense: 'dense (LSA, offline)', hyde: 'hyde (pseudo-HyDE, offline)', multi_query: 'multi_query (synonym table)', rerank: 'rerank (feature-based)', rerank_llm: 'rerank_llm (LLM grades candidates; needs real LLM)' } as Record<string, string>)[r] ?? r }))} on={v => set('retrieval.method', v)} />
    <Slider label="Top-k chunks" tip={E(cat, 'retrieval.k')} v={cfg.retrieval.k} min={1} max={12} step={1} on={v => set('retrieval.k', v)} />
    {m === 'hybrid_weighted' && <Slider label="Alpha (0 BM25 … 1 dense)" tip={E(cat, 'retrieval.alpha')} v={cfg.retrieval.alpha} min={0} max={1} step={0.05} on={v => set('retrieval.alpha', v)} />}
    {m === 'mmr' && <Slider label="MMR λ" tip={E(cat, 'retrieval.mmr_lambda')} v={cfg.retrieval.mmr_lambda} min={0} max={1} step={0.05} on={v => set('retrieval.mmr_lambda', v)} />}
    <Field label="Embedding model (for dense retrieval)" current={cfg.retrieval.embedding} tip={{ ...E(cat, 'retrieval.embedding'), values: [...(models?.embeddings ?? []).map(o => [o.id, `${o.label}${o.available ? '' : ' — unavailable: ' + (o.reason ?? 'not installed')}`] as [string, string]), ...(E(cat, 'retrieval.embedding').values ?? [])] }}><select value={cfg.retrieval.embedding} onChange={e => set('retrieval.embedding', e.target.value)}>
      {models?.embeddings.map(o => <option key={o.id} value={o.id} disabled={!o.available && !KEYED.includes(o.provider)} title={o.reason ?? ''}>{o.label}{o.available ? '' : KEYED.includes(o.provider) ? ' — key needed' : ' — unavailable'}</option>) ?? <option value="lsa">LSA · offline</option>}</select></Field>
    <h3 style={{ marginTop: 12 }}>Generation</h3>
    <Field label="LLM (provider · model)" current={`${cfg.generation.backend}|${cfg.generation.model}`} tip={{ ...E(cat, 'generation.llm'), values: [...(models?.llms ?? []).map(o => [o.id, `${o.label}${o.available ? '' + (o.size_gb ? ` · ${o.size_gb} GB on disk` : '') : ' — unavailable: ' + (o.reason ?? '')}`] as [string, string]), ...(E(cat, 'generation.llm').values ?? [])] }}><select value={`${cfg.generation.backend}|${cfg.generation.model}`} onChange={e => { const [b, m] = e.target.value.split('|'); setCfg({ ...cfg, generation: { ...cfg.generation, backend: b, model: m } }) }}>
      {cfg.generation.backend === 'hf' && !models?.llms.some(o => o.id === `${cfg.generation.backend}|${cfg.generation.model}`) && <option value={`hf|${cfg.generation.model}`}>huggingface · {cfg.generation.model || '(type an id below)'}</option>}
      {models?.llms.map(o => <option key={o.id} value={o.id} disabled={!o.available && !KEYED.includes(o.provider)} title={o.reason ?? ''}>{o.label}{o.available ? '' : ` — ${o.reason ?? 'unavailable'}`}</option>) ?? <option value="mock|">mock · offline</option>}</select></Field>
    {cfg.generation.backend === 'hf' && <div><label className="muted">Or any other Hugging Face model id (org/name)</label><input value={cfg.generation.model} placeholder="e.g. Qwen/Qwen2.5-7B-Instruct" onChange={e => set('generation.model', e.target.value.trim())} /></div>}
    {(cfg.generation.backend === 'anthropic' || cfg.generation.backend === 'hf') && <KeyBox provider={cfg.generation.backend} models={models} onChange={reloadModels} />}
    {cfg.retrieval.embedding.startsWith('hf:') && cfg.generation.backend !== 'hf' && <KeyBox provider="hf" models={models} onChange={reloadModels} />}
    {cfg.generation.backend !== 'mock' && <div className="tip">{({ ollama: 'Real model: temperature, top-p, top-k and seed are applied by Ollama.', hf: 'Real model: temperature, top-p and seed are sent to Hugging Face; top-k is ignored by its API.', anthropic: 'Real model: only temperature is sent to Anthropic (top-p, top-k and seed are not applied by this app).' } as Record<string, string>)[cfg.generation.backend]} {cfg.generation.backend === 'ollama' ? 'Runs locally via Ollama; nothing leaves this machine.' : `Sends the retrieved text to the ${cfg.generation.backend === 'hf' ? 'Hugging Face Inference' : 'Anthropic'} API.`}</div>}
    <Slider label="Temperature" tip={E(cat, 'generation.temperature')} v={cfg.generation.temperature} min={0} max={2} step={0.05} on={v => set('generation.temperature', v)} />
    <Slider label="Top-p" tip={E(cat, 'generation.top_p')} v={cfg.generation.top_p} min={0.05} max={1} step={0.05} on={v => set('generation.top_p', v)} />
    <Slider label="Sampling top-k" tip={E(cat, 'generation.top_k')} v={cfg.generation.top_k} min={1} max={50} step={1} on={v => set('generation.top_k', v)} />
    <Slider label="Abstain threshold" tip={E(cat, 'generation.abstain_threshold')} v={cfg.generation.abstain_threshold} min={0} max={1} step={0.05} on={v => set('generation.abstain_threshold', v)} />
    <Slider label="Seed" tip={E(cat, 'generation.seed')} v={cfg.generation.seed} min={0} max={20} step={1} on={v => set('generation.seed', v)} />
  </div>)
}

function ChatView(p: Props) {
  const [q, setQ] = useState('How much are yearly dues?'); const [log, setLog] = useState<{ q: string; r: ChatResp }[]>([])
  const [err, setErr] = useState(''); const [busy, setBusy] = useState(false)
  const last = log[log.length - 1]?.r
  const [hints, setHints] = useState<string[]>([]); const [pre, setPre] = useState<any>(null); const ck = JSON.stringify(p.cfg.chunker)
  // once the document is parsed and chunked, offer starter questions drawn from its chunks
  useEffect(() => { let live = true; setHints([]); setPre(null); api.chunk(p.cfg.doc_ids[0], p.cfg.loader_id, p.cfg.chunker).then((r: any) => { if (live) setPre(r) }).catch(() => {}); api.suggest(p.cfg.doc_ids[0], p.cfg.loader_id, p.cfg.chunker).then((r: any) => { if (live) setHints(r.hints) }).catch(() => {}); return () => { live = false } }, [p.cfg.doc_ids[0], p.cfg.loader_id, ck])
  const ask = async () => { if (busy) return; setBusy(true); setErr(''); try { const r = await api.chat(q, p.cfg); setLog([...log, { q, r }]) } catch (e: any) { setErr(e.message) } setBusy(false) }
  return (<div className="cols">
    <div className="sticky"><Controls {...p} /></div>
    <div>
      <div className="card"><h3>Chat over your document</h3>
        <div className="chat">{log.map((m, i) => <div key={i}><div className="msg u">{m.q}</div><div className="msg a">{m.r.answer}
          <div style={{ marginTop: 6 }}><span className={'badge ' + (m.r.abstained ? 'warn' : 'good')}>{m.r.abstained ? 'abstained' : 'answered'}</span> <span className="badge">{m.r.timings_ms.total} ms</span> <span className="badge">{m.r.n_chunks} chunks</span> <span className="badge">cfg {m.r.config_hash}</span> <span className="badge">{m.r.llm_backend}</span> <span className="badge">emb {(m.r as any).embedding ?? "lsa"}</span></div></div></div>)}
          {!log.length && <div className="empty"><span className="big">🦉</span><b>Ask your document anything</b><div>Then change one control and ask again to see how the evidence and answer change.</div>
          <div className="suggest">{hints.length ? hints.map(x => <button key={x} onClick={() => setQ(x.replace(/\s+\(not in the document.*$/, ''))}>{x}</button>) : <span className="muted">Chunking the document to suggest questions…</span>}</div></div>}</div>
        <div className="row"><input value={q} onChange={e => setQ(e.target.value)} onKeyDown={e => e.key === 'Enter' && ask()} /><button className="btn primary" disabled={busy} onClick={ask}>{busy ? <span className="spin" /> : 'Ask ➤'}</button></div>
        <Err e={err} />
        {last?.hints.map((h, i) => <div className="hint" key={i}>💡 {h}</div>)}{last?.notes.map((h, i) => <div className="hint" key={'n' + i}>ℹ {h}</div>)}
        {last?.expanded_queries && <div className="hint">Expanded queries: {last.expanded_queries.map((x, i) => <div key={i}>• {x}</div>)}</div>}
      </div>
      {last && <div className="card"><h3>Sampling trace — temperature / top-k / top-p on candidate sentences</h3>
        <div className="tip" style={{ marginBottom: 8 }}>{last.sampling_trace.note}</div>
        <TokenProbs trace={last.sampling_trace} />
        {last.sampling_trace.candidates.slice(0, 8).map((c, i) => <div key={i} style={{ marginBottom: 6 }}>
          <div className="brow"><span>{(c.prob * 100).toFixed(1)}%</span><Bar value={c.prob} hatched={!c.in_top_p} dim={!c.in_top_k} color={c.chosen ? 'var(--ok)' : 'var(--accent)'} /></div>
          <div style={{ fontSize: 12 }}>{c.chosen ? '✅ ' : c.allowed ? '' : '🚫 '}{c.sentence.slice(0, 120)} <i className="badge">logit {c.logit.toFixed(2)}</i></div></div>)}
        <div className="badge">grey = cut by top-k · hatched = cut by top-p · green = chosen</div></div>}
    </div>
    <div><div className="card"><h3>Retrieved chunks {last && <span className="badge">{last.retrieved.length}</span>}</h3>
      {last && <MatchLegend terms={last.query_terms} missing={last.unmatched_terms} />}
      {last?.retrieved.map(r => <div className="chunk" key={r.chunk_id}>
        <div className="meta"><b>#{r.rank} {r.section ?? (r.page ? `page ${r.page}` : '')}</b><span>score {r.score.toFixed(3)}</span></div>
        {Object.entries(r.scores).map(([k, v]) => <div className="brow" key={k}><span>{k}</span><Bar value={Math.abs(v)} max={Math.max(...Object.values(r.scores).map(Math.abs)) || 1} /> <em>{v.toFixed(3)}</em></div>)}
        <div style={{ marginTop: 4 }}><Marked segs={r.segments} text={r.text} /></div>{r.parent_text && <details><summary>parent context</summary>{r.parent_text}</details>}</div>)}
      {!last && <div className="hint">Retrieved chunks and per-method score breakdowns appear here.</div>}</div>
      <div className="card"><h3>Document chunks before ingest {pre && <span className="badge">{pre.stats.count} chunks</span>}</h3>
        <div className="tip">What the index will contain for the current document, loader and chunker (strategy {p.cfg.chunker.strategy}, size {p.cfg.chunker.size}, overlap {p.cfg.chunker.overlap}). Change a control on the left and this list refreshes.</div>
        {!pre && <div className="hint">Chunking…</div>}
        {pre && <details open><summary>{pre.stats.count} chunks · mean {pre.stats.mean_len} chars · {pre.stats.pct_not_ending_sentence}% don’t end at a sentence — show / hide</summary>
          <div className="scroll" style={{ maxHeight: 420 }}>{pre.chunks.map((c: any, i: number) => <div key={i} className="chunk" style={{ background: i % 2 ? 'var(--bg)' : 'transparent' }}><div className="meta"><span>#{i + 1} {c.section ?? (c.page ? `page ${c.page}` : '')}</span><span>{c.text.length} chars</span></div>{c.text}</div>)}</div></details>}
      </div></div>
  </div>)
}

function ParserInspector({ cfg, cat, docs }: Props) {
  const [docId, setDocId] = useState(cfg.doc_ids[0]); const fmt = docs.find(d => d.doc_id === docId)?.format
  const loaders = cat.formats.find(f => f.format === fmt)?.loaders ?? []
  const [sel, setSel] = useState<string[]>([]); const [res, setRes] = useState<any>(null); const [chunks, setChunks] = useState<Record<string, any>>({}); const [err, setErr] = useState('')
  useEffect(() => { setSel(loaders.slice(0, 3).map(l => l.id)); setRes(null); setChunks({}) }, [docId, fmt])
  const [busy, setBusy] = useState(false); const reqId = useRef(0)
  const run = async () => {
    if (!docId || !sel.length) return
    const my = ++reqId.current; setErr(''); setBusy(true)
    try {
      const r = await api.parse(docId, sel); const c: any = {}
      for (const l of sel) c[l] = await api.chunk(docId, l, cfg.chunker)
      if (my === reqId.current) { setRes(r); setChunks(c) }   // ignore stale responses
    } catch (e: any) { if (my === reqId.current) setErr(e.message) } finally { if (my === reqId.current) setBusy(false) }
  }
  // re-parse and re-chunk automatically whenever the document, loader selection or chunker settings change
  const chunkerKey = JSON.stringify(cfg.chunker)
  useEffect(() => { const t = setTimeout(run, 250); return () => clearTimeout(t) }, [docId, sel.join(','), chunkerKey])
  return (<div>
    <div className="card"><h3>Parser inspector — same content, different loaders</h3>
      <div className="row"><Select label="Document" v={docId} opts={docs.map(d => ({ value: d.doc_id, label: `${d.filename} (${d.format})` }))} on={setDocId} />
        <Field label="Loaders to compare (ctrl/cmd-click)"><select multiple size={Math.min(loaders.length, 5)} value={sel} onChange={e => setSel([...e.target.selectedOptions].map(o => o.value))}>{loaders.map(l => <option key={l.id} value={l.id}>{l.label}</option>)}</select></Field>
        <button className="btn primary" onClick={run} disabled={busy}>{busy ? 'Working…' : 'Parse & chunk'}</button></div><Err e={err} />
      <div className="tip">Chunking uses the sizes from the Chatbot tab (strategy {cfg.chunker.strategy}, size {cfg.chunker.size}, overlap {cfg.chunker.overlap}). Alternating shading shows chunk boundaries. Results refresh automatically when you change the document, loaders or chunker settings.</div></div>
    {res && <><div className="grid g2">{res.results.map((r: any) => <div className="card" key={r.loader_id}>
      <h3>{r.loader_id} <span className="badge">{r.n_chars} chars</span> <span className="badge">{r.documents.length} docs</span> <span className="badge">{r.elapsed_ms} ms</span></h3>
      {r.warnings.map((w: string) => <Err key={w} e={w} />)}
      <div className="tip">{loaders.find(l => l.id === r.loader_id)?.description}</div>
      <h4>Sections detected: {r.sections_detected.length ? r.sections_detected.join(' · ') : <i>none (no structure)</i>}</h4>
      <h4>Extracted text</h4><pre className="txt">{r.text.slice(0, 1800)}</pre>
      {chunks[r.loader_id] && <><h4>Chunks: {chunks[r.loader_id].stats.count} · mean {chunks[r.loader_id].stats.mean_len} chars · {chunks[r.loader_id].stats.pct_not_ending_sentence}% don’t end at a sentence</h4>
        <div className="scroll" style={{ maxHeight: 240 }}>{chunks[r.loader_id].chunks.map((c: any, i: number) => <div key={i} className="chunk" style={{ background: i % 2 ? 'var(--bg)' : 'transparent' }}><div className="meta"><span>#{i + 1} {c.section ?? ''}</span><span>{c.text.length} chars</span></div>{c.text}</div>)}</div></>}
    </div>)}</div>
      <div className="card"><h3>Pairwise similarity (normalised words)</h3><table><thead><tr><th>A</th><th>B</th><th>Jaccard</th><th>len ratio</th><th>only in A</th><th>only in B</th></tr></thead><tbody>
        {res.pairwise.map((p: any, i: number) => <tr key={i}><td>{p.a}</td><td>{p.b}</td><td>{p.word_jaccard}</td><td>{p.len_ratio}</td><td>{p.only_in_a.join(' ')}</td><td>{p.only_in_b.join(' ')}</td></tr>)}</tbody></table></div></>}
  </div>)
}

function Compare({ cfg, cat }: Props) {
  const PRESETS: Record<string, { path: string; values: any[] }> = {
    'Retrieval method': { path: 'retrieval.method', values: ['bm25', 'dense', 'hybrid_rrf', 'multi_query', 'rerank'] },
    'Chunk size': { path: 'chunker.size', values: [100, 200, 400, 800, 1600] },
    'Chunk overlap': { path: 'chunker.overlap', values: [0, 40, 100, 200] },
    'Temperature': { path: 'generation.temperature', values: [0, 0.5, 1, 1.5, 2] },
    'Top-p (T=1)': { path: 'generation.top_p', values: [0.2, 0.5, 0.9, 1] },
    'Top-k chunks': { path: 'retrieval.k', values: [1, 2, 4, 8] },
    'Loader': { path: 'loader_id', values: (cat.formats.find(f => f.format === 'pdf')?.loaders ?? []).map(l => l.id) },
  }
  const [q, setQ] = useState('What is the membership fee?'); const [key, setKey] = useState('Retrieval method'); const [runs, setRuns] = useState<any[]>([]); const [ran, setRan] = useState<{ key: string; path: string; values: any[] } | null>(null); const [err, setErr] = useState('')
  const go = async () => { setErr(''); try { let base = cfg; if (key === 'Top-p (T=1)') base = pathSet(cfg, 'generation.temperature', 1); if (key === 'Loader') base = { ...cfg, doc_ids: ['sample_pdf'] }; const rr = (await api.compare(q, base, PRESETS[key].path, PRESETS[key].values)).runs; setRan({ key, path: PRESETS[key].path, values: PRESETS[key].values }); setRuns(rr) } catch (e: any) { setErr(e.message) } }
  const influence = (i: number, resp: any): string => {
    const path = ran?.path ?? PRESETS[key].path, val = (ran?.values ?? PRESETS[key].values)[i], vals: [string, string][] = (cat.explanations[path]?.values ?? [])
    const row = vals.find(([k]) => rowMatches(k, val)); const parts: string[] = []
    if (row) parts.push(`${row[0]}: ${row[1]}`)
    let prev: any = null; for (let j = i - 1; j >= 0; j--) if (runs[j] && !runs[j].response.error) { prev = runs[j].response; break }
    if (prev && !prev.error) {
      const ids = (x: any) => x.retrieved.map((c: any) => c.chunk_id)
      if (prev.n_chunks !== resp.n_chunks) parts.push(`Chunk count went ${prev.n_chunks} → ${resp.n_chunks}, so the index is ${resp.n_chunks > prev.n_chunks ? 'finer-grained' : 'coarser'}.`)
      if (ids(prev)[0] !== ids(resp)[0]) parts.push('The top-ranked chunk changed versus the previous column.'); else parts.push('The top-ranked chunk is the same as the previous column.')
      if (prev.answer !== resp.answer) parts.push(prev.abstained !== resp.abstained ? `The answer flipped from ${prev.abstained ? 'abstaining' : 'answering'} to ${resp.abstained ? 'abstaining' : 'answering'}.` : 'The answer text changed.'); else parts.push('The answer is identical to the previous column.')
    } else if (!prev && i === 0) parts.push('This is the first value, used as the reference for the columns that follow.')
    if (resp.unmatched_terms?.length) parts.push(`Question words with no match in any retrieved chunk: ${resp.unmatched_terms.join(', ')}.`)
    return parts.join(' ')
  }
  return (<div><div className="card"><h3>Compare — one question, one parameter varied</h3>
    <div className="row"><input value={q} onChange={e => setQ(e.target.value)} /><select value={key} onChange={e => setKey(e.target.value)}>{Object.keys(PRESETS).map(k => <option key={k}>{k}</option>)}</select><button className="btn primary" onClick={go}>Run</button></div><Err e={err} />
    <div className="tip">All other settings come from the Chatbot tab’s controls. Values: {PRESETS[key].values.join(', ')}</div></div>
    <div className="grid g2">{runs.map((r, i) => <div className="card" key={i}><h3>{r.label}</h3>
      {r.response.error ? <Err e={r.response.error} /> : <><div className={'msg a'}>{r.response.answer}</div>
        <span className="badge">{r.response.abstained ? 'abstained' : 'answered'}</span> <span className="badge">{r.response.timings_ms.total} ms</span> <span className="badge">{r.response.n_chunks} chunks</span>
        <div className="redexp"><b>How {ran?.path} = {String(ran?.values[i])} affects this result.</b> {influence(i, r.response)}</div>
        <TokenProbs trace={r.response.sampling_trace} />
        <MatchLegend terms={r.response.query_terms} missing={r.response.unmatched_terms} />
        {r.response.retrieved.map((c: any) => <div className="chunk" key={c.chunk_id}><div className="meta"><b>#{c.rank} {c.section ?? ''}</b><span>{c.score.toFixed(3)}</span></div><Marked segs={c.segments} text={c.text} max={220} /></div>)}</>}</div>)}</div></div>)
}

export default function Chat() {
  const [view, setView] = useState<'chat' | 'parse' | 'compare'>('chat')
  const [models, setModels] = useState<Models | null>(null); const [cat, setCat] = useState<Catalog | null>(null); const [docs, setDocs] = useState<Doc[]>([]); const [cfg, setCfg] = useState<RagConfig | null>(null); const [err, setErr] = useState('')
  const reloadDocs = () => api.documents().then(setDocs)
  const reloadModels = () => api.models().then(setModels).catch(() => {})
  useEffect(() => { api.catalog().then((c: Catalog) => { setCat(c); setCfg(c.defaults) }).catch(e => setErr(e.message)); reloadDocs(); reloadModels(); window.addEventListener('keys-changed', reloadModels); return () => window.removeEventListener('keys-changed', reloadModels) }, [])
  const p = useMemo(() => cat && cfg ? { cfg, setCfg, cat, docs, reloadDocs, models, reloadModels } : null, [cat, cfg, docs, models])
  if (err) return <Err e={'Backend not reachable: ' + err} />
  if (!p) return <div>Loading…</div>
  return (<div><div className="sub">{(['chat', 'parse', 'compare'] as const).map(v => <button key={v} className={view === v ? 'on' : ''} onClick={() => setView(v)}>{{ chat: 'Chatbot', parse: 'Parser inspector', compare: 'Compare runs' }[v]}</button>)}</div>
    {view === 'chat' && <ChatView {...p} />}{view === 'parse' && <ParserInspector {...p} />}{view === 'compare' && <Compare {...p} />}</div>)
}
