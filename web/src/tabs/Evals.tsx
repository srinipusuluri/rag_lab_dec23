import { useEffect, useState } from 'react'
import { Bar as RBar, BarChart, CartesianGrid, ErrorBar, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api'
import { Err, KeyBox } from '../components'
import type { Models } from '../types'

const METRICS = ['hit@1', 'hit@3', 'mrr', 'ndcg@3', 'recall@3', 'ctx_precision@3', 'f1', 'em', 'contains', 'faithfulness', 'answer_relevance', 'answer_words', 'abstain_acc', 'false_refusal']
const heat = (v: number) => `hsl(${Math.round(v * 120)},70%,${70 - 15 * v}%)`
const f = (r: any, m: string) => r[m] == null ? '–' : `${(+r[m]).toFixed(2)} [${(+r[m + '_lo']).toFixed(2)}, ${(+r[m + '_hi']).toFixed(2)}]`

function Results({ id }: { id: string }) {
  const [res, setRes] = useState<any>(null); const [m, setM] = useState('contains'); const [sort, setSort] = useState('contains'); const [err, setErr] = useState('')
  useEffect(() => { setRes(null); api.runResults(id).then(setRes).catch(e => setErr(e.message)) }, [id])
  if (err) return <Err e={err} />; if (!res) return <div>Loading results…</div>
  const S: any[] = [...res.summary].sort((a, b) => (b[sort] ?? 0) - (a[sort] ?? 0))
  const chart = S.slice(0, 20).map(r => ({ name: r.label, v: r[m], e: [r[m] - r[m + '_lo'], r[m + '_hi'] - r[m]] }))
  const man = res.manifest
  return (<div>
    <div className="stat"><div><b>{man.configs.length}</b><span>configurations</span></div><div><b>{man.n_items}</b><span>questions</span></div><div><b>{man.seeds.length}</b><span>seeds</span></div><div><b>{Math.max(...S.map(r => r.contains ?? 0)).toFixed(2)}</b><span>best contains</span></div><div><b>{man.elapsed_s}s</b><span>runtime</span></div></div>
    <div className="card"><h3>Run {id}</h3><span className="badge">{man.n_items} questions</span> <span className="badge">{man.configs.length} configs</span> <span className="badge">seeds {man.seeds.join(',')}</span> <span className="badge">gold {man.gold_set ?? 'v1'} sha {man.gold_sha256.slice(0, 10)}</span> <span className="badge">{man.elapsed_s}s</span> <span className="badge">LLM: {(man.llm_backends ?? []).join(', ') || 'mock'}</span>
      {' '}<a href={`/api/evals/runs/${id}/export?fmt=zip`}>zip</a> · <a href={`/api/evals/runs/${id}/export?fmt=csv`}>csv</a> · <a href={`/api/evals/runs/${id}/export?fmt=latex`}>latex</a> · <a href={`/api/evals/runs/${id}/export?fmt=json`}>manifest</a></div>
    <div className="card"><h3>Metric chart (mean, 95% bootstrap CI over questions)</h3>
      <select value={m} onChange={e => setM(e.target.value)}>{METRICS.map(x => <option key={x}>{x}</option>)}</select>
      <div style={{ height: 320 }}><ResponsiveContainer><BarChart data={chart} margin={{ bottom: 70 }}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="name" angle={-40} textAnchor="end" interval={0} tick={{ fontSize: 10 }} /><YAxis domain={[0, 'auto']} /><Tooltip /><Legend verticalAlign="top" /><RBar dataKey="v" name={m} fill="#3b6df0"><ErrorBar dataKey="e" width={3} /></RBar></BarChart></ResponsiveContainer></div></div>
    <div className="card"><h3>Leaderboard <small>(click a header to sort)</small></h3><div className="scroll"><table><thead><tr><th>config</th>{['hit@3', 'mrr', 'f1', 'contains', 'abstain_acc', 'false_refusal'].map(x => <th key={x} style={{ cursor: 'pointer' }} onClick={() => setSort(x)}>{x}{sort === x ? ' ▼' : ''}</th>)}</tr></thead><tbody>
      {S.map(r => <tr key={r.label}><td>{r.label}</td>{['hit@3', 'mrr', 'f1', 'contains', 'abstain_acc', 'false_refusal'].map(x => <td key={x} className="cell" style={{ background: x === 'false_refusal' ? undefined : heat(r[x] ?? 0), textAlign: 'left', fontWeight: 400, fontSize: 11 }}>{f(r, x)}</td>)}</tr>)}</tbody></table></div></div>
    {res.significance.length > 0 && <div className="card"><h3>Paired significance vs the declared baseline “{res.significance[0].b}” (Holm-adjusted per metric)</h3><div className="scroll"><table><thead><tr><th>config</th><th>metric</th><th>Δ [95% CI]</th><th>p</th><th>p (Holm)</th><th>test</th></tr></thead><tbody>
      {res.significance.map((s: any, i: number) => <tr key={i}><td>{s.a}</td><td>{s.metric}</td><td>{s.delta.toFixed(3)} [{s.ci_lo.toFixed(3)}, {s.ci_hi.toFixed(3)}]</td><td>{s.p.toFixed(3)}</td><td className={s.p_holm < 0.05 ? 'ok' : ''}>{s.p_holm.toFixed(3)}{s.p_holm < 0.05 ? ' ✱' : ''}</td><td>{s.test}</td></tr>)}</tbody></table></div></div>}
    <div className="card"><h3>By question type (mean pooled score: contains for answerable, abstained for unanswerable)</h3><div className="scroll"><table><thead><tr><th>config</th>{[...new Set<string>(res.per_question.map((x: any) => x.qtype))].map(t => <th key={t}>{t}</th>)}</tr></thead><tbody>
      {[...new Set<string>(res.per_question.map((x: any) => x.label))].map(l => <tr key={l}><td>{l}</td>{[...new Set<string>(res.per_question.map((x: any) => x.qtype))].map(t => { const xs = res.per_question.filter((x: any) => x.label === l && x.qtype === t); const v = xs.reduce((a: number, b: any) => a + (b.correct ?? 0), 0) / (xs.length || 1); return <td key={t} className="cell" style={{ background: heat(v) }}>{v.toFixed(2)}</td> })}</tr>)}</tbody></table></div></div>
  </div>)
}


function Combos({ onStarted, busy }: { onStarted: (id: string) => void; busy: boolean }) {
  const [models, setModels] = useState<Models | null>(null); const [llms, setLlms] = useState<string[]>(['mock|']); const [embs, setEmbs] = useState<string[]>(['lsa']); const [split, setSplit] = useState('test'); const [err, setErr] = useState(''); const [method, setMethod] = useState('dense')
  const reload = () => api.models().then(setModels).catch(e => setErr(e.message))
  useEffect(() => { reload(); window.addEventListener('keys-changed', reload); return () => window.removeEventListener('keys-changed', reload) }, [])
  const tog = (list: string[], set: (x: string[]) => void, id: string) => set(list.includes(id) ? list.filter(x => x !== id) : [...list, id])
  const n = llms.length * embs.length
  const go = async () => {
    setErr('')
    try {
      const cat = await api.catalog(); const base = structuredClone(cat.defaults)
      Object.assign(base, { loader_id: 'pdf_pdfplumber_font' }); Object.assign(base.chunker, { size: 300, overlap: 40 }); Object.assign(base.retrieval, { method, k: 3 }); Object.assign(base.generation, { temperature: 0, abstain_threshold: 0 })
      const r = await api.runEval({ base, grid: { llm: llms, 'retrieval.embedding': embs }, split, seeds: [0], max_configs: 100 }); onStarted(r.run_id)
    } catch (e: any) { setErr(e.message) }
  }
  if (!models) return <div className="card"><h3>Model combinations</h3>{err ? <Err e={err} /> : 'Loading models…'}</div>
  return (<div className="card"><h3>Model combinations — pick LLMs × embedding models</h3>
    <div className="tip" style={{ marginBottom: 10 }}>Runs every selected LLM with every selected embedding model on the gold set (temperature 0, abstention off, retrieval method below). Local Ollama runs stay on this machine; Anthropic and Hugging Face runs send document text to the provider. Unavailable options are greyed out.</div>
    <div className="grid g2"><KeyBox provider="anthropic" models={models} onChange={reload} /><KeyBox provider="hf" models={models} onChange={reload} /></div>
    <div className="grid g2"><div><h4>LLMs</h4>{models.llms.map(o => <label key={o.id} style={{ display: 'block', opacity: o.available ? 1 : .45 }}><input type="checkbox" style={{ width: 'auto', marginRight: 8 }} disabled={!o.available} checked={llms.includes(o.id)} onChange={() => tog(llms, setLlms, o.id)} />{o.label}{o.size_gb ? ` · ${o.size_gb} GB` : ''}{!o.available && ` — ${o.reason ?? ''}`}</label>)}</div>
      <div><h4>Embedding models</h4>{models.embeddings.map(o => <label key={o.id} style={{ display: 'block', opacity: o.available ? 1 : .45 }}><input type="checkbox" style={{ width: 'auto', marginRight: 8 }} disabled={!o.available} checked={embs.includes(o.id)} onChange={() => tog(embs, setEmbs, o.id)} />{o.label}{!o.available && o.reason ? ` — ${o.reason}` : ''}</label>)}
        <h4>Split · retrieval method</h4><div className="row"><select value={split} onChange={e => setSplit(e.target.value)}><option value="test">test (24)</option><option value="dev">dev (12)</option><option value="all">all (36)</option></select>
          <select value={method} onChange={e => setMethod(e.target.value)}>{['dense', 'hybrid_rrf', 'hybrid_weighted', 'mmr', 'rerank'].map(m => <option key={m}>{m}</option>)}</select></div></div></div>
    <Err e={err} /><div style={{ marginTop: 10 }}><button className="btn primary" disabled={busy || !n} onClick={go}>Run {n} combination{n === 1 ? '' : 's'}</button> <span className="badge">LLM runs can take minutes; progress shows above</span></div></div>)
}

export default function Evals() {
  const [view, setView] = useState<'run' | 'gold'>('run'); const [exps, setExps] = useState<Record<string, any>>({}); const [runs, setRuns] = useState<any[]>([]); const [sel, setSel] = useState(''); const [prog, setProg] = useState<any>(null); const [gold, setGold] = useState<any[]>([]); const [err, setErr] = useState(''); const [ft, setFt] = useState('all'); const [gname, setGname] = useState('v1')
  const load = async () => { setExps(await api.experiments()); const r = await api.runs(); setRuns(r); if (!sel && r.length) setSel(r[0].run_id) }
  useEffect(() => { load().catch(e => setErr(e.message)); }, []); useEffect(() => { api.gold(gname).then(setGold) }, [gname])
  const poll = (run_id: string) => {
    const t = setInterval(async () => {
      let st: any
      try { st = await api.runStatus(run_id) } catch (x: any) { clearInterval(t); setProg(null); setErr(String(x.message)); return }
      setProg({ id: run_id, ...st })
      if (st.status !== 'running') { clearInterval(t); setProg(null); await load(); if (st.status === 'done') setSel(run_id); else setErr(st.error) }
    }, 1000)
  }
  const start = async (id: string) => {
    setErr('')
    try { const { run_id } = await api.runEval({ experiment_id: id }); poll(run_id) } catch (e: any) { setErr(e.message) }
  }

  return (<div><div className="sub"><button className={view === 'run' ? 'on' : ''} onClick={() => setView('run')}>Experiments & results</button><button className={view === 'gold' ? 'on' : ''} onClick={() => setView('gold')}>Gold set ({gold.length})</button></div>
    <Err e={err} />
    {view === 'gold' ? <div className="card"><h3>Gold set</h3><select value={gname} onChange={e => setGname(e.target.value)}><option value="v1">v1 — frozen primary set (36)</option><option value="sample_v2">sample_v2 — paraphrase/robustness sample (24)</option><option value="real_ai_index_v1">real_ai_index_v1 — AI Index 2026 ch.4, real report (53)</option></select> <select value={ft} onChange={e => setFt(e.target.value)}>{['all', ...new Set(gold.map(g => g.type))].map(t => <option key={t}>{t}</option>)}</select>
      <div className="scroll" style={{ maxHeight: 600 }}><table><thead><tr><th>id</th><th>split</th><th>type</th><th>question</th><th>answer</th><th>supporting span</th></tr></thead><tbody>{gold.filter(g => ft === 'all' || g.type === ft).map(g => <tr key={g.id}><td>{g.id}</td><td>{g.split}</td><td>{g.type}</td><td>{g.history.length ? <i>[{g.history[0]}] </i> : ''}{g.question}</td><td>{g.answer ?? <i>(unanswerable)</i>}</td><td>{g.supporting_spans.map((s: any) => s.text).join(' | ')}</td></tr>)}</tbody></table></div></div> :
      <><div className="card"><h3>Run an experiment (offline, deterministic)</h3><div className="grid g2">{Object.entries<any>(exps).map(([id, e]) => <div key={id} className="chunk"><b>{e.title}</b><div>{e.question}</div><div className="badge">{Object.entries(e.grid).map(([k, v]: any) => `${k.split('.').pop()}×${v.length}`).join(' · ')} · seeds {e.seeds.length}</div><div><button className="btn" disabled={!!prog} onClick={() => start(id)}>Run {id}</button></div></div>)}</div>
        <Combos busy={!!prog} onStarted={poll} />
        {prog && <div className="hint">Running {prog.id}: {prog.done}/{prog.total} (eta {prog.eta_s}s)</div>}</div>
        <div className="card"><div className="row" style={{ alignItems: 'center' }}><b style={{ flex: 0, whiteSpace: 'nowrap' }}>Past runs</b><select value={sel} onChange={e => setSel(e.target.value)}>{runs.map(r => <option key={r.run_id}>{r.run_id}</option>)}</select></div></div>
        {sel && <Results id={sel} />}</>}
  </div>)
}
