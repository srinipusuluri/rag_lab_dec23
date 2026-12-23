import { useEffect, useRef, useState } from 'react'
import mermaid from 'mermaid'
import { api } from '../api'
import { Err, JsonTree, Select, Slider } from '../components'

function Graph({ active }: { active: string[] }) {
  const ref = useRef<HTMLDivElement>(null); const [m, setM] = useState('')
  useEffect(() => { api.memGraph().then(g => setM(g.mermaid)) }, [])
  useEffect(() => {
    if (!m || !ref.current) return
    mermaid.initialize({ startOnLoad: false, theme: 'neutral' })
    let src = m
    const names = active.map(a => a === 'retrieve' || a === 'generate' ? 'retrieve_generate' : a)
    if (names.length) src += '\n' + [...new Set(names)].map(n => `style ${n} fill:#3b6df0,color:#fff,stroke:#1a3fa0`).join('\n')
    mermaid.render('g' + Math.random().toString(36).slice(2), src).then(r => { if (ref.current) ref.current.innerHTML = r.svg }).catch(e => { if (ref.current) ref.current.textContent = String(e) })
  }, [m, active.join(',')])
  return <div className="mermaid" ref={ref}>loading graph…</div>
}

export default function Memory() {
  const [info, setInfo] = useState<any>(null); const [mt, setMt] = useState('entity'); const [wk, setWk] = useState(1)
  const [thread, setThread] = useState('thread-A'); const [user, setUser] = useState('user-1'); const [msg, setMsg] = useState('What sub-teams are there?')
  const [log, setLog] = useState<any[]>([]); const [last, setLast] = useState<any>(null); const [hist, setHist] = useState<any[]>([]); const [state, setState] = useState<any>(null)
  const [err, setErr] = useState(''); const [demo, setDemo] = useState<Record<string, any>>({}); const [busy, setBusy] = useState(false); const [cfg, setCfg] = useState<any>(null)
  useEffect(() => { api.memTypes().then(setInfo); api.catalog().then(c => setCfg({ ...c.defaults, generation: { ...c.defaults.generation, max_sentences: 3 } })) }, [])
  const refresh = async (t = thread) => { setHist(await api.memHistory(t)); setState(await api.memState(t)) }
  const send = async (text = msg) => {
    setErr('')
    try { const r = await api.memChat({ thread_id: thread, user_id: user, message: text, memory_type: mt, window_k: wk, rag_config: cfg }); setLast(r); setLog(l => [...l, { u: text, r, thread, mt }]); await refresh() } catch (e: any) { setErr(e.message) }
  }
  const runDemos = async () => {
    setBusy(true); setErr('')
    try { const out: any = {}; for (const id of Object.keys(info.scripts)) out[id] = await api.memDemo({ script_id: id, memory_types: info.types, rag_config: cfg }); setDemo(out) } catch (e: any) { setErr(e.message) }
    setBusy(false)
  }
  if (!info || !cfg) return <div>Loading…</div>
  const mv = last?.memory_view
  return (<div>
    <div className="card"><h3>How memory works in LangChain / LangGraph</h3>
      <p style={{ margin: 0 }}><b>Short-term memory</b> = the graph <i>state</i> saved by a <b>checkpointer</b> and keyed by <code>thread_id</code> (each turn is a checkpoint you can inspect or time-travel to). <b>Long-term memory</b> = a <b>Store</b> keyed by a namespace (here per <code>user_id</code>) that persists <i>across threads</i>. Each turn runs <code>load_memory → rewrite_query → retrieve+generate → update_memory</code>; the memory type decides what the rewriter is allowed to see, which determines whether follow-ups like “the second one” resolve.</p></div>
    <div className="cols" style={{ gridTemplateColumns: '300px 1fr 380px' }}>
      <div><div className="card"><h3>Memory controls</h3>
        <Select label="Memory type" v={mt} opts={info.types} on={setMt} /><div className="tip">{info.explanations[mt]}</div>
        <Slider label="Window k (turns)" v={wk} min={1} max={6} step={1} on={setWk} />
        <div className="field"><label>thread_id (short-term)</label><input value={thread} onChange={e => setThread(e.target.value)} /></div>
        <div className="field"><label>user_id (long-term namespace)</label><input value={user} onChange={e => setUser(e.target.value)} /></div>
        <button className="btn" onClick={async () => { await api.memReset(thread); setLog(l => l.filter(x => x.thread !== thread)); setLast(null); refresh() }}>Reset this thread</button>
        <h4>Try these</h4>{Object.entries<any>(info.scripts).map(([k, s]) => <div key={k} className="badge" style={{ display: 'block', margin: '3px 0', cursor: 'pointer' }} onClick={() => setMsg(s.turns[0])}>{s.label}: “{s.turns.join('” → “')}”</div>)}
      </div></div>
      <div><div className="card"><h3>Conversation (thread: {thread})</h3>
        <div className="chat">{log.filter(l => l.thread === thread).map((l, i) => <div key={i}><div className="msg u">{l.u}</div>
          <div className="msg a">{l.r.answer}<div style={{ marginTop: 4 }}><span className="badge">{l.mt}</span> <span className="badge">rewritten: “{l.r.rewritten_query}”</span> <span className="badge">{l.r.rewrite_note}</span></div></div></div>)}</div>
        <div className="row"><input value={msg} onChange={e => setMsg(e.target.value)} onKeyDown={e => e.key === 'Enter' && send()} /><button className="btn primary" onClick={() => send()}>Send</button></div><Err e={err} /></div>
        <div className="card"><h3>LangGraph — nodes highlight for the last turn</h3><Graph active={last?.node_trace?.map((n: any) => n.node) ?? []} />
          {last?.node_trace?.map((n: any, i: number) => <div key={i}><span className="node on">{n.node}</span> <span className="badge">{n.ms} ms</span> {n.out}</div>)}</div>
        <div className="card"><h3>Demo matrix — every script × every memory type</h3>
          <div style={{ margin: '6px 0' }}><button className="btn primary" disabled={busy} onClick={runDemos}>{busy ? 'Running…' : 'Run all demos (window k=1)'}</button></div>
          {Object.keys(demo).length > 0 && <table><thead><tr><th>Script</th>{info.types.map((t: string) => <th key={t}>{t}</th>)}</tr></thead><tbody>
            {Object.entries<any>(demo).map(([id, d]) => <tr key={id}><td title={d.script.turns.join(' → ')}>{d.script.label}</td>{d.by_type.map((x: any) => <td key={x.memory_type} className={x.correct ? 'ok' : 'bad'} title={x.turns[x.turns.length - 1].rewritten_query}>{x.correct ? '✔' : '✘'}</td>)}</tr>)}
            <tr><td>state tokens (last script)</td>{Object.values<any>(demo).pop().by_type.map((x: any) => <td key={x.memory_type}>{x.state_tokens}</td>)}</tr></tbody></table>}
          <div className="tip"><b>Illustration, not an accuracy measurement</b>: the rewriter is deterministic and regex-based, and the answer text comes from an extractive generator. ✔ = the follow-up was resolved (hover a cell to see the rewritten query). Window k=1 forgets long-range references; summary is lossy; only semantic/combo cross threads.</div></div></div>
      <div><div className="card"><h3>Memory view ({mt})</h3>{mv ? <><div className="badge">state tokens: {mv.state_tokens}</div><h4>What the rewriter sees</h4><JsonTree data={mv.view} /><h4>Long-term store ({user})</h4><JsonTree data={mv.long_term} /><h4>Entities</h4><JsonTree data={mv.entities} /></> : <div className="hint">Send a message.</div>}</div>
        <div className="card"><h3>Checkpoint history (time travel)</h3><div className="scroll" style={{ maxHeight: 200 }}><table><thead><tr><th>step</th><th>next</th><th>question</th></tr></thead><tbody>{hist.map(h => <tr key={h.checkpoint_id}><td>{h.step}</td><td>{h.next.join(',') || 'END'}</td><td>{h.values.question}</td></tr>)}</tbody></table></div>
          <h4>Current thread state</h4><JsonTree data={state} /></div></div>
    </div></div>)
}
