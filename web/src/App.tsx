import { useEffect, useState } from 'react'
import { api } from './api'
import Chat from './tabs/Chat'
import Memory from './tabs/Memory'
import Evals from './tabs/Evals'

const TABS = ['💬  Chatbot & Hyperparameters', '🧠  Memory', '📊  Evals', '🏗  Architecture', '🧩  Code', '📦  Product', '📖  What is RAG', '📄  Whitepaper (real data)', '📄  Whitepaper (demo)'] as const
const DOCS: Record<number, { file: string; title: string }[]> = {
  3: [{ file: 'arch.html', title: 'Architecture' }], 4: [{ file: 'code.html', title: 'Code walkthrough' }], 5: [{ file: 'product.html', title: 'Product' }],
  6: [{ file: 'what-is-rag.html', title: 'What is RAG' }], 7: [{ file: 'whitepaper_real.html', title: 'Whitepaper — real report + Ollama' }], 8: [{ file: 'whitepaper.html', title: 'Whitepaper — demo handbook' }],
}
function DocFrame({ items, active }: { items: { file: string; title: string }[]; active: boolean }) {
  const [i, setI] = useState(0); const [seen, setSeen] = useState(false)
  useEffect(() => { if (active) setSeen(true) }, [active])
  return (<div hidden={!active}>
    {items.length > 1 && <div className="sub">{items.map((d, k) => <button key={d.file} className={k === i ? 'on' : ''} onClick={() => setI(k)}>{d.title}</button>)}</div>}
    <div className="card" style={{ padding: 0, overflow: 'hidden' }}>
      {seen && <iframe key={items[i].file} title={items[i].title} src={`/docs/${items[i].file}`} style={{ width: '100%', height: 'calc(100vh - 150px)', border: 0, background: '#fff' }} />}</div>
    <div className="tip" style={{ marginTop: 6 }}><a href={`/docs/${items[i].file}`} target="_blank" rel="noreferrer">Open {items[i].title} in a new tab ↗</a></div></div>)
}
export default function App() {
  const [tab, setTab] = useState(0)
  const [health, setHealth] = useState<any>(null)
  useEffect(() => { const f = () => api.health().then(setHealth).catch(() => setHealth({ status: 'backend offline' })); f(); window.addEventListener('keys-changed', f); return () => window.removeEventListener('keys-changed', f) }, [])
  return (<div className="app">
    <header><h1><span className="logo">🦉</span><span>RAG Lab<small>retrieve · augment · generate</small></span></h1>
      <nav>{TABS.map((t, i) => <button key={t} className={i === tab ? 'on' : ''} onClick={() => setTab(i)}>{t}</button>)}</nav>
      <span className={'pill' + (health?.status === 'ok' ? '' : ' off')}>{health ? `${health.status} · Ollama ${health.ollama_available ? 'up' : 'down'} · Anthropic key ${health.anthropic_available ? 'set' : '–'} · HF token ${health.hf_available ? 'set' : '–'}` : '…'}</span></header>
    <main>
      <div hidden={tab !== 0}><Chat /></div>
      <div hidden={tab !== 1}><Memory /></div>
      <div hidden={tab !== 2}><Evals /></div>
      {Object.entries(DOCS).map(([k, items]) => <DocFrame key={k} items={items} active={tab === +k} />)}
    </main></div>)
}
