import { useState, type ReactNode } from 'react'
import { api } from './api'
import type { Explain } from './types'
/** does a value-table row (e.g. "200–400", "0.1–0.3", "1000+", "bm25") describe the current setting? */
export function rowMatches(key: string, cur?: string | number): boolean {
  if (cur === undefined) return false
  const c = String(cur).toLowerCase(), k = key.toLowerCase()
  const n = Number(cur)
  if (!Number.isNaN(n) && c !== '') {
    const range = k.match(/^(-?[\d.]+)\s*[–-]\s*(-?[\d.]+)/); if (range) return n >= +range[1] && n <= +range[2]
    const plus = k.match(/^([\d.]+)\+/); if (plus) return n >= +plus[1]
    const ge = k.match(/^[≥>=]+\s*([\d.]+)/); if (ge) return n >= +ge[1]
    if (/^-?[\d.]+$/.test(k)) return +k === n
  }
  return k === c || k.split(/\s*[·/]\s*/).some(t => t === c) || (c.length > 3 && !/^\w+$/.test(c) && k.includes(c))
}
function Popover({ tip, current }: { tip: Explain; current?: string | number }) {
  return (<div className="pop" onClick={e => e.stopPropagation()}>
    <b>{tip.title}</b><div>{tip.what}</div>
    {tip.raise_ !== '—' && <div className="two"><div><span className="up">▲ Raise</span>{tip.raise_}</div><div><span className="dn">▼ Lower</span>{tip.lower_}</div></div>}
    {tip.tradeoff && <div><b>Trade-off.</b> {tip.tradeoff}</div>}
    {tip.typical && <div><i>Typical: {tip.typical}</i></div>}
    {tip.values && tip.values.length > 0 && <><h5>What each value means</h5><table><tbody>
      {tip.values.map(([k, m]) => <tr key={k} className={rowMatches(k, current) ? 'cur' : ''}><td>{k}</td><td>{m}</td></tr>)}</tbody></table></>}
    {current !== undefined && <div className="curnote">Current setting: <b>{String(current)}</b></div>}
  </div>)
}
export function Field({ label, tip, current, children }: { label: string; tip?: Explain; current?: string | number; children: ReactNode }) {
  const [hover, setHover] = useState(false); const [pin, setPin] = useState(false)
  return (<div className="field" onMouseLeave={() => setHover(false)}><label>{label}{tip && <button className={'info' + (pin ? ' on' : '')} onMouseEnter={() => setHover(true)} onFocus={() => setHover(true)} onBlur={() => setHover(false)} onClick={() => setPin(!pin)} aria-label={`Explain ${tip.title}`}>ⓘ</button>}</label>{children}
    {tip && (hover || pin) && <Popover tip={tip} current={current} />}</div>)
}
export function Slider({ label, tip, v, min, max, step, on }: { label: string; tip?: Explain; v: number; min: number; max: number; step: number; on: (n: number) => void }) {
  return <Field label={`${label}: ${v}`} tip={tip} current={v}><input type="range" min={min} max={max} step={step} value={v} onChange={e => on(Number(e.target.value))} /></Field>
}
export function Select({ label, tip, v, opts, on, current }: { label: string; tip?: Explain; v: string; opts: { value: string; label?: string }[] | string[]; on: (s: string) => void; current?: string }) {
  return <Field label={label} tip={tip} current={current ?? v}><select value={v} onChange={e => on(e.target.value)}>{(opts as any[]).map(o => typeof o === 'string' ? <option key={o}>{o}</option> : <option key={o.value} value={o.value}>{o.label ?? o.value}</option>)}</select></Field>
}
export function Bar({ value, max = 1, color = 'var(--accent)', hatched = false, dim = false }: { value: number; max?: number; color?: string; hatched?: boolean; dim?: boolean }) {
  return <div className="bar"><div style={{ width: `${Math.max(0, Math.min(1, value / (max || 1))) * 100}%`, background: dim ? '#bbb' : color, backgroundImage: hatched ? 'repeating-linear-gradient(45deg,#fff3 0 4px,transparent 4px 8px)' : undefined }} /></div>
}
export const Err = ({ e }: { e: string }) => e ? <div className="err">⚠ {e}</div> : null
export function pathSet<T>(o: T, path: string, v: any): T {
  const c: any = structuredClone(o); const ks = path.split('.'); let cur = c
  ks.slice(0, -1).forEach(k => cur = cur[k]); cur[ks[ks.length - 1]] = v; return c
}
export function JsonTree({ data }: { data: any }) { return <pre className="json">{JSON.stringify(data, null, 2)}</pre> }

const KEY_INFO: Record<string, { name: string; hint: string; link: string }> = {
  anthropic: { name: 'Anthropic API key', hint: 'sk-ant-…', link: 'console.anthropic.com' },
  hf: { name: 'Hugging Face token', hint: 'hf_…', link: 'huggingface.co/settings/tokens' },
}
/** Asks for a provider key. The key goes to the local backend, is kept in its memory only (not on disk, not shown again). */
export function KeyBox({ provider, models, onChange }: { provider: 'anthropic' | 'hf'; models: { anthropic_available: boolean; hf_available: boolean; key_source?: Record<string, string | null> } | null; onChange: () => void }) {
  const [val, setVal] = useState(''); const [msg, setMsg] = useState(''); const [busy, setBusy] = useState(false)
  const info = KEY_INFO[provider]; const has = provider === 'anthropic' ? models?.anthropic_available : models?.hf_available; const src = models?.key_source?.[provider]
  const save = async () => { setBusy(true); setMsg(''); try { await api.setKey(provider, val); setVal(''); onChange(); window.dispatchEvent(new Event('keys-changed')) } catch (e: any) { setMsg(String(e.message).slice(0, 160)) } setBusy(false) }
  const remove = async () => { await api.clearKey(provider).catch(() => {}); onChange(); window.dispatchEvent(new Event('keys-changed')) }
  if (has) return <div className="keybox ok">🔑 {info.name} set ({src === 'env' ? 'from backend environment' : 'this session'}) {src !== 'env' && <button className="link" onClick={remove}>remove</button>}</div>
  return (<div className="keybox"><label>{info.name} <span className="muted">— required for this provider</span></label>
    <div className="keyrow"><input type="password" autoComplete="off" spellCheck={false} placeholder={info.hint} value={val} onChange={e => setVal(e.target.value)} onKeyDown={e => { if (e.key === 'Enter' && val) save() }} />
      <button disabled={!val || busy} onClick={save}>Save</button></div>
    <div className="tip">Get one at {info.link}. Sent only to your local backend and held in its memory for this session (never saved to disk or shown again). Retrieved handbook text is sent to {provider === 'hf' ? 'Hugging Face' : 'Anthropic'} when you use it.</div>
    {msg && <Err e={msg} />}</div>)
}

/** Retrieved text with the words that matched the question highlighted (yellow = question term, blue = query-expansion term). */
export function Marked({ segs, text, max }: { segs?: [string, number][]; text: string; max?: number }) {
  if (!segs) return <>{max ? text.slice(0, max) + '…' : text}</>
  let used = 0; const out: ReactNode[] = []
  for (let i = 0; i < segs.length; i++) {
    let [s, k] = segs[i]; if (max && used >= max) { out.push('…'); break }
    if (max && used + s.length > max) s = s.slice(0, max - used) + '…'
    used += s.length; out.push(k ? <mark key={i} className={k === 2 ? 'm2' : 'm1'}>{s}</mark> : <span key={i}>{s}</span>)
  }
  return <>{out}</>
}
export const MatchLegend = ({ terms, missing }: { terms?: string[]; missing?: string[] }) => !terms?.length ? null : (
  <div className="tip" style={{ margin: '6px 0' }}>Matched words are <mark className="m1">highlighted</mark> (question terms after lowercasing + light stemming: {terms.join(', ')}){missing?.length ? <> · <b className="red">not found in any retrieved chunk: {missing.join(', ')}</b> — this is why keyword methods can miss or abstain</> : null}. Dense/embedding scores compare meaning, so a chunk can rank high without highlighted words.</div>)

const probColor = (p: number) => `hsl(${Math.round(p * 120)},70%,${88 - 18 * p}%)`
/** Per-token probability of the generated answer (real LLMs, when the provider returns logprobs). */
export function TokenProbs({ trace }: { trace: { note?: string; token_probs?: { token: string; p: number; alts: [string, number][] }[] | null; prob_summary?: { n_tokens: number; mean_p: number; min_p: number; perplexity: number } | null } }) {
  const tp = trace.token_probs
  if (!tp?.length) return trace.note && /probabilit/i.test(trace.note) ? <div className="tip">{trace.note}</div> : null
  const s = trace.prob_summary
  return (<div className="tokprobs"><div className="tip">Probability the model gave each generated token (green = confident, red = unsure). Hover a token to see the alternatives it considered.</div>
    <div>{tp.map((t, i) => <span key={i} className="tk" style={{ background: probColor(t.p) }} title={`p=${(t.p * 100).toFixed(1)}%` + (t.alts.length ? '\n' + t.alts.map(([a, p]) => `${JSON.stringify(a)} ${(p * 100).toFixed(1)}%`).join('\n') : '')}>{t.token}</span>)}</div>
    {s && <div style={{ marginTop: 4 }}><span className="badge">mean p {(s.mean_p * 100).toFixed(1)}%</span> <span className="badge">least-sure token {s.min_p < 0.001 ? s.min_p.toExponential(1) : (s.min_p * 100).toFixed(1) + '%'}</span> <span className="badge">perplexity {s.perplexity}</span></div>}</div>)
}
