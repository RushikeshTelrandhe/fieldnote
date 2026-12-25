import { useCallback, useEffect, useRef, useState } from 'react'
import { ask, getExamples, getHealth } from './api'
import { AnswerCard, Entities, EvidenceList, Lightbox, TimingBar } from './components'
import Library from './Library'
import Units from './Units'
import type { AskResponse, Example, Health } from './types'

type Mode = 'answer' | 'evidence'
type Tab = 'ask' | 'library' | 'units'
const tabFromHash = (): Tab => (['library', 'units'].includes(location.hash.slice(1)) ? (location.hash.slice(1) as Tab) : 'ask')
const HISTORY_KEY = 'fieldnote.history'

export default function App() {
  const [health, setHealth] = useState<Health | null>(null)
  const [healthErr, setHealthErr] = useState(false)
  const [examples, setExamples] = useState<Example[]>([])
  const [q, setQ] = useState('')
  const [mode, setMode] = useState<Mode>('answer')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [res, setRes] = useState<AskResponse | null>(null)
  const [zoom, setZoom] = useState<{ src: string; cap: string } | null>(null)
  const [history, setHistory] = useState<string[]>(() => JSON.parse(localStorage.getItem(HISTORY_KEY) ?? '[]'))
  const abort = useRef<AbortController | null>(null)
  const [tab, setTabState] = useState<Tab>(tabFromHash)
  const setTab = (t: Tab) => {
    setTabState(t)
    window.history.replaceState(null, '', t === 'ask' ? location.pathname + location.search : `#${t}`)
  }
  const refreshHealth = useCallback(() => getHealth().then(setHealth).catch(() => setHealthErr(true)), [])
  useEffect(() => {
    const onHash = () => setTabState(tabFromHash())
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  const run = useCallback(
    async (question: string, m: Mode = mode) => {
      const text = question.trim()
      if (!text) return
      abort.current?.abort()
      const ctl = new AbortController()
      abort.current = ctl
      setBusy(true)
      setErr(null)
      try {
        const r = await ask(text, m, ctl.signal)
        setRes(r)
        window.history.replaceState(null, '', `?q=${encodeURIComponent(text)}${m === 'evidence' ? '&mode=evidence' : ''}`)
        setHistory((h) => {
          const next = [text, ...h.filter((x) => x !== text)].slice(0, 8)
          localStorage.setItem(HISTORY_KEY, JSON.stringify(next))
          return next
        })
      } catch (e) {
        if ((e as Error).name !== 'AbortError') setErr((e as Error).message)
      } finally {
        if (abort.current === ctl) setBusy(false)
      }
    },
    [mode],
  )

  useEffect(() => {
    // ?q=...&mode=evidence makes a question shareable (send a link to the tech on the roof)
    const params = new URLSearchParams(location.search)
    const sharedQ = params.get('q')
    getHealth()
      .then((h) => {
        setHealth(h)
        const m: Mode = !h.llm_available || params.get('mode') === 'evidence' ? 'evidence' : 'answer'
        setMode(m)
        if (sharedQ) {
          setQ(sharedQ)
          run(sharedQ, m)
        }
      })
      .catch(() => setHealthErr(true))
    getExamples().then(setExamples).catch(() => {})
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const onZoom = useCallback((src: string, cap: string) => setZoom({ src, cap }), [])
  const llmOff = health ? !health.llm_available : false

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="logo" aria-hidden>◩</span>
          <div>
            <h1>Fieldnote</h1>
            <p className="tagline">Manuals, job photos and support calls, searched together</p>
          </div>
        </div>
        <StatusPill health={health} error={healthErr} />
        <nav className="tabs" aria-label="Sections">
          {(['ask', 'library', 'units'] as const).map((t) => (
            <button key={t} className={tab === t ? 'on' : ''} aria-current={tab === t ? 'page' : undefined} onClick={() => setTab(t)}>
              {t === 'ask' ? 'Ask' : t === 'library' ? 'Library' : 'Units'}
            </button>
          ))}
        </nav>
      </header>

      {tab === 'library' && <main><Library onChanged={refreshHealth} /></main>}
      {tab === 'units' && <main><Units onChanged={refreshHealth} /></main>}
      <main hidden={tab !== 'ask'}>
        <form
          className="ask card"
          onSubmit={(e) => {
            e.preventDefault()
            run(q)
          }}
        >
          <label htmlFor="q" className="sr-only">Question</label>
          <textarea
            id="q"
            value={q}
            onChange={(e) => setQ(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault()
                run(q)
              }
            }}
            placeholder="e.g. Unit 7 keeps tripping on high pressure, what's going on?"
            rows={3}
            autoFocus
          />
          <div className="ask-row">
            <div className="seg" role="radiogroup" aria-label="Response mode">
              <button type="button" role="radio" aria-checked={mode === 'answer'} className={mode === 'answer' ? 'on' : ''}
                disabled={llmOff} onClick={() => setMode('answer')}
                title={llmOff ? 'Set ANTHROPIC_API_KEY on the server to enable answers' : 'Retrieve, then answer with Claude'}>
                Answer
              </button>
              <button type="button" role="radio" aria-checked={mode === 'evidence'} className={mode === 'evidence' ? 'on' : ''}
                onClick={() => setMode('evidence')} title="Retrieval only: show the evidence, no model call">
                Evidence only
              </button>
            </div>
            <button type="submit" className="btn-primary" disabled={busy || !q.trim()}>
              {busy ? <span className="spinner" aria-label="Searching" /> : 'Ask'}
            </button>
          </div>
          {examples.length > 0 && (
            <div className="chips examples" aria-label="Example questions">
              {examples.map((ex) => (
                <button type="button" key={ex.label} className={`chip chip-${ex.category}`} title={ex.question}
                  onClick={() => {
                    setQ(ex.question)
                    run(ex.question)
                  }}>
                  {ex.label}
                </button>
              ))}
            </div>
          )}
        </form>

        {err && (
          <div className="card error" role="alert">
            <b>Request failed.</b> {err}
          </div>
        )}

        {busy && !res && <Skeleton />}

        {res && (
          <div className={`results ${busy ? 'stale' : ''}`}>
            <div className="result-head">
              <Entities e={res.entities} />
            </div>
            <TimingBar t={res.timings} model={res.model} />
            {res.mode === 'answer' && res.answer !== undefined && <AnswerCard r={res} onZoom={onZoom} />}
            {res.mode === 'evidence' && (
              <p className="card note small">
                Evidence-only mode: these are the items retrieved for your question. No model was called.
                {llmOff && ' Set ANTHROPIC_API_KEY on the server to get written answers with citations.'}
              </p>
            )}
            <EvidenceList items={res.candidates} onZoom={onZoom} />
          </div>
        )}

        {!res && !busy && history.length > 0 && (
          <section className="card">
            <h3 className="section-title">Recent</h3>
            <ul className="history">
              {history.map((h) => (
                <li key={h}>
                  <button onClick={() => { setQ(h); run(h) }}>{h}</button>
                </li>
              ))}
            </ul>
          </section>
        )}
      </main>

      {zoom && <Lightbox src={zoom.src} caption={zoom.cap} onClose={() => setZoom(null)} />}
    </div>
  )
}

function StatusPill({ health, error }: { health: Health | null; error: boolean }) {
  if (error) return <span className="pill pill-bad">API offline</span>
  if (!health) return <span className="pill">Connecting…</span>
  const idx = health.index
  const title = `${health.manuals} manuals · ${idx.text ?? 0} text chunks · ${idx.image ?? 0} images · ${idx.audio ?? 0} call windows · ${health.units} units`
  return (
    <span className={`pill ${health.llm_available ? 'pill-ok' : 'pill-warn'}`} title={title}>
      {health.llm_available ? `Answers on · ${health.model}` : 'Evidence only (no API key)'}
    </span>
  )
}

function Skeleton() {
  return (
    <div className="card skeleton" aria-hidden>
      <div className="sk sk-line" />
      <div className="sk sk-line short" />
      <div className="sk sk-block" />
    </div>
  )
}
