import { useEffect, useState } from 'react'
import type { AskResponse, Candidate, Citation, Modality, Timings } from './types'

const MOD_LABEL: Record<Modality, string> = { text: 'Manual text', image: 'Image', audio: 'Call audio' }
const SRC_LABEL = { manual: 'Manual', photo: 'Job photo', call: 'Support call' } as const

export function ModalityBadge({ modality, source }: { modality: Modality; source?: keyof typeof SRC_LABEL }) {
  const label = modality === 'image' && source ? (source === 'photo' ? 'Photo' : 'Figure') : MOD_LABEL[modality]
  return <span className={`badge badge-${modality}`}>{label}</span>
}

/* ------------------------------------------------------------------ lightbox */

export function Lightbox({ src, caption, onClose }: { src: string; caption: string; onClose: () => void }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])
  return (
    <div className="lightbox" role="dialog" aria-modal="true" aria-label={caption} onClick={onClose}>
      <figure onClick={(e) => e.stopPropagation()}>
        <img src={src} alt={caption} />
        <figcaption>
          {caption}
          <button className="btn-ghost" onClick={onClose} aria-label="Close">Close</button>
        </figcaption>
      </figure>
    </div>
  )
}

/* ------------------------------------------------------------------ entities */

export function Entities({ e }: { e: AskResponse['entities'] }) {
  if (!e.units.length && !e.models.length && !e.dates.length) {
    return <p className="muted small">No unit or model recognized; searched all equipment.</p>
  }
  return (
    <div className="chips" aria-label="Resolved equipment">
      {e.units.map((u) => (
        <span key={u} className="chip chip-entity">Unit {u}</span>
      ))}
      {e.models.map((m) => (
        <span key={m} className="chip chip-entity mono">{m}</span>
      ))}
      {e.dates.map((d) => (
        <span key={d} className="chip chip-entity">{d}</span>
      ))}
    </div>
  )
}

/* -------------------------------------------------------------------- answer */

export function AnswerCard({ r, onZoom }: { r: AskResponse; onZoom: (src: string, cap: string) => void }) {
  const unanswerable = r.answerable === false
  return (
    <section className={`card answer ${unanswerable ? 'answer-none' : ''}`} aria-live="polite">
      {r.value && !unanswerable && (
        <div className="answer-value">
          <span className="value mono">{r.value}</span>
          {r.unit && <span className="value-unit">{r.unit}</span>}
        </div>
      )}
      <p className="answer-text">{r.answer}</p>
      {unanswerable && <p className="muted small">Not found in the retrieved manuals, photos or calls.</p>}
      {!!r.citations?.length && (
        <div className="citations">
          <h3 className="section-title">Verify it ({r.citations.length})</h3>
          {r.citations.map((c) => (
            <CitationCard key={c.evidence} c={c} onZoom={onZoom} />
          ))}
        </div>
      )}
      {r.answer && !r.citations?.length && !unanswerable && (
        <p className="warn small">The model gave no citation for this answer. Treat it with caution.</p>
      )}
    </section>
  )
}

function CitationCard({ c, onZoom }: { c: Citation; onZoom: (src: string, cap: string) => void }) {
  return (
    <article className="citation">
      <header>
        <span className="cite-id mono">{c.evidence}</span>
        <ModalityBadge modality={c.modality} source={c.source} />
        {c.page != null && <span className="page">p.{c.page}</span>}
      </header>
      <p className="locator">{c.locator}</p>
      {c.detail && <p className="detail">"{c.detail}"</p>}
      {c.crop_url && (
        <button className="crop" onClick={() => onZoom(c.crop_url!, c.locator)} aria-label={`Enlarge ${c.locator}`}>
          <img src={c.crop_url} alt={c.locator} loading="lazy" />
          <span className="zoom-hint">Tap to enlarge</span>
        </button>
      )}
      {c.clip_url && <audio controls preload="none" src={c.clip_url} className="clip" />}
    </article>
  )
}

/* ------------------------------------------------------------------ evidence */

export function EvidenceList({ items, onZoom }: { items: Candidate[]; onZoom: (src: string, cap: string) => void }) {
  const [filter, setFilter] = useState<Modality | 'all'>('all')
  const counts = items.reduce<Record<string, number>>((a, c) => ((a[c.modality] = (a[c.modality] ?? 0) + 1), a), {})
  const shown = filter === 'all' ? items : items.filter((c) => c.modality === filter)
  return (
    <section className="card">
      <div className="evidence-head">
        <h3 className="section-title">Retrieved evidence: top {items.length}</h3>
        <div className="seg" role="tablist" aria-label="Filter by modality">
          {(['all', 'text', 'image', 'audio'] as const).map((m) => (
            <button key={m} role="tab" aria-selected={filter === m} className={filter === m ? 'on' : ''}
              onClick={() => setFilter(m)}>
              {m === 'all' ? 'All' : MOD_LABEL[m]} <span className="count">{m === 'all' ? items.length : counts[m] ?? 0}</span>
            </button>
          ))}
        </div>
      </div>
      <p className="muted small">
        Three parallel searches (text, audio, image), merged and reranked by a cross-encoder.
        <span className="sent-dot" aria-hidden /> = sent to the model.
      </p>
      <ol className="evidence">
        {shown.map((c) => (
          <EvidenceRow key={c.chunk_id} c={c} onZoom={onZoom} />
        ))}
      </ol>
    </section>
  )
}

function EvidenceRow({ c, onZoom }: { c: Candidate; onZoom: (src: string, cap: string) => void }) {
  const [open, setOpen] = useState(false)
  const thumb = c.image_url
  return (
    <li className={`ev ${c.sent_to_llm ? 'ev-sent' : ''}`}>
      <button className="ev-row" onClick={() => setOpen((o) => !o)} aria-expanded={open}>
        <span className="ev-rank mono">{c.rank}</span>
        {thumb ? <img className="ev-thumb" src={thumb} alt="" loading="lazy" /> : <span className={`ev-icon ev-icon-${c.modality}`} aria-hidden>{c.modality === 'audio' ? '♪' : '¶'}</span>}
        <span className="ev-main">
          <span className="ev-top">
            <ModalityBadge modality={c.modality} source={c.source} />
            {c.via === 'neighbour' && <span className="tag" title="Pulled in because a strong text hit is on the same page">same page</span>}
            {c.sent_to_llm && <span className="sent-dot" title="Sent to the model" />}
          </span>
          <span className="ev-loc">{c.locator}</span>
        </span>
        <span className="ev-score mono" title={`rerank ${c.rerank} | first-stage ${c.first_stage}`}>{c.score.toFixed(1)}</span>
      </button>
      {open && (
        <div className="ev-body">
          <p className="ev-text">{c.text}</p>
          {c.modality === 'image' && thumb && (
            <button className="crop" onClick={() => onZoom(thumb, c.locator)}>
              <img src={thumb} alt={c.locator} loading="lazy" />
              <span className="zoom-hint">Tap to enlarge</span>
            </button>
          )}
          {c.modality === 'text' && c.crop_url && (
            <button className="crop" onClick={() => onZoom(c.crop_url!, c.locator)}>
              <img src={c.crop_url} alt={`Page crop: ${c.locator}`} loading="lazy" />
              <span className="zoom-hint">Original page region</span>
            </button>
          )}
          {c.clip_url && <audio controls preload="none" src={c.clip_url} className="clip" />}
          <p className="muted small mono">rerank {c.rerank} | first-stage {c.first_stage} | {c.chunk_id}</p>
        </div>
      )}
    </li>
  )
}

/* -------------------------------------------------------------------- timing */

const BUDGET_MS = 6000

export function TimingBar({ t, model }: { t: Timings; model?: string }) {
  const parts = [
    { k: 'embed', ms: t.embed_ms, label: 'Embed' },
    { k: 'search', ms: t.search_ms, label: 'Search' },
    { k: 'rerank', ms: t.rerank_ms, label: 'Rerank' },
    ...(t.llm_ms != null ? [{ k: 'llm', ms: t.llm_ms, label: 'Model' }] : []),
  ]
  const total = t.total_ms
  const scale = Math.max(BUDGET_MS, total)
  return (
    <section className="timing" aria-label={`Total ${(total / 1000).toFixed(2)} seconds`}>
      <div className="timing-bar">
        {parts.map((p) => (
          <span key={p.k} className={`seg-${p.k}`} style={{ width: `${(p.ms / scale) * 100}%` }} title={`${p.label} ${p.ms} ms`} />
        ))}
        <span className="budget" style={{ left: `${(BUDGET_MS / scale) * 100}%` }} title="6 s budget" />
      </div>
      <div className="timing-legend small">
        {parts.map((p) => (
          <span key={p.k}><i className={`dot seg-${p.k}`} />{p.label} {p.ms} ms</span>
        ))}
        <span className={total > BUDGET_MS ? 'over' : 'ok'}><b>{(total / 1000).toFixed(2)} s</b> / 6 s</span>
        {model && <span className="muted mono">{model}</span>}
      </div>
    </section>
  )
}
