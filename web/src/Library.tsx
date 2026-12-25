import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { deleteDoc, listAssets, listDocs, listModels, reindexDoc, uploadDocs } from './api'
import type { Asset, Doc, DocKind, DocList, DocStatus, UploadResult } from './types'

const KIND_BY_EXT: Record<string, DocKind> = {
  pdf: 'manual', jpg: 'photo', jpeg: 'photo', png: 'photo', webp: 'photo',
  mp3: 'call', wav: 'call', m4a: 'call', ogg: 'call', flac: 'call',
}
const KIND_LABEL: Record<DocKind, string> = { manual: 'Manual', photo: 'Photo', call: 'Call' }
const ACCEPT = Object.keys(KIND_BY_EXT).map((e) => `.${e}`).join(',')
const PAGE = 25

const kindOf = (f: File): DocKind | undefined => KIND_BY_EXT[f.name.split('.').pop()?.toLowerCase() ?? '']
const fmtBytes = (n: number) => (n > 1 << 20 ? `${(n / (1 << 20)).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1024))} KB`)

export default function Library({ onChanged }: { onChanged?: () => void }) {
  const [list, setList] = useState<DocList | null>(null)
  const [kind, setKind] = useState<DocKind | ''>('')
  const [status, setStatus] = useState<DocStatus | ''>('')
  const [q, setQ] = useState('')
  const [offset, setOffset] = useState(0)
  const [err, setErr] = useState<string | null>(null)

  const refresh = useCallback(() => {
    listDocs({ kind, status, q, limit: PAGE, offset })
      .then((l) => {
        setList(l)
        setErr(null)
      })
      .catch((e) => setErr(e.message))
  }, [kind, status, q, offset])

  useEffect(() => {
    const t = setTimeout(refresh, q ? 250 : 0) // debounce typing in search
    return () => clearTimeout(t)
  }, [refresh, q])

  // poll while anything is waiting or indexing
  const busy = (list?.documents.queued ?? 0) + (list?.documents.processing ?? 0)
  useEffect(() => {
    if (!busy) return
    const t = setInterval(refresh, 2000)
    return () => clearInterval(t)
  }, [busy, refresh])

  const afterUpload = () => {
    setOffset(0)
    refresh()
    onChanged?.()
  }

  return (
    <div>
      <UploadPanel onDone={afterUpload} />

      <section className="card">
        <div className="lib-head">
          <h3 className="section-title">Library</h3>
          {list && <IndexSummary l={list} />}
        </div>
        <div className="filters">
          <input type="search" placeholder="Search file, model, unit, note…" value={q}
            onChange={(e) => { setQ(e.target.value); setOffset(0) }} aria-label="Search documents" />
          <select value={kind} onChange={(e) => { setKind(e.target.value as DocKind | ''); setOffset(0) }} aria-label="Kind">
            <option value="">All kinds</option>
            <option value="manual">Manuals</option>
            <option value="photo">Photos</option>
            <option value="call">Calls</option>
          </select>
          <select value={status} onChange={(e) => { setStatus(e.target.value as DocStatus | ''); setOffset(0) }} aria-label="Status">
            <option value="">Any status</option>
            <option value="queued">Queued</option>
            <option value="processing">Indexing</option>
            <option value="ready">Ready</option>
            <option value="failed">Failed</option>
          </select>
        </div>
        {err && <p className="error-text small" role="alert">{err}</p>}
        {list && list.items.length === 0 && <p className="muted">No documents match.</p>}
        <ul className="docs">
          {list?.items.map((d) => (
            <DocRow key={d.id} d={d} onChange={() => { refresh(); onChanged?.() }} />
          ))}
        </ul>
        {list && list.total > PAGE && (
          <div className="pager">
            <button className="btn-secondary" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>Previous</button>
            <span className="muted small">{offset + 1}–{Math.min(offset + PAGE, list.total)} of {list.total}</span>
            <button className="btn-secondary" disabled={offset + PAGE >= list.total} onClick={() => setOffset(offset + PAGE)}>Next</button>
          </div>
        )}
      </section>
    </div>
  )
}

function IndexSummary({ l }: { l: DocList }) {
  const queued = (l.documents.queued ?? 0) + (l.documents.processing ?? 0)
  return (
    <p className="muted small summary">
      {l.kinds.manual ?? 0} manuals · {l.kinds.photo ?? 0} photos · {l.kinds.call ?? 0} calls ·{' '}
      {(l.index.text ?? 0) + (l.index.image ?? 0) + (l.index.audio ?? 0)} indexed chunks
      {queued > 0 && <span className="pill pill-warn inline"><span className="spinner dark" /> indexing {queued}</span>}
      {(l.documents.failed ?? 0) > 0 && <span className="pill pill-bad inline">{l.documents.failed} failed</span>}
    </p>
  )
}

/* ------------------------------------------------------------------ upload */

function UploadPanel({ onDone }: { onDone: () => void }) {
  const [files, setFiles] = useState<File[]>([])
  const [drag, setDrag] = useState(false)
  const [meta, setMeta] = useState({ model_id: '', unit_no: '', taken_at: '', author: '', note: '' })
  const [progress, setProgress] = useState<number | null>(null)
  const [results, setResults] = useState<UploadResult[] | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [models, setModels] = useState<string[]>([])
  const [assets, setAssets] = useState<Asset[]>([])
  const input = useRef<HTMLInputElement>(null)

  useEffect(() => {
    listModels().then(setModels).catch(() => {})
    listAssets().then(setAssets).catch(() => {})
  }, [])

  const kinds = useMemo(() => new Set(files.map(kindOf)), [files])
  const unsupported = files.filter((f) => !kindOf(f))
  const has = (k: DocKind) => kinds.has(k)

  const add = (list: FileList | null) => {
    if (!list) return
    setResults(null)
    setFiles((prev) => {
      const seen = new Set(prev.map((f) => `${f.name}:${f.size}`))
      return [...prev, ...Array.from(list).filter((f) => !seen.has(`${f.name}:${f.size}`))]
    })
  }

  const submit = async () => {
    const ok = files.filter(kindOf)
    if (!ok.length) return
    setErr(null)
    setProgress(0)
    try {
      const r = await uploadDocs(ok, meta, setProgress)
      setResults(r.results)
      setFiles([])
      onDone()
    } catch (e) {
      setErr((e as Error).message)
    } finally {
      setProgress(null)
    }
  }

  const set = (k: keyof typeof meta) => (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) =>
    setMeta((m) => ({ ...m, [k]: e.target.value }))

  return (
    <section className="card upload">
      <h3 className="section-title">Add data</h3>
      <div
        className={`drop ${drag ? 'drag' : ''}`}
        onDragOver={(e) => { e.preventDefault(); setDrag(true) }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); add(e.dataTransfer.files) }}
        onClick={() => input.current?.click()}
        role="button" tabIndex={0}
        onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && input.current?.click()}
      >
        <input ref={input} type="file" multiple accept={ACCEPT} hidden onChange={(e) => { add(e.target.files); e.target.value = '' }} />
        <b>Drop files here or tap to choose</b>
        <span className="muted small">Manuals (PDF) · Job photos (JPG/PNG/WebP) · Call recordings (MP3/WAV/M4A)</span>
      </div>

      {files.length > 0 && (
        <>
          <ul className="pending">
            {files.map((f) => (
              <li key={`${f.name}:${f.size}`}>
                <span className={`kind kind-${kindOf(f) ?? 'bad'}`}>{kindOf(f) ? KIND_LABEL[kindOf(f)!] : 'Unsupported'}</span>
                <span className="fname">{f.name}</span>
                <span className="muted small">{fmtBytes(f.size)}</span>
                <button className="x" aria-label={`Remove ${f.name}`} onClick={() => setFiles((p) => p.filter((x) => x !== f))}>×</button>
              </li>
            ))}
          </ul>

          <div className="meta-grid">
            {(has('manual') || has('call')) && (
              <label>
                <span>Equipment model{has('manual') && <em> (manuals: defaults to file name)</em>}</span>
                <input list="models" value={meta.model_id} onChange={set('model_id')} placeholder="e.g. KR-PKG102G" />
                <datalist id="models">{models.map((m) => <option key={m} value={m} />)}</datalist>
              </label>
            )}
            {has('photo') && (
              <label>
                <span>Unit</span>
                <select value={meta.unit_no} onChange={set('unit_no')}>
                  <option value="">Not assigned</option>
                  {assets.map((a) => (
                    <option key={a.unit_no} value={a.unit_no}>Unit {a.unit_no} · {a.model_id} · {a.site}</option>
                  ))}
                </select>
              </label>
            )}
            {(has('photo') || has('call')) && (
              <>
                <label>
                  <span>{has('call') && !has('photo') ? 'Call date' : 'Date taken'}</span>
                  <input type="date" value={meta.taken_at} onChange={set('taken_at')} />
                </label>
                <label>
                  <span>{has('call') && !has('photo') ? 'Caller' : 'Uploaded by'}</span>
                  <input value={meta.author} onChange={set('author')} placeholder="e.g. J. Alvarez" />
                </label>
              </>
            )}
            {has('photo') && (
              <label className="wide">
                <span>Note</span>
                <input value={meta.note} onChange={set('note')} placeholder="What's in the photo (optional)" />
              </label>
            )}
          </div>
          {files.length > 1 && <p className="muted small">These details apply to every file in this batch.</p>}
          {unsupported.length > 0 && <p className="warn small">{unsupported.length} unsupported file(s) will be skipped.</p>}

          <div className="upload-row">
            {progress !== null && (
              <div className="progress" role="progressbar" aria-valuenow={Math.round(progress * 100)} aria-valuemin={0} aria-valuemax={100}>
                <span style={{ width: `${progress * 100}%` }} />
              </div>
            )}
            <button className="btn-secondary" onClick={() => setFiles([])} disabled={progress !== null}>Clear</button>
            <button className="btn-primary" onClick={submit} disabled={progress !== null || !files.some(kindOf)}>
              {progress !== null ? `Uploading ${Math.round(progress * 100)}%` : `Upload ${files.filter(kindOf).length}`}
            </button>
          </div>
        </>
      )}

      {err && <p className="error-text small" role="alert">{err}</p>}
      {results && (
        <ul className="upload-results small">
          {results.map((r, i) => (
            <li key={i} className={r.error ? 'error-text' : ''}>
              {r.error ? `✕ ${r.filename}: ${r.error}` : r.created ? `✓ ${r.filename}: queued for indexing` : `• ${r.filename}: already in the library`}
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}

/* ------------------------------------------------------------------- rows */

const STATUS_LABEL: Record<DocStatus, string> = { queued: 'Queued', processing: 'Indexing', ready: 'Ready', failed: 'Failed' }

function DocRow({ d, onChange }: { d: Doc; onChange: () => void }) {
  const [busy, setBusy] = useState(false)
  const act = async (fn: () => Promise<unknown>) => {
    setBusy(true)
    try {
      await fn()
      onChange()
    } catch (e) {
      alert((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  const detail = [
    d.model_id,
    d.unit_no != null ? `Unit ${d.unit_no}` : null,
    d.taken_at,
    d.author,
    d.status === 'ready' ? `${d.n_chunks} chunk${d.n_chunks === 1 ? '' : 's'}` : null,
    fmtBytes(d.bytes),
  ].filter(Boolean).join(' · ')
  return (
    <li className="doc">
      {d.kind === 'photo' ? (
        <a href={d.url} target="_blank" rel="noreferrer"><img className="doc-thumb" src={d.url} alt="" loading="lazy" /></a>
      ) : (
        <span className={`doc-icon kind-${d.kind}`} aria-hidden>{d.kind === 'manual' ? 'PDF' : '♪'}</span>
      )}
      <div className="doc-main">
        <a className="doc-name" href={d.url} target="_blank" rel="noreferrer">{d.filename}</a>
        <span className="muted small">{detail}</span>
        {d.note && <span className="small doc-note">"{d.note}"</span>}
        {d.error && <span className="error-text small">{d.error}</span>}
      </div>
      <span className={`status status-${d.status}`}>
        {(d.status === 'processing' || d.status === 'queued') && <span className="spinner dark" />}
        {STATUS_LABEL[d.status]}
      </span>
      <div className="doc-actions">
        <button className="btn-secondary sm" disabled={busy || d.status === 'processing' || d.status === 'queued'}
          onClick={() => act(() => reindexDoc(d.id))} title="Parse and embed again">Reindex</button>
        <button className="btn-danger sm" disabled={busy || d.status === 'processing'}
          onClick={() => confirm(`Delete ${d.filename} and its ${d.n_chunks} indexed chunks?`) && act(() => deleteDoc(d.id))}>
          Delete
        </button>
      </div>
    </li>
  )
}
