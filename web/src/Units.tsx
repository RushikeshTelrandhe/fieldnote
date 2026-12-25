import { useCallback, useEffect, useState } from 'react'
import { deleteAsset, listAssets, listModels, putAsset } from './api'
import type { Asset } from './types'

const EMPTY: Asset = { unit_no: 0, model_id: '', site: '', roof_location: '' }

/** The asset registry: how "unit 7" in a question resolves to a model and its manual. */
export default function Units({ onChanged }: { onChanged?: () => void }) {
  const [rows, setRows] = useState<Asset[]>([])
  const [models, setModels] = useState<string[]>([])
  const [edit, setEdit] = useState<Asset | null>(null)
  const [isNew, setIsNew] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [filter, setFilter] = useState('')

  const refresh = useCallback(() => {
    listAssets().then(setRows).catch((e) => setErr(e.message))
    listModels().then(setModels).catch(() => {})
  }, [])
  useEffect(refresh, [refresh])

  const save = async () => {
    if (!edit) return
    if (!edit.unit_no || !edit.model_id.trim()) {
      setErr('Unit number and model are required.')
      return
    }
    if (isNew && rows.some((r) => r.unit_no === edit.unit_no)) {
      setErr(`Unit ${edit.unit_no} already exists. Edit it instead.`)
      return
    }
    try {
      await putAsset(edit)
      setEdit(null)
      setErr(null)
      refresh()
      onChanged?.()
    } catch (e) {
      setErr((e as Error).message)
    }
  }

  const remove = async (u: number) => {
    if (!confirm(`Remove unit ${u} from the registry?`)) return
    try {
      await deleteAsset(u)
      refresh()
      onChanged?.()
    } catch (e) {
      setErr((e as Error).message)
    }
  }

  const f = filter.trim().toLowerCase()
  const shown = f ? rows.filter((r) => `${r.unit_no} ${r.model_id} ${r.site} ${r.roof_location}`.toLowerCase().includes(f)) : rows

  return (
    <section className="card">
      <div className="lib-head">
        <h3 className="section-title">Units ({rows.length})</h3>
        <button className="btn-primary sm" onClick={() => { setEdit({ ...EMPTY, unit_no: Math.max(0, ...rows.map((r) => r.unit_no)) + 1 }); setIsNew(true); setErr(null) }}>
          Add unit
        </button>
      </div>
      <p className="muted small">
        When a tech asks about "unit 7", Fieldnote looks the unit up here to find its model, then searches that model's manual
        and that unit's photos. Changing a unit's model re-indexes its photos.
      </p>
      {err && <p className="error-text small" role="alert">{err}</p>}

      {edit && (
        <div className="unit-form">
          <label><span>Unit #</span>
            <input type="number" min={1} value={edit.unit_no || ''} disabled={!isNew}
              onChange={(e) => setEdit({ ...edit, unit_no: Number(e.target.value) })} /></label>
          <label><span>Model</span>
            <input list="unit-models" value={edit.model_id} onChange={(e) => setEdit({ ...edit, model_id: e.target.value })} placeholder="KR-PKG102G" />
            <datalist id="unit-models">{models.map((m) => <option key={m} value={m} />)}</datalist></label>
          <label><span>Site</span>
            <input value={edit.site} onChange={(e) => setEdit({ ...edit, site: e.target.value })} placeholder="Harbor Point Medical" /></label>
          <label><span>Location</span>
            <input value={edit.roof_location} onChange={(e) => setEdit({ ...edit, roof_location: e.target.value })} placeholder="north roof" /></label>
          <div className="unit-form-actions">
            <button className="btn-secondary" onClick={() => setEdit(null)}>Cancel</button>
            <button className="btn-primary" onClick={save}>{isNew ? 'Add' : 'Save'}</button>
          </div>
        </div>
      )}

      <input type="search" className="unit-filter" placeholder="Filter units…" value={filter} onChange={(e) => setFilter(e.target.value)} aria-label="Filter units" />
      <div className="table-wrap">
        <table className="units">
          <thead>
            <tr><th>Unit</th><th>Model</th><th>Site</th><th>Location</th><th>Photos</th><th /></tr>
          </thead>
          <tbody>
            {shown.map((r) => (
              <tr key={r.unit_no}>
                <td className="mono"><b>{r.unit_no}</b></td>
                <td className="mono">
                  {r.model_id}
                  {r.has_manual === false && <span className="warn small" title="No indexed manual for this model"> · no manual</span>}
                </td>
                <td>{r.site}</td>
                <td>{r.roof_location}</td>
                <td>{r.n_photos ?? 0}</td>
                <td className="row-actions">
                  <button className="btn-secondary sm" onClick={() => { setEdit({ ...r }); setIsNew(false); setErr(null) }}>Edit</button>
                  <button className="btn-danger sm" onClick={() => remove(r.unit_no)} disabled={(r.n_photos ?? 0) > 0}
                    title={(r.n_photos ?? 0) > 0 ? 'Delete or reassign its photos first' : 'Remove unit'}>Remove</button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}
