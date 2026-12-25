import type { AskResponse, Asset, DocList, Example, Health, UploadResult } from './types'

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`
    try {
      const body = await res.json()
      if (body?.detail) msg = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch {
      /* non-JSON error body */
    }
    throw new Error(msg)
  }
  return res.json() as Promise<T>
}

export const getHealth = () => fetch('/api/health').then((r) => json<Health>(r))
export const getExamples = () => fetch('/api/examples').then((r) => json<Example[]>(r))

export function ask(question: string, mode: 'answer' | 'evidence', signal?: AbortSignal) {
  return fetch('/api/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, mode }),
    signal,
  }).then((r) => json<AskResponse>(r))
}

/* ---------------------------------------------------------------- library */
export function listDocs(p: { kind?: string; status?: string; q?: string; limit?: number; offset?: number }) {
  const qs = new URLSearchParams()
  Object.entries(p).forEach(([k, v]) => v !== undefined && v !== '' && qs.set(k, String(v)))
  return fetch(`/api/documents?${qs}`).then((r) => json<DocList>(r))
}

export const deleteDoc = (id: number) => fetch(`/api/documents/${id}`, { method: 'DELETE' }).then((r) => json(r))
export const reindexDoc = (id: number) => fetch(`/api/documents/${id}/reindex`, { method: 'POST' }).then((r) => json(r))
export const listModels = () => fetch('/api/models').then((r) => json<string[]>(r))
export const listAssets = () => fetch('/api/assets').then((r) => json<Asset[]>(r))
export const deleteAsset = (unit: number) => fetch(`/api/assets/${unit}`, { method: 'DELETE' }).then((r) => json(r))
export const putAsset = (a: Asset) =>
  fetch(`/api/assets/${a.unit_no}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model_id: a.model_id, site: a.site, roof_location: a.roof_location }),
  }).then((r) => json<Asset>(r))

/** XHR instead of fetch so large manuals/recordings show real upload progress. */
export function uploadDocs(files: File[], meta: Record<string, string>, onProgress: (frac: number) => void) {
  return new Promise<{ results: UploadResult[] }>((resolve, reject) => {
    const fd = new FormData()
    files.forEach((f) => fd.append('files', f))
    Object.entries(meta).forEach(([k, v]) => v.trim() && fd.append(k, v.trim()))
    const xhr = new XMLHttpRequest()
    xhr.open('POST', '/api/documents')
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total)
    xhr.onload = () => {
      let body: unknown = null
      try {
        body = JSON.parse(xhr.responseText)
      } catch {
        /* ignore */
      }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body as { results: UploadResult[] })
      else reject(new Error((body as { detail?: string })?.detail ?? `${xhr.status} ${xhr.statusText}`))
    }
    xhr.onerror = () => reject(new Error('network error during upload'))
    xhr.send(fd)
  })
}
