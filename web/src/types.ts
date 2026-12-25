export type Modality = 'text' | 'image' | 'audio'

export interface Health {
  llm_available: boolean
  model: string
  k: number
  n_to_llm: number
  index: Partial<Record<Modality, number>>
  units: number
  manuals: number
  documents?: Partial<Record<'queued' | 'processing' | 'ready' | 'failed', number>>
  worker_log?: string[]
}

export interface Example {
  label: string
  category: string
  question: string
}

export interface Candidate {
  rank: number
  chunk_id: string
  modality: Modality
  source: 'manual' | 'photo' | 'call'
  locator: string
  text: string
  score: number
  rerank: number
  first_stage: number
  via: 'search' | 'neighbour'
  sent_to_llm: boolean
  page: number | null
  doc: string | null
  unit_no: number | null
  taken_at: string | null
  call_id: string | null
  start: number | null
  end: number | null
  image_url: string | null
  crop_url: string | null
  clip_url: string | null
}

export interface Citation {
  evidence: string
  modality: Modality
  source: 'manual' | 'photo' | 'call'
  locator: string
  doc: string | null
  page: number | null
  photo_id: string | null
  call_id: string | null
  start: number | null
  end: number | null
  detail: string
  crop_url: string | null
  clip_url: string | null
}

export interface Timings {
  embed_ms: number
  search_ms: number
  rerank_ms: number
  retrieval_ms: number
  n_merged: number
  llm_ms?: number
  total_ms: number
}

export interface AskResponse {
  question: string
  mode: 'answer' | 'evidence'
  entities: { units: number[]; models: string[]; dates: string[] }
  candidates: Candidate[]
  timings: Timings
  answer?: string
  value?: string
  unit?: string
  answerable?: boolean
  citations?: Citation[]
  model?: string
}

export type DocKind = 'manual' | 'photo' | 'call'
export type DocStatus = 'queued' | 'processing' | 'ready' | 'failed'

export interface Doc {
  id: number
  kind: DocKind
  filename: string
  path: string
  url: string
  bytes: number
  model_id: string | null
  unit_no: number | null
  taken_at: string | null
  author: string | null
  note: string | null
  status: DocStatus
  error: string | null
  n_chunks: number
  created_at: string
  updated_at: string
  uploaded: boolean
}

export interface DocList {
  items: Doc[]
  total: number
  index: Partial<Record<Modality, number>>
  documents: Partial<Record<DocStatus, number>>
  kinds: Partial<Record<DocKind, number>>
  units: number
}

export interface UploadResult {
  filename: string
  created?: boolean
  document?: Doc
  error?: string
}

export interface Asset {
  unit_no: number
  site: string
  model_id: string
  roof_location: string
  n_photos?: number
  has_manual?: boolean
}
