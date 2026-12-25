# Progress

Status as of 2026-12-26.

## Done
- **Synthetic corpus** (`fieldnote/synth/`), generated from one seeded ground truth:
  - 40 manual PDFs; chart values exist only in the figures
  - 602 job-site photos
  - 24 support calls voiced with offline TTS, cut to an 8 kHz phone band (22.7 min)
  - a 40-unit asset registry
- **Eval set**: 40 questions (15 text, 10 audio, 15 pixels-only), plus a held-out set of 40 (seed 99).
- **Ingest**:
  - manuals: PyMuPDF text chunks with bounding boxes, plus figure crops
  - photos and figures: SigLIP image embeddings
  - calls: faster-whisper in a subprocess, then bge text embeddings
  - every chunk carries a modality tag
- **Storage**: Postgres + pgvector (embedded via `pgserver`, or any server through `DATABASE_URL`). Replaced embedded Qdrant with no change in recall and lower latency.
- **Retrieval**: late fusion.
  - three parallel searches, one per modality
  - figures on the same page as a strong text hit are pulled in
  - MiniLM cross-encoder rerank (int8)
  - unit → model resolution through the asset registry
- **Synthesis**: Claude Sonnet 5.5. Images go in as pixels, the answer comes back as structured JSON, and citations carry the page number plus a crop or an audio clip.
- **Caption-only baseline**: the same Claude model captions every image (`fieldnote/baseline.py`).
- **UI** (React + Vite):
  - Ask tab with answer and evidence modes
  - Library tab: upload, live ingest status, reindex, delete
  - Units tab: registry editor
- **API**: FastAPI, with an in-process ingest worker; uploads are deduplicated by SHA-256.

## Measured (CPU laptop, i5-8350U / 8 GB)
| metric | result |
|---|---|
| recall into the LLM set, 15 pixels-only questions | 15/15 (multimodal) vs 0/15 (text-only) |
| recall into the LLM set, all 40 / held-out 40 | 40/40 / 40/40 |
| retrieval p95 at k=20 | 1.45 s |

## Pending (needs `ANTHROPIC_API_KEY`)
- [ ] Answer accuracy: `python -m fieldnote.evaluate --mode multimodal`
- [ ] Caption baseline: `python -m fieldnote.baseline`, then `--mode caption` (about $5 of captions)
- [ ] End-to-end p95 latency, including the LLM call (budget 6 s)
- [ ] Per-answer citation check (page number + crop)

## Known limitations / next
- The reranker is text-only; images are scored through their source-native context. Upgrade: a multimodal reranker on a GPU.
- Open-ended questions get one image slot. Idea: a recency prior for photos.
- Speech-to-text can run out of memory on an 8 GB machine while the server is running (it fails with a clear message; free memory and press Reindex).
- The photos are procedural, so robustness to real roof photos is untested.
