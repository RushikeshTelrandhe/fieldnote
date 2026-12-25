# Fieldnote — multimodal RAG for HVAC field techs

A tech on a roof asks *"why does unit 7 keep tripping on high pressure?"*. The answer is spread across a
chart in the unit's manual, a gauge photo another tech uploaded last week, a photo of a fouled condenser
coil, and a support call where the manufacturer mentioned a bulletin. Fieldnote retrieves across all
three modalities in one system and answers with a citation the tech can check by eye: page number plus
the cropped figure, photo or paragraph, or the exact audio clip.

**What it proves:** questions whose evidence exists only inside a picture can be answered, and you can
show it in a table against the caption-only approach.

## Status against the ship gate

Measured on a CPU-only laptop (i5-8350U, 8 GB RAM, no GPU), default-scale corpus in Postgres + pgvector, k = 20.
After moving from embedded Qdrant to Postgres, recall was unchanged and retrieval got faster: exact pgvector scans beat
the embedded Qdrant's Python brute force.

| gate | status |
|---|---|
| 40-question eval, 15 unanswerable from text alone | **done.** 15 text, 10 audio, 15 pixels-only; text-only retrieval finds 0/15 of the visual evidence (table below) |
| beat caption-only baseline on the 15, in a table | **built, not yet run.** Needs `ANTHROPIC_API_KEY` for captioning and synthesis |
| every answer cites page number + cropped image | **built.** Citation crops render for figures, photos and paragraph bboxes, and calls get timestamped clips; checked per answer by `evaluate` once synthesis runs |
| p95 latency < 6 s at k = 20 | **retrieval p95 = 1.45 s** (Postgres/pgvector), leaving about 4.5 s for the LLM call; end-to-end p95 not yet measured |

### Retrieval (no API key needed)

| mode | slice | recall@20 | recall in the 6 items sent to the LLM |
|---|---|---|---|
| multimodal | visual, pixels-only (15) | 100% | 100% |
| multimodal | text (15) | 100% | 100% |
| multimodal | audio (10) | 100% | 100% |
| multimodal, **held-out** questions (seed 99) | all (40) | 100% | 100% |
| text only (no image index) | visual, pixels-only (15) | **0%** | **0%** |
| text only (no image index) | text + audio (25) | 100% | 100% |

| mode | retrieval p50 | retrieval p95 |
|---|---|---|
| multimodal (bge + SigLIP + 3 searches + rerank) | 1.22 s | 1.45 s |
| text only | 0.58 s | 0.72 s |

Two retrieval fixes were tuned while looking at the dev questions: the entity-stripped rerank query and
the caption-style SigLIP query (both explained below). `questions_heldout.jsonl` is a fresh draw from the
same world that was not looked at while tuning, and it scores the same.

### Answer accuracy vs. the caption baseline

Pending an API key. Run these four commands, which fill `runs/report.md`:

```bash
python -m fieldnote.evaluate --mode multimodal
python -m fieldnote.baseline            # ~800 captions with claude-sonnet-5-5, est. ~$5
python -m fieldnote.evaluate --mode caption
python -m fieldnote.evaluate --report
```

### What tuning on this hardware taught

* **The cross-encoder was the latency budget.** 44 pairs × 160 tokens took 2.2 s in the forward pass on
  this CPU, and thread count barely mattered. The fix: 12 candidates per modality, a 160-token cap and
  int8 dynamic quantization, which has 0.988 rank correlation with fp32 and leaves top-1 unchanged.
  Rerank dropped from 2.3 s to about 1.2 s.
* **A text reranker is biased against images.** Asked *"the board on unit 27 is flashing F24"*,
  SigLIP ranked the status-code table first among images. The MiniLM cross-encoder then buried it,
  because every photo's metadata repeats "unit 27" and the table's label doesn't. Unit and model mentions
  are already hard filters, so inside the candidate set they carry no information. Removing them from
  the rerank query (and giving figures the paragraph printed above them) fixed it.
* **SigLIP wants captions, not questions.** "What's the serial number of unit 13?" ranks a failed
  capacitor above the nameplates; "an image of serial number" ranks all three nameplates first. The image
  tower gets a generic rewrite (drop wh-words, fillers and resolved entities, add a caption frame). There
  are no hand-written keyword-to-concept rules.

## Docs

- [PROGRESS.md](PROGRESS.md): status, measured results, pending items
- [docs/INTERVIEW.md](docs/INTERVIEW.md): interview Q&A on the design

## Architecture

```
 Library UI / POST /api/documents ─► data/uploads/ + documents row (status=queued, sha256-deduped)
                                              │  in-process worker: claim with FOR UPDATE SKIP LOCKED
                                              ▼
 manual PDF ── PyMuPDF ─┬─ text lines → ~120-word chunks + bbox ──── bge-small ─┐
                        └─ raster regions → 170-dpi crops ────────── SigLIP ────┤   Postgres + pgvector
 photo      ── field-app metadata (unit, date, uploader, note) ───── SigLIP ────┤   chunks: modality tag,
 call audio ── faster-whisper → timestamped segments → 45 s windows ─ bge-small ─┘   text_vec vector(384),
                                                                                    image_vec vector(768)
 question ─ asset registry (unit 7 → model) ─┬─ bge  → text_vec,  modality=text   ┐
                                             ├─ bge  → text_vec,  modality=audio  ├─ merge
                                             └─ SigLIP text tower → image_vec     ┘    │
         page-neighbour hop (strong text hit on p.4 pulls in the figure on p.4) ◄──────┤
         cross-encoder rerank of merged set + per-modality calibrated first-stage ◄────┘
         top-20 ─► top-6 to Claude (images as pixels, never captions) ─► JSON answer + evidence ids
                                                                       ─► page no. + crop / audio clip
```

* **Every modality has its own encoder.** Nothing is captioned into text on the main path. The only text
  attached to an image is text that already exists in the source: the "Figure 6-2 …" label printed on
  the page, or the uploader, date and note from the field app. That text is used for filtering and
  reranking. It is never embedded in place of the pixels.
* **Modality tag on every chunk** (`text` / `image` / `audio`), used as a hard SQL pre-filter so each
  parallel search stays in its own lane.
* **Postgres is the single source of truth.** It holds `documents` (every file, its metadata and ingest
  status), `chunks` (payload plus one pgvector column per embedding space), `assets` (the unit registry)
  and a version counter that tells running retrievers to reload the registry. Search is exact cosine,
  with no ANN index: at the brief's full scale (~20k chunks) that takes tens of ms, and filtered searches
  can't come back short the way filtered HNSW can.
* **Late fusion.** Three independent searches, then one cross-encoder reranks the merged candidates.
  Raw cosine scores from different embedding spaces are never compared directly. They are min-max
  calibrated within each modality and added to the cross-encoder logit.
* **Entity resolution through the asset registry.** "Unit 7" maps to its model, which restricts manual
  pages to that model's manual and photos to that unit. Without this, every manual's discharge chart
  looks identical to SigLIP.
* **Synthesis sees pixels.** The top 6 evidence items go to Claude (`claude-sonnet-5-5`, effort `low`,
  structured JSON output, server-side refusal fallback enabled). Charts and photos are sent as images,
  and the model reads the value off the curve or gauge itself.

## Early vs late fusion, and why captions lose

**Early fusion** puts every modality into one joint representation before retrieval: a single
multimodal embedding per item (CLIP-style shared space, or a VLM embedding of the rendered page such as
ColPali), and one index. It is simple to query, but every modality must share one geometry. Text-to-text
similarity in a CLIP space is much worse than in a dedicated text model, and one modality's score
distribution can swamp another's.

**Late fusion** (what this repo does) keeps a specialist encoder and index per modality, searches each
in parallel, and merges at the candidate level. That needs a shared judge (the cross-encoder) because
cosine 0.31 in SigLIP space and cosine 0.78 in bge space mean nothing relative to each other. It costs a
rerank pass, but each modality is retrieved by the best tool for it, and you can add or swap one without
re-embedding the others.

**Why a caption throws the answer away.** The question *"normal discharge pressure at 97 °F ambient,
75 °F return air"* needs one y-value read at one x position on one of three curves. A caption, even a
good one that transcribes axis labels and a few points, is a lossy summary written *before anyone knew
the question*. It keeps "pressure rises from ~240 to ~545 psig across 65–115 °F" and drops the curve
shape between gridlines, which is the thing the question needed. Captioning is compression with no
knowledge of the query. Retrieving the pixels and letting the vision model read them *with the question
in hand* is not.

## Running it

```bash
uv sync                                              # CPU torch; ~2 GB of models download on first use
python -m fieldnote.synth.generate                   # synthetic corpus + ground truth + 40-question eval
python -m fieldnote.ingest                           # import data/corpus into Postgres + index it
python -m fieldnote.ask "unit 7 keeps tripping on high pressure" --retrieval-only

export ANTHROPIC_API_KEY=...                         # needed for synthesis + caption baseline
python -m fieldnote.evaluate --mode multimodal       # the system
python -m fieldnote.baseline                         # captions every image with the same Claude model
python -m fieldnote.evaluate --mode caption          # the trap
python -m fieldnote.evaluate --mode textonly         # no images at all
python -m fieldnote.evaluate --report                # writes runs/report.md
cd web && npm install && npm run build && cd ..     # React UI -> web/dist
uvicorn fieldnote.app:app --port 8000                # API + UI at http://127.0.0.1:8000
```

**UI** (`web/`, Vite + React + TypeScript). It's phone-first and high contrast, and follows the system
light/dark setting. Ask a question, and resolved equipment shows as chips (unit 7 → KR-PKG102G). A
latency bar shows embed / search / rerank / model time against the 6 s budget. The answer card leads
with the number, and its citations show the page number and a tap-to-enlarge crop, or play the exact
call clip. The top-20 evidence list can be filtered by modality, marks which items went to the model,
and expands to show the original page region. **Evidence-only** mode works with no API key. `?q=` links
are shareable. For development, run `npm run dev` in `web/` (port 5173, proxies `/api` to :8000).

**Adding your own data.** In the UI, the **Library** tab takes drag-and-drop uploads of manuals (PDF),
job photos (JPG/PNG/WebP) and call recordings (MP3/WAV/M4A/OGG/FLAC), with batch metadata: model, unit,
date, uploader or caller, and note. Files are saved under `data/uploads/` and recorded in Postgres. The
server's background worker indexes them: queued → indexing → ready, or failed with the error shown.
Re-uploading identical content is detected by SHA-256. Delete removes the row, its chunks, its crops and
the uploaded file. The **Units** tab edits the unit → model registry, and changing a unit re-indexes its
photos. Everything is also available over the REST API (`/api/documents`, `/api/assets`; see
`fieldnote/app.py`).

**Database.** With `DATABASE_URL` unset, an embedded Postgres 16 with pgvector (pip `pgserver`) starts
automatically, with its data in `data/pg`. It needs no install or admin rights, and the server, CLI and
evals can share it at the same time. To use a real server, set
`DATABASE_URL=postgresql://user:pass@host/db` on any Postgres where the `vector` extension is available;
the schema is created on first connect. `python -m fieldnote.ingest --worker` runs extra standalone
workers.

Use `.venv/Scripts/python` on Windows if the venv isn't activated.

## The corpus is synthetic, on purpose

No real contractor data was available, so `fieldnote/synth/` generates a reproducible one from a single
seeded ground-truth object (`data/truth/world.json`):

| asset | default | how it's made | what lives only there |
|---|---|---|---|
| equipment manuals | 40 PDFs | PyMuPDF text layer + matplotlib figures inserted as raster images | discharge-pressure curves, superheat charging charts, blower tables, wiring colours, scanned fault-code tables |
| job-site photos | 602 JPEGs | procedural renders, then tilt, perspective, blur, noise, vignette and JPEG compression | gauge needle readings, nameplate serials, which part failed (tech notes are deliberately useless: "pic", "see pic") |
| support calls | 24 MP3s (22.7 min) | Windows SAPI with two voices, cut to an 8 kHz phone band | bulletin numbers, firmware versions, part numbers, charge corrections |
| asset registry | 40 units | CSV | unit → model / site |

`--scale full` produces the brief's real size (300 manuals, 4,000 photos). The pipeline is the same; on
this laptop's CPU, ingest time grows roughly linearly.

Because ground truth is exact, the eval needs no judge model. It has 15 text, 10 audio and 15
pixels-only questions with numeric tolerances matched to chart gridline resolution.

## Honest limitations

* **The reranker is text-only.** The MiniLM cross-encoder scores an image candidate through its
  source-native context (figure label, photo metadata), combined with its SigLIP score. A true
  multimodal reranker such as jina-reranker-m0, or ColPali-style late interaction, would score pixels
  directly. It was not used because those models are 2B+ parameters and too slow on a laptop CPU.
* **The photos are procedural.** They test the plumbing and the "evidence only in pixels" property, not
  SigLIP's robustness to real roof photos.
* **Open-ended questions get one image.** For *"unit 7 keeps tripping, what's going on?"* with no date
  or photo type, nothing distinguishes the fouled-coil photo from that unit's 15 other photos. A recency
  prior or a second image slot would help, at a latency cost.
* **Speech-to-text needs free memory.** Whisper runs in a short-lived subprocess so the API server doesn't hold
  it, but on an 8 GB laptop with an IDE and browser open there may still be no room. The call then shows as
  *failed* with a hint; free memory and press Reindex. The transcript is cached once it succeeds.
* **Entity resolution is a regex plus the asset registry.** That is fine for "unit 7" and model numbers,
  but not for "the big unit over the kitchen".
