"""Central paths and model choices. Everything is overridable by env var so the
same code runs on a laptop CPU or a GPU box."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("FIELDNOTE_ROOT", Path(__file__).resolve().parent.parent))
DATA = ROOT / "data"
CORPUS = DATA / "corpus"           # what the contractor actually has (ingested)
TRUTH = DATA / "truth"             # generator ground truth (never ingested)
INDEX = DATA / "index"             # crops, transcripts, audio clips
EVAL_DIR = DATA / "eval"
RUNS = ROOT / "runs"

MANUALS = CORPUS / "manuals"
PHOTOS = CORPUS / "photos"
CALLS = CORPUS / "calls"
ASSETS_CSV = CORPUS / "assets.csv"

UPLOADS = DATA / "uploads"         # files added through the UI/API
PG_DATA = DATA / "pg"              # embedded Postgres data dir (when DATABASE_URL is unset)
MAX_UPLOAD_MB = int(os.environ.get("FIELDNOTE_MAX_UPLOAD_MB", "300"))

CROPS = INDEX / "crops"
CAPTIONS = INDEX / "captions.jsonl"   # caption-only baseline

# Encoders: one per modality, no captioning in the main path.
TEXT_MODEL = os.environ.get("FIELDNOTE_TEXT_MODEL", "BAAI/bge-small-en-v1.5")
IMAGE_MODEL = os.environ.get("FIELDNOTE_IMAGE_MODEL", "google/siglip-base-patch16-224")
RERANK_MODEL = os.environ.get("FIELDNOTE_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
WHISPER_MODEL = os.environ.get("FIELDNOTE_WHISPER_MODEL", "small")

# Synthesis. Sonnet 5.5 chosen for the latency budget (p95 < 6 s end to end).
LLM_MODEL = os.environ.get("FIELDNOTE_LLM_MODEL", "claude-sonnet-5-5")
LLM_EFFORT = os.environ.get("FIELDNOTE_LLM_EFFORT", "low")


# Retrieval knobs
K_PER_MODALITY = int(os.environ.get("FIELDNOTE_K_PER_MODALITY", "12"))
K_FINAL = int(os.environ.get("FIELDNOTE_K", "20"))          # reranked set size (ship gate: k=20)
RERANK_MAX_TOKENS = int(os.environ.get("FIELDNOTE_RERANK_MAX_TOKENS", "160"))
N_TO_LLM = int(os.environ.get("FIELDNOTE_N_TO_LLM", "6"))    # evidence items sent to synthesis

TORCH_THREADS = int(os.environ.get("FIELDNOTE_TORCH_THREADS", str(os.cpu_count() or 4)))
