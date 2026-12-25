"""python -m fieldnote.ingest            # import data/corpus into Postgres and index it
python -m fieldnote.ingest --worker   # run a standalone ingest worker (the API runs one too)

One document (an uploaded file) -> per-modality chunks -> per-modality encoders ->
rows in Postgres `chunks` with a modality tag and a text or image pgvector column.

  manuals (PDF)  -> text chunks (bge)  + figure/table crops (SigLIP pixels)
  photos (JPEG)  -> SigLIP pixels; field-app metadata kept as payload
  calls (MP3)    -> Whisper segments -> ~45 s windows (bge), timestamps kept

No image is captioned here. The only text attached to an image is text that
already exists in the source (a figure label printed on the page, the photo's
upload metadata); it is used for filtering and reranking, never embedded in
place of the pixels.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image
from psycopg.types.json import Jsonb

from . import config, db, encoders

HEADER_FOOTER_PT = 44
FIG_LABEL_RE = re.compile(r"^(Figure|Fig\.|Table)\s+[\w.-]+", re.I)


@dataclass
class Chunk:
    chunk_id: str
    modality: str            # "text" | "image" | "audio"
    source: str              # "manual" | "photo" | "call"
    text: str                # text/audio: content. image: source-native context (label / upload metadata)
    meta: dict = field(default_factory=dict)
    image_path: str | None = None

    def payload(self) -> dict:
        return {"chunk_id": self.chunk_id, "modality": self.modality, "source": self.source,
                "text": self.text, "image_path": self.image_path, **self.meta}


# ----------------------------------------------------------------------- manuals

def _lines(page, H: float) -> list[dict]:
    """Text lines in reading order with font cues. A heading is a short bold line
    set larger than body text -- read from the font, not guessed from wording."""
    out = []
    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        for ln in b["lines"]:
            spans = [s for s in ln["spans"] if s["text"].strip()]
            if not spans:
                continue
            y0, y1 = ln["bbox"][1], ln["bbox"][3]
            if y0 < HEADER_FOOTER_PT or y1 > H - HEADER_FOOTER_PT:
                continue
            text = " ".join(" ".join(s["text"] for s in spans).split())
            size = max(s["size"] for s in spans)
            bold = all(("bold" in s["font"].lower()) or (s["flags"] & 16) for s in spans)
            out.append({"text": text, "bbox": tuple(ln["bbox"]), "size": size,
                        "heading": bold and size >= 11 and len(text.split()) <= 8 and not FIG_LABEL_RE.match(text)})
    return out


def parse_manual(pdf: Path, crop_dir: Path, model_id: str | None = None, doc_name: str | None = None,
                 key: str | None = None) -> list[Chunk]:
    doc = pymupdf.open(pdf)
    model_id = model_id or pdf.stem
    doc_name = doc_name or pdf.name
    key = key or pdf.stem
    title = (doc.metadata or {}).get("title") or model_id
    chunks: list[Chunk] = []
    heading = ""
    for pno, page in enumerate(doc, start=1):
        H = page.rect.height
        lines = _lines(page, H)
        heading_at_top = heading
        headings: list[tuple[float, str]] = []      # (y, heading) on this page, for figure context
        labels = [ln for ln in lines if FIG_LABEL_RE.match(ln["text"])]
        # ---- text: consecutive body lines under the same heading -> ~120-word chunks with a bbox
        buf, bbox = [], None
        def flush():
            nonlocal buf, bbox
            if buf:
                body = " ".join(buf)
                chunks.append(Chunk(
                    chunk_id=f"{key}#p{pno}#t{len(chunks)}", modality="text", source="manual",
                    text=f"{model_id} manual, {heading}: {body}" if heading else f"{model_id} manual: {body}",
                    meta={"doc": doc_name, "title": title, "model_id": model_id, "page": pno,
                          "bbox": list(bbox), "section": heading}))
            buf, bbox = [], None
        for ln in lines:
            if ln["heading"]:
                flush()
                heading = ln["text"]
                headings.append((ln["bbox"][1], heading))
                continue
            if FIG_LABEL_RE.match(ln["text"]):
                continue  # figure labels travel with their figure
            buf.append(ln["text"])
            r = ln["bbox"]
            bbox = r if bbox is None else (min(bbox[0], r[0]), min(bbox[1], r[1]), max(bbox[2], r[2]), max(bbox[3], r[3]))
            if sum(len(x.split()) for x in buf) > 120:
                flush()
        flush()

        # ---- figures: every raster region on the page, cropped from the rendered page
        regions = [pymupdf.Rect(info["bbox"]) for info in page.get_image_info()]
        if not regions and len(page.get_drawings()) > 60:   # vector-drawn chart fallback: whole content area
            regions = [pymupdf.Rect(36, HEADER_FOOTER_PT, page.rect.width - 36, H - HEADER_FOOTER_PT)]
        for k, r in enumerate(regions):
            if r.width < 80 or r.height < 60:
                continue
            label = next((lb["text"] for lb in labels  # printed label just below (or above) the region
                          if abs(lb["bbox"][1] - r.y1) < 40 or abs(r.y0 - lb["bbox"][3]) < 40), "")
            fig_heading = next((h for y, h in reversed(headings) if y < r.y0), heading_at_top)
            # the prose printed directly above the figure (source-native, not generated)
            above = [ln["text"] for ln in lines if not ln["heading"] and not FIG_LABEL_RE.match(ln["text"])
                     and r.y0 - 160 < ln["bbox"][3] <= r.y0 + 2]
            nearby = " ".join(" ".join(above).split()[-60:])
            out = crop_dir / f"{key}_p{pno:03d}_f{k}.png"
            page.get_pixmap(clip=r, dpi=170).save(out)
            chunks.append(Chunk(
                chunk_id=f"{key}#p{pno}#f{k}", modality="image", source="manual",
                text=f"{model_id} manual page {pno}, section '{fig_heading}'. {label}. {nearby}".strip(),
                image_path=out.relative_to(config.ROOT).as_posix(),
                meta={"doc": doc_name, "title": title, "model_id": model_id, "page": pno,
                      "bbox": [r.x0, r.y0, r.x1, r.y1], "section": fig_heading, "label": label,
                      "nearby": nearby}))
    doc.close()
    return chunks


# ------------------------------------------------------------------------ photos

def parse_photo(d: dict, assets: dict[int, dict]) -> list[Chunk]:
    path = config.ROOT / d["path"]
    with Image.open(path) as im:   # validates the file is a decodable image
        im.verify()
    a = assets.get(d["unit_no"], {}) if d["unit_no"] is not None else {}
    photo_id = Path(d["filename"]).stem
    unit = f"unit {d['unit_no']}" if d["unit_no"] is not None else "unassigned unit"
    where = f" ({a.get('model_id', '?')} at {a.get('site', '?')}, {a.get('roof_location', '')})" if a else ""
    return [Chunk(
        chunk_id=f"doc{d['id']}:photo", modality="image", source="photo",
        text=(f"Job-site photo, {unit}{where}, taken {d['taken_at'] or 'unknown date'} by {d['author'] or 'unknown'}. "
              f"Tech note: {d['note'] or '(no note)'}"),
        image_path=d["path"],
        meta={"photo_id": photo_id, "unit_no": d["unit_no"], "site": a.get("site"), "model_id": a.get("model_id"),
              "taken_at": d["taken_at"], "uploaded_by": d["author"], "note": d["note"]})]


# ------------------------------------------------------------------------- calls

def transcript(d: dict) -> list[dict]:
    tdir = config.INDEX / "transcripts"
    tdir.mkdir(parents=True, exist_ok=True)
    cache = tdir / f"{d['sha256'][:16]}.json"
    legacy = tdir / f"{Path(d['filename']).stem}.json"   # caches from the pre-Postgres pipeline
    for p in (cache, legacy):
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    r = subprocess.run([sys.executable, "-m", "fieldnote.transcribe", str(config.ROOT / d["path"]), str(cache)],
                       capture_output=True, text=True, timeout=3600, cwd=config.ROOT)
    if r.returncode != 0 or not cache.exists():
        tail = ((r.stderr or r.stdout).strip().splitlines()[-1:] or ["unknown error"])[0][:300]
        if "MemoryError" in tail or "bad allocation" in tail:
            raise RuntimeError("not enough free memory to run speech-to-text. Close other apps (or set "
                               "FIELDNOTE_WHISPER_MODEL=base) and press Reindex. The transcript is cached once it succeeds.")
        raise RuntimeError(f"transcription failed: {tail}")
    return json.loads(cache.read_text(encoding="utf-8"))


def parse_call(d: dict, window_s: float = 45.0, overlap_s: float = 10.0) -> list[Chunk]:
    segs = transcript(d)
    call_id = Path(d["filename"]).stem
    chunks, start, k = [], 0.0, 0
    end_all = segs[-1]["end"] if segs else 0
    while start < end_all:
        win = [s for s in segs if s["end"] > start and s["start"] < start + window_s]
        if win:
            chunks.append(Chunk(
                chunk_id=f"doc{d['id']}:call#{k}", modality="audio", source="call",
                text=f"Support call {call_id} on {d['taken_at'] or 'unknown date'}, case model {d['model_id'] or 'unknown'}: "
                     + " ".join(s["text"] for s in win),
                meta={"call_id": call_id, "file": d["path"], "date": d["taken_at"], "caller": d["author"],
                      "model_id": d["model_id"], "start": round(win[0]["start"], 1), "end": round(win[-1]["end"], 1)}))
            k += 1
        start += window_s - overlap_s
    return chunks


# ------------------------------------------------------------- document pipeline

def _assets() -> dict[int, dict]:
    with db.conn() as c:
        return {r["unit_no"]: r for r in c.execute("SELECT unit_no, site, model_id, roof_location FROM assets")}


def process_document(d: dict) -> int:
    """Parse, embed and (re)write all chunks for one document. Returns chunk count."""
    config.CROPS.mkdir(parents=True, exist_ok=True)
    if d["kind"] == "manual":
        chunks = parse_manual(config.ROOT / d["path"], config.CROPS, model_id=d["model_id"] or Path(d["filename"]).stem,
                              doc_name=d["filename"], key=f"doc{d['id']}")
    elif d["kind"] == "photo":
        chunks = parse_photo(d, _assets())
    else:
        chunks = parse_call(d)
    for c in chunks:
        c.meta["document_id"] = d["id"]

    text_like = [c for c in chunks if c.modality in ("text", "audio")]
    images = [c for c in chunks if c.modality == "image"]
    tv = list(encoders.embed_texts([c.text for c in text_like])) if text_like else []
    iv: list = []
    for i in range(0, len(images), 16):
        batch = [Image.open(config.ROOT / c.image_path) for c in images[i:i + 16]]
        iv.extend(encoders.embed_images(batch))
    rows = [(c, v, None) for c, v in zip(text_like, tv)] + [(c, None, v) for c, v in zip(images, iv)]

    def vec(x):
        return None if x is None else np.asarray(x, dtype=np.float32)

    with db.conn() as conn:
        conn.execute("DELETE FROM chunks WHERE document_id = %s", (d["id"],))
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (chunk_id, document_id, modality, source, model_id, unit_no, doc, page, payload, "
                "text_vec, image_vec) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                [(c.chunk_id, d["id"], c.modality, c.source, c.meta.get("model_id"), c.meta.get("unit_no"),
                  c.meta.get("doc"), c.meta.get("page"), Jsonb(c.payload()), vec(t), vec(v)) for c, t, v in rows])
        conn.execute("UPDATE documents SET status = 'ready', error = NULL, n_chunks = %s, updated_at = now() "
                     "WHERE id = %s", (len(chunks), d["id"]))
        db.bump_version(conn)
    return len(chunks)


# ---------------------------------------------------------------- registration

KIND_BY_EXT = {".pdf": "manual", ".jpg": "photo", ".jpeg": "photo", ".png": "photo", ".webp": "photo",
               ".mp3": "call", ".wav": "call", ".m4a": "call", ".ogg": "call", ".flac": "call"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def register(path: Path, kind: str, filename: str, sha: str | None = None, **meta) -> tuple[dict, bool]:
    """Insert a queued document row (idempotent on file content). Returns (row, created)."""
    sha = sha or sha256_file(path)
    with db.conn() as c:
        row = c.execute(
            "INSERT INTO documents (kind, filename, path, sha256, bytes, model_id, unit_no, taken_at, author, note) "
            "VALUES (%(kind)s, %(filename)s, %(path)s, %(sha)s, %(bytes)s, %(model_id)s, %(unit_no)s, %(taken_at)s, "
            "%(author)s, %(note)s) ON CONFLICT (sha256) DO NOTHING RETURNING *",
            {"kind": kind, "filename": filename, "path": path.relative_to(config.ROOT).as_posix(), "sha": sha,
             "bytes": path.stat().st_size, "model_id": meta.get("model_id"), "unit_no": meta.get("unit_no"),
             "taken_at": meta.get("taken_at"), "author": meta.get("author"), "note": meta.get("note")}).fetchone()
        if row:
            return row, True
        return c.execute("SELECT * FROM documents WHERE sha256 = %s", (sha,)).fetchone(), False


# ---------------------------------------------------------------------- worker

def claim_next() -> dict | None:
    with db.conn() as c:
        return c.execute(
            "UPDATE documents SET status = 'processing', updated_at = now() WHERE id = ("
            "  SELECT id FROM documents WHERE status = 'queued' ORDER BY id FOR UPDATE SKIP LOCKED LIMIT 1"
            ") RETURNING *").fetchone()


def work_once(log=print) -> bool:
    d = claim_next()
    if d is None:
        return False
    t = time.time()
    try:
        n = process_document(d)
        log(f"[ingest] #{d['id']} {d['kind']} {d['filename']}: {n} chunks in {time.time() - t:.1f}s")
    except Exception as e:  # keep the worker alive; surface the failure on the document row
        with db.conn() as c:
            c.execute("UPDATE documents SET status = 'failed', error = %s, updated_at = now() WHERE id = %s",
                      (f"{type(e).__name__}: {e}"[:2000], d["id"]))
        log(f"[ingest] #{d['id']} {d['filename']} FAILED: {e}")
    return True


def requeue_stale():
    """Documents left 'processing' by a crashed worker go back in the queue (single-worker deployments)."""
    with db.conn() as c:
        c.execute("UPDATE documents SET status = 'queued' WHERE status = 'processing'")


def run_worker(stop: threading.Event, idle_s: float = 1.0, log=print):
    while not stop.is_set():
        if not work_once(log):
            stop.wait(idle_s)


# --------------------------------------------------------------- corpus import

def upsert_asset(c, unit_no: int, site: str, model_id: str, roof_location: str):
    c.execute("INSERT INTO assets (unit_no, site, model_id, roof_location) VALUES (%s,%s,%s,%s) "
              "ON CONFLICT (unit_no) DO UPDATE SET site = EXCLUDED.site, model_id = EXCLUDED.model_id, "
              "roof_location = EXCLUDED.roof_location, updated_at = now()", (unit_no, site, model_id, roof_location))


def import_corpus() -> int:
    """Register data/corpus (the synthetic contractor data) as documents. Idempotent."""
    n = 0
    if config.ASSETS_CSV.exists():
        with open(config.ASSETS_CSV, encoding="utf-8") as f, db.conn() as c:
            for r in csv.DictReader(f):
                upsert_asset(c, int(r["unit_no"]), r["site"], r["model_id"], r["roof_location"])
            db.bump_version(c)
    for pdf in sorted(config.MANUALS.glob("*.pdf")):
        n += register(pdf, "manual", pdf.name, model_id=pdf.stem)[1]
    meta = config.PHOTOS / "photos.jsonl"
    if meta.exists():
        for line in meta.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            n += register(config.PHOTOS / r["file"], "photo", r["file"], unit_no=r["unit_no"], taken_at=r["taken_at"],
                          author=r["uploaded_by"], note=r["note"])[1]
    meta = config.CALLS / "calls.jsonl"
    if meta.exists():
        for line in meta.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            n += register(config.CALLS / r["file"], "call", r["file"], model_id=r["case_model"], taken_at=r["date"],
                          author=r["caller"])[1]
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true", help="run forever, processing queued uploads")
    a = ap.parse_args()
    if a.worker:
        requeue_stale()
        print("ingest worker running (Ctrl+C to stop)")
        run_worker(threading.Event())
        return
    t0 = time.time()
    print(f"registered {import_corpus()} new documents")
    done = 0
    while work_once(log=lambda m: None):
        done += 1
        if done % 50 == 0:
            print(f"  processed {done} documents ({time.time() - t0:.0f}s)", flush=True)
    with db.conn() as c:
        counts = {r["modality"]: r["n"] for r in c.execute("SELECT modality, count(*) n FROM chunks GROUP BY 1")}
        failed = c.execute("SELECT filename, error FROM documents WHERE status = 'failed'").fetchall()
    print(f"indexed {counts} in {time.time() - t0:.0f}s; failed: {len(failed)}")
    for f in failed[:10]:
        print("  FAILED", f["filename"], f["error"])


if __name__ == "__main__":
    main()
