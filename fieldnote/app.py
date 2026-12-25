"""uvicorn fieldnote.app:app --port 8000

JSON API for the React UI in web/ (and serves web/dist when built). Postgres is
the store; uploads land in data/uploads and are indexed by an in-process worker.

  GET    /api/health                   index + queue counts, whether Claude synthesis is available
  GET    /api/examples                 sample questions
  POST   /api/ask                      {question, mode: "answer" | "evidence"}
  GET    /api/documents                list (filter: kind, status, q; paging)
  POST   /api/documents                multipart upload: files[] + metadata -> queued for indexing
  GET    /api/documents/{id}
  DELETE /api/documents/{id}           removes rows, chunks, crops and (uploaded) file
  POST   /api/documents/{id}/reindex
  GET    /api/assets | PUT/DELETE /api/assets/{unit_no}   the unit -> model registry
  GET    /api/models                   known model ids (autocomplete)
  GET    /api/crop?chunk_id= | /api/clip?chunk_id=
  GET    /file/{path}                  raw files under data/ only
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config, db, encoders, ingest, store
from .citations import audio_clip, crop_path, locator
from .retrieve import Retriever

_retriever: Retriever | None = None
_init_lock = threading.Lock()
_stop = threading.Event()
_worker_log: list[str] = []


def retriever() -> Retriever:
    global _retriever
    with _init_lock:
        if _retriever is None:
            _retriever = Retriever("multimodal")
            encoders.warmup()
    return _retriever


def _log(msg: str):
    print(msg, flush=True)
    _worker_log.append(f"{time.strftime('%H:%M:%S')} {msg}")
    del _worker_log[:-50]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.pool()
    ingest.requeue_stale()
    retriever()
    t = threading.Thread(target=ingest.run_worker, args=(_stop,), kwargs={"log": _log}, daemon=True, name="ingest")
    t.start()
    yield
    _stop.set()
    t.join(timeout=5)


app = FastAPI(title="Fieldnote", lifespan=lifespan)


def llm_available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


# ----------------------------------------------------------------------- ask

class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    mode: str = "answer"


def _candidate(c, sent: set[str], rank: int) -> dict:
    pl = c.payload
    has_crop = bool(pl.get("image_path") or (pl.get("source") == "manual" and pl.get("bbox")))
    return {
        "rank": rank, "chunk_id": pl["chunk_id"], "modality": c.modality, "source": pl.get("source"),
        "locator": locator(pl), "text": pl.get("text", ""), "score": round(c.score, 2),
        "rerank": round(c.ce, 2), "first_stage": round(c.fs_norm, 2), "via": c.via,
        "sent_to_llm": pl["chunk_id"] in sent, "document_id": pl.get("document_id"),
        "page": pl.get("page"), "doc": pl.get("doc"), "unit_no": pl.get("unit_no"),
        "taken_at": pl.get("taken_at"), "call_id": pl.get("call_id"),
        "start": pl.get("start"), "end": pl.get("end"),
        "image_url": f"/file/{pl['image_path']}" if pl.get("image_path") else None,
        "crop_url": f"/api/crop?chunk_id={pl['chunk_id']}" if has_crop else None,
        "clip_url": f"/api/clip?chunk_id={pl['chunk_id']}" if pl.get("source") == "call" else None,
    }


@app.get("/api/health")
def health():
    c = store.counts()
    with db.conn() as conn:
        manuals = conn.execute("SELECT count(*) n FROM documents WHERE kind = 'manual' AND status = 'ready'").fetchone()["n"]
    return {"llm_available": llm_available(), "model": config.LLM_MODEL, "k": config.K_FINAL,
            "n_to_llm": config.N_TO_LLM, "index": c["index"], "documents": c["documents"], "kinds": c["kinds"],
            "units": c["units"], "manuals": manuals, "worker_log": _worker_log[-8:]}


@app.get("/api/examples")
def examples():
    out = [{"label": "Unit 7 high-pressure trips", "category": "mixed",
            "question": "Unit 7 keeps tripping on high pressure. What head pressure did J. Alvarez measure on it "
                        "on 2026-07-18, and what's likely causing it?"}]
    path = config.EVAL_DIR / "questions.jsonl"
    if path.exists():
        seen = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            q = json.loads(line)
            key = q.get("visual_kind") or q["category"]
            if key in seen or key == "anchor":
                continue
            seen.add(key)
            out.append({"label": key.replace("_", " "), "category": q["category"], "question": q["question"]})
    return out


@app.post("/api/ask")
def ask(body: Ask):
    q = body.question.strip()
    t0 = time.perf_counter()
    r = retriever().retrieve(q)
    sent = {c.payload["chunk_id"] for c in r.for_llm()}
    resp = {"question": q, "entities": r.entities, "mode": body.mode,
            "candidates": [_candidate(c, sent, i) for i, c in enumerate(r.candidates, 1)],
            "timings": {k: round(v) for k, v in r.timings.items()}}
    if body.mode == "answer":
        if not llm_available():
            raise HTTPException(503, "ANTHROPIC_API_KEY is not set on the server; use evidence mode")
        from .answer import synthesize
        out = synthesize(r)
        for c in out["citations"]:
            c["crop_url"] = f"/file/{c['crop']}" if c.get("crop") else None
            c["clip_url"] = f"/file/{c['clip']}" if c.get("clip") else None
        resp.update({k: out[k] for k in ("answer", "value", "unit", "answerable", "citations", "model", "usage")})
        resp["timings"]["llm_ms"] = round(out["llm_ms"])
    resp["timings"]["total_ms"] = round((time.perf_counter() - t0) * 1e3)
    return resp


# ------------------------------------------------------------------ documents

DOC_COLS = ("id, kind, filename, path, bytes, model_id, unit_no, taken_at, author, note, status, error, "
            "n_chunks, created_at, updated_at")
SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def _doc_out(d: dict) -> dict:
    d = dict(d)
    d["url"] = f"/file/{d['path']}"
    d["uploaded"] = d["path"].startswith("data/uploads/")
    for k in ("created_at", "updated_at"):
        d[k] = d[k].isoformat() if d.get(k) else None
    return d


@app.get("/api/documents")
def list_documents(kind: str | None = None, status: str | None = None, q: str | None = None,
                   limit: int = 50, offset: int = 0):
    where, args = [], {}
    if kind:
        where.append("kind = %(kind)s")
        args["kind"] = kind
    if status:
        where.append("status = %(status)s")
        args["status"] = status
    if q:
        where.append("(filename ILIKE %(q)s OR model_id ILIKE %(q)s OR note ILIKE %(q)s OR author ILIKE %(q)s "
                     "OR unit_no::text = %(qe)s)")
        args.update(q=f"%{q}%", qe=q.strip())
    w = f"WHERE {' AND '.join(where)}" if where else ""
    args.update(limit=max(1, min(limit, 200)), offset=max(0, offset))
    with db.conn() as c:
        total = c.execute(f"SELECT count(*) n FROM documents {w}", args).fetchone()["n"]
        rows = c.execute(f"SELECT {DOC_COLS} FROM documents {w} ORDER BY id DESC LIMIT %(limit)s OFFSET %(offset)s",
                         args).fetchall()
    return {"items": [_doc_out(r) for r in rows], "total": total, **store.counts()}


def _parse_date(s: str | None) -> str | None:
    if not s:
        return None
    try:
        return date.fromisoformat(s.strip()).isoformat()
    except ValueError:
        raise HTTPException(400, f"date must be YYYY-MM-DD, got {s!r}") from None


def _save_upload(f: UploadFile, kind: str) -> tuple[Path, str]:
    """Stream to disk under a size cap while hashing; content-addressed final name."""
    tmp_dir = config.UPLOADS / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp = tmp_dir / f"{os.getpid()}_{threading.get_ident()}_{time.time_ns()}"
    h, size, cap = hashlib.sha256(), 0, config.MAX_UPLOAD_MB * 1024 * 1024
    try:
        with open(tmp, "wb") as out:
            while block := f.file.read(1 << 20):
                size += len(block)
                if size > cap:
                    raise HTTPException(413, f"{f.filename}: larger than {config.MAX_UPLOAD_MB} MB")
                h.update(block)
                out.write(block)
        if size == 0:
            raise HTTPException(400, f"{f.filename}: empty file")
        sha = h.hexdigest()
        name = SAFE_NAME.sub("_", Path(f.filename or "upload").name)[-120:]
        dest = config.UPLOADS / kind / f"{sha[:12]}_{name}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            tmp.unlink()
        else:
            tmp.replace(dest)
        return dest, sha
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


@app.post("/api/documents")
def upload_documents(files: list[UploadFile] = File(...), kind: str | None = Form(None),
                     model_id: str | None = Form(None), unit_no: int | None = Form(None),
                     taken_at: str | None = Form(None), author: str | None = Form(None),
                     note: str | None = Form(None)):
    if unit_no is not None and unit_no not in store.assets():
        raise HTTPException(400, f"unit {unit_no} is not in the unit registry; add it under Units first")
    taken = _parse_date(taken_at)
    results = []
    for f in files:
        ext = Path(f.filename or "").suffix.lower()
        k = kind or ingest.KIND_BY_EXT.get(ext)
        if k not in ("manual", "photo", "call") or ingest.KIND_BY_EXT.get(ext) != k:
            results.append({"filename": f.filename, "error": f"unsupported file type {ext or '?'} for {k or 'any kind'}"})
            continue
        try:
            path, sha = _save_upload(f, k)
        except HTTPException as e:
            results.append({"filename": f.filename, "error": e.detail})
            continue
        meta = {"model_id": (model_id or "").strip().upper() or None, "unit_no": unit_no, "taken_at": taken,
                "author": (author or "").strip() or None, "note": (note or "").strip() or None}
        if k == "manual" and not meta["model_id"]:
            meta["model_id"] = Path(f.filename or "").stem.upper()
        row, created = ingest.register(path, k, Path(f.filename or path.name).name, sha=sha, **meta)
        results.append({"filename": f.filename, "created": created,
                        "document": _doc_out({c: row[c] for c in DOC_COLS.split(", ")})})
    return {"results": results}


def _get_doc(doc_id: int) -> dict:
    with db.conn() as c:
        d = c.execute(f"SELECT {DOC_COLS} FROM documents WHERE id = %s", (doc_id,)).fetchone()
    if not d:
        raise HTTPException(404, "document not found")
    return d


@app.get("/api/documents/{doc_id}")
def get_document(doc_id: int):
    return _doc_out(_get_doc(doc_id))


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: int):
    d = _get_doc(doc_id)
    if d["status"] == "processing":
        raise HTTPException(409, "document is being indexed; try again in a moment")
    with db.conn() as c:
        c.execute("DELETE FROM documents WHERE id = %s", (doc_id,))   # chunks cascade
        db.bump_version(c)
    for p in config.CROPS.glob(f"doc{doc_id}_*"):
        p.unlink(missing_ok=True)
    f = (config.ROOT / d["path"]).resolve()
    if f.is_relative_to(config.UPLOADS.resolve()):   # never delete the seeded corpus files
        f.unlink(missing_ok=True)
    return {"deleted": doc_id}


@app.post("/api/documents/{doc_id}/reindex")
def reindex_document(doc_id: int):
    _get_doc(doc_id)
    with db.conn() as c:
        c.execute("UPDATE documents SET status = 'queued', error = NULL, updated_at = now() "
                  "WHERE id = %s AND status <> 'processing'", (doc_id,))
    return _doc_out(_get_doc(doc_id))


# --------------------------------------------------------------------- assets

class AssetIn(BaseModel):
    model_id: str = Field(min_length=1, max_length=64)
    site: str = Field(default="", max_length=200)
    roof_location: str = Field(default="", max_length=200)


@app.get("/api/assets")
def list_assets():
    with db.conn() as c:
        rows = c.execute(
            "SELECT a.unit_no, a.site, a.model_id, a.roof_location, "
            "  (SELECT count(*) FROM documents d WHERE d.unit_no = a.unit_no) AS n_photos, "
            "  EXISTS (SELECT 1 FROM documents d WHERE d.kind = 'manual' AND d.model_id = a.model_id "
            "          AND d.status = 'ready') AS has_manual "
            "FROM assets a ORDER BY a.unit_no").fetchall()
    return rows


@app.put("/api/assets/{unit_no}")
def put_asset(unit_no: int, body: AssetIn):
    if unit_no < 1 or unit_no > 99999:
        raise HTTPException(400, "unit number out of range")
    out = {"unit_no": unit_no, "model_id": body.model_id.strip().upper(), "site": body.site.strip(),
           "roof_location": body.roof_location.strip()}
    with db.conn() as c:
        ingest.upsert_asset(c, unit_no, out["site"], out["model_id"], out["roof_location"])
        # photos carry the unit's model/site in their payload: re-index them so search sees the change
        c.execute("UPDATE documents SET status = 'queued', updated_at = now() "
                  "WHERE unit_no = %s AND kind = 'photo' AND status IN ('ready', 'failed')", (unit_no,))
        db.bump_version(c)
    return out


@app.delete("/api/assets/{unit_no}")
def delete_asset(unit_no: int):
    with db.conn() as c:
        n = c.execute("SELECT count(*) n FROM documents WHERE unit_no = %s", (unit_no,)).fetchone()["n"]
        if n:
            raise HTTPException(409, f"unit {unit_no} has {n} photos; delete or reassign them first")
        c.execute("DELETE FROM assets WHERE unit_no = %s", (unit_no,))
        db.bump_version(c)
    return {"deleted": unit_no}


@app.get("/api/models")
def list_models():
    return sorted(store.model_ids())


# ------------------------------------------------------------------ media

def _payload(chunk_id: str) -> dict:
    pl = store.payload(chunk_id)
    if pl is None:
        raise HTTPException(404, "unknown chunk")
    return pl


@app.get("/api/crop")
def crop(chunk_id: str):
    p = crop_path(_payload(chunk_id))
    if not p or not p.exists():
        raise HTTPException(404)
    return FileResponse(p)


@app.get("/api/clip")
def clip(chunk_id: str):
    p = audio_clip(_payload(chunk_id))
    if not p:
        raise HTTPException(404)
    return FileResponse(p, media_type="audio/mpeg")


@app.get("/file/{path:path}")
def file(path: str):
    p = (config.ROOT / path).resolve()
    if not p.is_relative_to(config.DATA.resolve()) or not p.is_file() or p.is_relative_to(config.PG_DATA.resolve()):
        raise HTTPException(404)
    return FileResponse(p)


_dist = config.ROOT / "web" / "dist"
if _dist.exists():
    app.mount("/", StaticFiles(directory=_dist, html=True), name="ui")
