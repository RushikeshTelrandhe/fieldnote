"""pgvector-backed vector store. Exact cosine search with hard pre-filters.

Spaces:  text    -> chunks.text_vec    (bge, manual text + call windows)
         image   -> chunks.image_vec   (SigLIP, figures + photos)
         caption -> chunks.caption_vec (bge over vision-model captions; baseline only)
"""
from __future__ import annotations

import numpy as np

from . import db

_COL = {"text": "text_vec", "image": "image_vec", "caption": "caption_vec"}


def search(space: str, vector: np.ndarray, limit: int, modality: str,
           models: list[str] | None = None, units: list[int] | None = None) -> list[tuple[float, dict]]:
    """Filters: modality always. With units: photos of those units OR manual pages of those
    models (the tech asked about a specific unit). With models only: that model's chunks."""
    col = _COL[space]
    where = ["modality = %(modality)s", f"{col} IS NOT NULL"]
    if models and units and modality == "image":
        where.append("(unit_no = ANY(%(units)s) OR (source = 'manual' AND model_id = ANY(%(models)s)))")
    elif models:
        where.append("model_id = ANY(%(models)s)")
    sql = (f"SELECT payload, caption, 1 - ({col} <=> %(q)s) AS score FROM chunks WHERE {' AND '.join(where)} "
           f"ORDER BY {col} <=> %(q)s LIMIT %(limit)s")
    with db.conn() as c:
        rows = c.execute(sql, {"q": np.asarray(vector, dtype=np.float32), "modality": modality,
                               "models": models or [], "units": units or [], "limit": limit}).fetchall()
    out = []
    for r in rows:
        pl = r["payload"]
        if space == "caption":   # baseline: the caption stands in for the image everywhere downstream
            pl = {**pl, "caption": r["caption"], "text": pl["text"] + "\nCaption: " + (r["caption"] or "")}
        out.append((float(r["score"]), pl))
    return out


def payload(chunk_id: str) -> dict | None:
    with db.conn() as c:
        r = c.execute("SELECT payload FROM chunks WHERE chunk_id = %s", (chunk_id,)).fetchone()
    return r["payload"] if r else None


def figures_on_pages(pages: list[tuple[str, int]]) -> list[dict]:
    if not pages:
        return []
    docs, nums = zip(*pages)
    with db.conn() as c:
        rows = c.execute(
            "SELECT payload FROM chunks WHERE modality = 'image' AND source = 'manual' "
            "AND (doc, page) IN (SELECT * FROM unnest(%s::text[], %s::int[]))", (list(docs), list(nums))).fetchall()
    return [r["payload"] for r in rows]


def model_ids() -> list[str]:
    with db.conn() as c:
        rows = c.execute("SELECT DISTINCT model_id FROM chunks WHERE model_id IS NOT NULL "
                         "UNION SELECT model_id FROM assets").fetchall()
    return [r["model_id"] for r in rows]


def assets() -> dict[int, dict]:
    with db.conn() as c:
        rows = c.execute("SELECT unit_no, site, model_id, roof_location FROM assets").fetchall()
    return {r["unit_no"]: r for r in rows}


def counts() -> dict:
    with db.conn() as c:
        mod = {r["modality"]: r["n"] for r in c.execute("SELECT modality, count(*) n FROM chunks GROUP BY 1")}
        st = {r["status"]: r["n"] for r in c.execute("SELECT status, count(*) n FROM documents GROUP BY 1")}
        kinds = {r["kind"]: r["n"] for r in c.execute("SELECT kind, count(*) n FROM documents GROUP BY 1")}
        units = c.execute("SELECT count(*) n FROM assets").fetchone()["n"]
    return {"index": mod, "documents": st, "kinds": kinds, "units": units}
