"""Late-fusion retrieval.

  query ─┬─ bge query vec ──┬─ search text space, modality=text   (manual prose)
         │                  └─ search text space, modality=audio  (call windows)
         └─ SigLIP text vec ─── search image space, modality=image (figures + photos)
                    │
     merge  ->  page-neighbour expansion (figures on the page of a strong text hit)
            ->  cross-encoder rerank over the merged set
            ->  top-k (k=20) with per-modality score calibration

Each modality is embedded in its own space and searched independently; scores
from different spaces are never compared raw. They are fused only after a
shared reranker has looked at (query, candidate) pairs.

Modes (for the ablation table):
  multimodal : the system
  caption    : the trap - images replaced by vision-model captions in the text space
  textonly   : no images at all (proves the visual questions need pixels)
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from . import config, db, encoders, store

UNIT_RE = re.compile(r"\bunit\s*(?:#|no\.?|number)?\s*(\d{1,3})\b", re.I)
DATE_RE = re.compile(r"\b(20\d\d-\d\d-\d\d)\b")
IMG_STOP = set("what whats what's which who how many much does do did is are was were the a an of on in at for "
               "from with per to by it its this that there should be can could would will give gives get i we "
               "us our me my you your and or as about tell".split())
FS_WEIGHT = 2.0         # weight of the calibrated first-stage score next to the cross-encoder logit
NEIGHBOUR_TOP = 5       # expand figures on the pages of the top-N text hits


@dataclass
class Candidate:
    payload: dict
    modality: str
    first_stage: float                 # raw cosine in its own space
    fs_norm: float = 0.0               # min-max within modality (comparable across spaces)
    ce: float = 0.0
    score: float = 0.0
    via: str = "search"                # search | neighbour

    @property
    def key(self) -> str:
        return self.payload["chunk_id"]


@dataclass
class Retrieval:
    query: str
    entities: dict
    candidates: list[Candidate]
    timings: dict = field(default_factory=dict)

    def for_llm(self, n: int = config.N_TO_LLM) -> list[Candidate]:
        """Top-n, but never starve the image modality: a question about a chart
        is often best matched in prose by the paragraph *next to* the chart."""
        top = self.candidates[:n]
        if not any(c.modality == "image" for c in top):
            best_img = next((c for c in self.candidates[n:] if c.modality == "image"), None)
            if best_img is not None:
                top = top[:-1] + [best_img]
        return top


class Retriever:
    def __init__(self, mode: str = "multimodal"):
        assert mode in ("multimodal", "caption", "textonly")
        self.mode = mode
        self.pool = ThreadPoolExecutor(max_workers=4)
        self._version = -1
        self._refresh()

    def _refresh(self):
        """Asset registry + known model ids change as users add data; reload when the
        index version (bumped by every ingest/delete/asset edit) moves."""
        v = db.index_version()
        if v != self._version:
            self.assets = store.assets()
            self.model_ids = sorted(store.model_ids(), key=len, reverse=True)
            self._version = v

    # -------------------------------------------------------------- query parse
    def parse(self, q: str) -> dict:
        units = sorted({int(u) for u in UNIT_RE.findall(q) if int(u) in self.assets})
        models_ = {self.assets[u]["model_id"] for u in units}
        qn = q.upper()
        models_ |= {m for m in self.model_ids if m.upper() in qn}
        return {"units": units, "models": sorted(models_), "dates": DATE_RE.findall(q)}

    def _search(self, space: str, vec, modality: str, ent: dict):
        return store.search(space, vec, config.K_PER_MODALITY, modality,
                            models=ent["models"] or None, units=ent["units"] or None)

    def image_query(self, q: str, ent: dict) -> str:
        """SigLIP's text tower was trained on captions, not questions: 'What's the serial number
        of unit 13?' lands near nothing, 'an image of serial number' lands on nameplates.
        Generic rewrite -- drop wh-words/fillers and resolved entities, frame as a caption."""
        out = DATE_RE.sub(" ", UNIT_RE.sub(" ", q))
        for m in ent["models"]:
            out = re.sub(re.escape(m), " ", out, flags=re.I)
        words = [w for w in re.findall(r"[A-Za-z][A-Za-z.'-]*", out) if w.lower().strip(".") not in IMG_STOP]
        return "an image of " + " ".join(words).lower()

    def rerank_query(self, q: str, ent: dict) -> str:
        """Entity mentions already became hard filters, so inside the candidate set they carry
        no information -- but they make a lexical cross-encoder favour any string that repeats
        "unit 27". Rerank on the residual intent; dates stay (they discriminate photos)."""
        if not ent["models"]:
            return q
        out = UNIT_RE.sub("", q)
        for m in ent["models"]:
            out = re.sub(re.escape(m), "", out, flags=re.I)
        return " ".join(out.replace(" the ,", ",").split())

    # ----------------------------------------------------------------- retrieve
    def retrieve(self, q: str, k: int = config.K_FINAL) -> Retrieval:
        t0 = time.perf_counter()
        self._refresh()
        ent = self.parse(q)
        f_text = self.pool.submit(encoders.embed_query_text, q)
        f_img = self.pool.submit(encoders.embed_query_for_images, self.image_query(q, ent)) if self.mode == "multimodal" else None
        qv = f_text.result()
        iv = f_img.result() if f_img else None
        t1 = time.perf_counter()

        jobs = {"text": self.pool.submit(self._search, "text", qv, "text", ent),
                "audio": self.pool.submit(self._search, "text", qv, "audio", ent)}
        if self.mode == "multimodal":
            jobs["image"] = self.pool.submit(self._search, "image", iv, "image", ent)
        elif self.mode == "caption":   # captions embedded in the text space: the trap
            jobs["image"] = self.pool.submit(self._search, "caption", qv, "image", ent)
        hits = {m: j.result() for m, j in jobs.items()}
        t2 = time.perf_counter()

        cands: dict[str, Candidate] = {}
        for m, rows in hits.items():
            if not rows:
                continue
            s = np.array([r[0] for r in rows])
            lo, hi = s.min(), s.max()
            for score, pl in rows:
                c = Candidate(pl, m, float(score), float((score - lo) / (hi - lo)) if hi > lo else 1.0)
                cands.setdefault(c.key, c)
        if self.mode == "multimodal":   # cross-modal hop: text hit on page p pulls in the figure on page p
            top_text = sorted((c for c in cands.values() if c.modality == "text"), key=lambda c: -c.first_stage)[:NEIGHBOUR_TOP]
            norm = {(c.payload["doc"], c.payload["page"]): c.fs_norm for c in reversed(top_text)}
            for fig in store.figures_on_pages(list(norm)):
                if fig["chunk_id"] not in cands:
                    cands[fig["chunk_id"]] = Candidate(fig, "image", 0.0, norm[(fig["doc"], fig["page"])], via="neighbour")

        cl = list(cands.values())
        ce = encoders.rerank(self.rerank_query(q, ent), [c.payload["text"] for c in cl])
        for c, s in zip(cl, ce):
            c.ce = float(s)
            c.score = c.ce + FS_WEIGHT * c.fs_norm
        cl.sort(key=lambda c: -c.score)
        t3 = time.perf_counter()
        return Retrieval(q, ent, cl[:k], {"embed_ms": (t1 - t0) * 1e3, "search_ms": (t2 - t1) * 1e3,
                                          "rerank_ms": (t3 - t2) * 1e3, "retrieval_ms": (t3 - t0) * 1e3,
                                          "n_merged": len(cl)})
