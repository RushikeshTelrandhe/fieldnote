"""Turn an evidence payload into something a tech can verify on a phone:
page number + cropped image of exactly the region used (figure, photo, or the
paragraph's bounding box rendered from the PDF), or a timestamped audio clip."""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import pymupdf

from . import config

TEXT_CROPS = config.INDEX / "textcrops"
CLIPS = config.INDEX / "clips"


def crop_path(pl: dict) -> Path | None:
    if pl.get("image_path"):
        return config.ROOT / pl["image_path"]
    if pl.get("source") == "manual" and pl.get("bbox"):
        TEXT_CROPS.mkdir(parents=True, exist_ok=True)
        out = TEXT_CROPS / (hashlib.sha1(pl["chunk_id"].encode()).hexdigest()[:16] + ".png")
        if not out.exists():
            with pymupdf.open(config.MANUALS / pl["doc"]) as doc:
                page = doc[pl["page"] - 1]
                x0, y0, x1, y1 = pl["bbox"]
                r = pymupdf.Rect(x0 - 8, y0 - 8, x1 + 8, y1 + 8) & page.rect
                page.get_pixmap(clip=r, dpi=150).save(out)
        return out
    return None


def audio_clip(pl: dict, pad: float = 2.0) -> Path | None:
    if pl.get("source") != "call":
        return None
    CLIPS.mkdir(parents=True, exist_ok=True)
    out = CLIPS / f"{pl['call_id']}_{int(pl['start'])}_{int(pl['end'])}.mp3"
    if not out.exists():
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(max(0, pl["start"] - pad)),
                        "-to", str(pl["end"] + pad), "-i", str(config.CALLS / pl["file"]), "-c", "copy", str(out)],
                       check=False)
    return out if out.exists() else None


def locator(pl: dict) -> str:
    if pl.get("source") == "manual":
        what = pl.get("label") or pl.get("section") or "text"
        return f"{pl['doc']} p.{pl['page']} ({what})"
    if pl.get("source") == "photo":
        return f"photo {pl['photo_id']} - unit {pl['unit_no']}, {pl['taken_at']}, {pl['uploaded_by']}"
    if pl.get("source") == "call":
        m, s = divmod(int(pl["start"]), 60)
        m2, s2 = divmod(int(pl["end"]), 60)
        return f"call {pl['call_id']} ({pl['date']}) {m}:{s:02d}-{m2}:{s2:02d}"
    return pl.get("chunk_id", "?")


def citation(eid: str, pl: dict, detail: str = "") -> dict:
    cp = crop_path(pl)
    clip = audio_clip(pl)
    return {
        "evidence": eid, "modality": pl.get("modality"), "source": pl.get("source"), "locator": locator(pl),
        "doc": pl.get("doc"), "page": pl.get("page"), "photo_id": pl.get("photo_id"),
        "call_id": pl.get("call_id"), "start": pl.get("start"), "end": pl.get("end"),
        "crop": cp.relative_to(config.ROOT).as_posix() if cp else None,
        "clip": clip.relative_to(config.ROOT).as_posix() if clip else None,
        "detail": detail,
    }
