"""python -m fieldnote.synth.generate [--scale small|default|full]

Writes the contractor's corpus to data/corpus (ingested) and ground truth +
eval set to data/truth and data/eval (never ingested)."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor

import pymupdf as fitz

from .. import config
from .evalset import build_eval
from .world import World, build_world

SCALES = {
    "small": dict(n_models=12, n_units=40, n_photos=150, n_calls=12),
    "default": dict(n_models=40, n_units=40, n_photos=600, n_calls=24),
    "full": dict(n_models=300, n_units=40, n_photos=4000, n_calls=60),   # the brief's real-world size
}


def _photo_job(args):
    from .photos import render_photo
    p, u, m, seed = args
    render_photo(p, u, m, config.PHOTOS, seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="default", choices=SCALES)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--skip-audio", action="store_true")
    ap.add_argument("--eval-only", action="store_true", help="rebuild the eval set from existing world.json")
    a = ap.parse_args()
    if a.eval_only:
        w = World.from_json((config.TRUTH / "world.json").read_text(encoding="utf-8"))
        write_eval(w)
        write_eval(w, seed=99, name="questions_heldout.jsonl")   # never looked at while tuning
        return

    if config.CORPUS.exists():
        shutil.rmtree(config.CORPUS)
    for d in (config.MANUALS, config.PHOTOS, config.CALLS, config.TRUTH, config.EVAL_DIR):
        d.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    w = build_world(seed=a.seed, **SCALES[a.scale])

    from .manuals import render_manual
    for i, m in enumerate(w.models):
        render_manual(m, config.MANUALS, seed=a.seed * 1000 + i)
    print(f"manuals: {len(w.models)} in {time.time() - t0:.0f}s")

    t1 = time.time()
    jobs = [(p, w.unit(p.unit_no), w.model(w.unit(p.unit_no).model_id), a.seed * 100000 + i)
            for i, p in enumerate(w.photos)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        list(ex.map(_photo_job, jobs, chunksize=8))
    # Field-app export: what the tech typed, not what's in the picture.
    with open(config.PHOTOS / "photos.jsonl", "w", encoding="utf-8") as f:
        for p in w.photos:
            u = w.unit(p.unit_no)
            f.write(json.dumps({"photo_id": p.photo_id, "file": f"{p.photo_id}.jpg", "unit_no": p.unit_no,
                                "site": u.site, "taken_at": p.taken_at, "uploaded_by": p.uploaded_by,
                                "note": p.note}) + "\n")
    print(f"photos: {len(w.photos)} in {time.time() - t1:.0f}s")

    with open(config.ASSETS_CSV, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["unit_no", "site", "model_id", "roof_location"])
        for u in w.units:
            wr.writerow([u.unit_no, u.site, u.model_id, u.roof_location])

    if not a.skip_audio:
        t2 = time.time()
        from .calls import render_calls
        meta = render_calls(w.calls, config.CALLS, seed=a.seed)
        with open(config.CALLS / "calls.jsonl", "w", encoding="utf-8") as f:
            for row in meta:
                f.write(json.dumps(row) + "\n")
        print(f"calls: {len(meta)} in {time.time() - t2:.0f}s, {sum(r['duration_s'] for r in meta) / 60:.1f} min audio")

    (config.TRUTH / "world.json").write_text(w.to_json(), encoding="utf-8")
    write_eval(w)
    write_eval(w, seed=99, name="questions_heldout.jsonl")
    print(f"total {time.time() - t0:.0f}s")


def write_eval(w: World, seed: int = 11, name: str = "questions.jsonl"):
    qs = build_eval(w, seed=seed)
    for q in qs:  # resolve text-evidence pages by searching the rendered PDF (whitespace-normalised)
        for ev in q["gold_evidence"]:
            if ev.get("find"):
                with fitz.open(config.MANUALS / ev["doc"]) as doc:
                    ev["page"] = next(i + 1 for i, pg in enumerate(doc)
                                      if ev["find"] in " ".join(pg.get_text().split()))
    with open(config.EVAL_DIR / name, "w", encoding="utf-8") as f:
        for q in qs:
            f.write(json.dumps(q) + "\n")
    print(f"eval: {len(qs)} questions -> {config.EVAL_DIR / name}")


if __name__ == "__main__":
    main()
