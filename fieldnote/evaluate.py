"""python -m fieldnote.evaluate --mode multimodal|caption|textonly [--retrieval-only]
python -m fieldnote.evaluate --report

Scores retrieval (is the gold page/photo/call in the top-k and in what the LLM
saw?) separately from answer accuracy, and records latency per stage."""
from __future__ import annotations

import argparse
import json
import re
import time

import numpy as np

from . import config

STOP = {"the", "and", "for", "with", "from", "per", "in", "on", "of", "or", "to", "a", "an", "is"}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _numbers(s: str) -> list[float]:
    return [float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*\.?\d*", s or "")]


def grade(q: dict, out: dict) -> bool:
    g = q["grade"]
    ans = f"{out.get('answer', '')} {out.get('value', '')}"
    t = g["type"]
    if t in ("number", "number+keywords"):
        vals = _numbers(str(out.get("value", "")))
        if t == "number+keywords" or not vals:
            vals = vals + _numbers(out.get("answer", ""))
        ok = any(abs(v - g["value"]) <= g["tol"] + 1e-9 for v in vals) if t == "number+keywords" else \
            bool(vals) and abs(vals[0] - g["value"]) <= g["tol"] + 1e-9
        if t == "number+keywords":
            ok = ok and any(k in ans.lower() for k in g["any"])
        return ok
    if t == "string":
        return _norm(g["value"]) in _norm(ans)
    if t == "choice":
        return any(re.search(rf"\b{re.escape(a.lower())}\b", ans.lower()) for a in g["accept"])
    if t == "keywords":
        return any(k in ans.lower() for k in g["any"])
    if t == "text":
        words = [w for w in re.findall(r"[a-z0-9]+", g["value"].lower()) if w not in STOP and len(w) > 1]
        have = set(re.findall(r"[a-z0-9]+", ans.lower()))
        return sum(w in have for w in words) / max(1, len(words)) >= 0.75
    raise ValueError(t)


def _truth():
    from .synth.world import World
    return World.from_json((config.TRUTH / "world.json").read_text(encoding="utf-8"))


def evidence_hit(q: dict, payloads: list[dict], world) -> bool:
    for ev in q["gold_evidence"]:
        for p in payloads:
            if ev["modality"] == "pdf" and p.get("doc") == ev["doc"] and p.get("page") == ev["page"]:
                if q["requires"] != "pixels" or p["modality"] == "image":
                    return True
            elif ev["modality"] == "audio" and p.get("call_id") == ev["call"]:
                return True
            elif ev["modality"] == "photo":
                if p.get("photo_id") == ev["photo"]:
                    return True
                if ev.get("any_of_kind") and p.get("photo_id"):
                    ph = next((x for x in world.photos if x.photo_id == p["photo_id"]), None)
                    if ph and ph.kind == ev["any_of_kind"] and ph.unit_no == ev["unit"]:
                        return True
    return False


def run(mode: str, retrieval_only: bool, limit: int | None, questions: str = "questions.jsonl"):
    from . import encoders
    from .retrieve import Retriever
    world = _truth()
    qs = [json.loads(x) for x in (config.EVAL_DIR / questions).read_text(encoding="utf-8").splitlines()]
    qs = qs[:limit] if limit else qs
    r = Retriever(mode)
    encoders.warmup()
    synth_mode = "multimodal" if mode == "multimodal" else "caption"
    out_dir = config.RUNS / (mode if questions == "questions.jsonl" else f"{mode}_{questions.split('.')[0]}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for q in qs:
        t0 = time.perf_counter()
        ret = r.retrieve(q["question"])
        row = {"id": q["id"], "category": q["category"], "requires": q["requires"], "question": q["question"],
               "entities": ret.entities, **{k: round(v, 1) for k, v in ret.timings.items()},
               "recall_at_k": evidence_hit(q, [c.payload for c in ret.candidates], world),
               "recall_at_llm": evidence_hit(q, [c.payload for c in ret.for_llm()], world),
               "top": [f"{c.modality}:{c.payload['chunk_id']} ({c.score:.2f})" for c in ret.candidates[:8]]}
        if not retrieval_only:
            from .answer import synthesize
            out = synthesize(ret, synth_mode)
            row.update({"answer": out["answer"], "value": out["value"], "citations": out["citations"],
                        "llm_ms": round(out["llm_ms"]), "usage": out["usage"], "correct": grade(q, out),
                        "gold": q["grade"].get("value")})
        row["total_ms"] = round((time.perf_counter() - t0) * 1e3)
        rows.append(row)
        mark = "" if retrieval_only else ("OK " if row["correct"] else "XX ")
        print(f"{mark}{q['id']} R@k={int(row['recall_at_k'])} R@llm={int(row['recall_at_llm'])} "
              f"ret={row['retrieval_ms']:.0f}ms total={row['total_ms']}ms  {q['question'][:70]}")
    with open(out_dir / ("retrieval.jsonl" if retrieval_only else "results.jsonl"), "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(summarize({mode: rows}))


def _pct(xs, p):
    return float(np.percentile(xs, p)) if xs else float("nan")


def summarize(runs: dict[str, list[dict]]) -> str:
    lines = ["| mode | slice | n | answer acc | recall@20 | recall@LLM-set | cited page+crop |",
             "|---|---|---|---|---|---|---|"]
    for mode, rows in runs.items():
        for name, sel in [("visual (pixels-only, 15)", lambda r: r["requires"] == "pixels"),
                          ("text (15)", lambda r: r["category"] == "text"),
                          ("audio (10)", lambda r: r["category"] == "audio"),
                          ("all (40)", lambda r: True)]:
            rs = [r for r in rows if sel(r)]
            if not rs:
                continue
            acc = (f"{sum(r['correct'] for r in rs)}/{len(rs)} ({100 * np.mean([r['correct'] for r in rs]):.0f}%)"
                   if "correct" in rs[0] else "-")
            cited = (f"{sum(_cited_ok(r) for r in rs)}/{len(rs)}" if "citations" in rs[0] else "-")
            lines.append(f"| {mode} | {name} | {len(rs)} | {acc} | {np.mean([r['recall_at_k'] for r in rs]):.0%} | "
                         f"{np.mean([r['recall_at_llm'] for r in rs]):.0%} | {cited} |")
    lines += ["", "| mode | retrieval p50 | retrieval p95 | LLM p50 | LLM p95 | end-to-end p50 | end-to-end p95 |",
              "|---|---|---|---|---|---|---|"]
    for mode, rows in runs.items():
        ret = [r["retrieval_ms"] for r in rows]
        llm = [r["llm_ms"] for r in rows if "llm_ms" in r]
        tot = [r["total_ms"] for r in rows]
        f = lambda xs, p: f"{_pct(xs, p) / 1000:.2f}s" if xs else "-"  # noqa: E731
        lines.append(f"| {mode} | {f(ret, 50)} | {f(ret, 95)} | {f(llm, 50)} | {f(llm, 95)} | {f(tot, 50)} | {f(tot, 95)} |")
    return "\n".join(lines)


def _cited_ok(r: dict) -> bool:
    """Ship gate: every answer carries a citation with page number + cropped image
    (photos: crop = the photo; calls: timestamped clip stands in for the page)."""
    cs = r.get("citations") or []
    return bool(cs) and any((c.get("page") and c.get("crop")) or (c.get("source") == "photo" and c.get("crop"))
                            or (c.get("source") == "call" and c.get("clip")) for c in cs)


def report():
    runs = {}
    for mode in ("multimodal", "caption", "textonly"):
        for fn in ("results.jsonl", "retrieval.jsonl"):
            p = config.RUNS / mode / fn
            if p.exists():
                runs[mode] = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
                break
    md = summarize(runs)
    (config.RUNS / "report.md").write_text(md + "\n", encoding="utf-8")
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="multimodal", choices=["multimodal", "caption", "textonly"])
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--questions", default="questions.jsonl", help="file in data/eval/")
    a = ap.parse_args()
    if a.report:
        report()
    else:
        run(a.mode, a.retrieval_only, a.limit, a.questions)


if __name__ == "__main__":
    main()
