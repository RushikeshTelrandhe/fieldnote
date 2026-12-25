"""python -m fieldnote.ask "why does unit 7 keep tripping on high pressure?" [--retrieval-only] [--mode ...]"""
from __future__ import annotations

import argparse
import json

from . import encoders
from .retrieve import Retriever


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--mode", default="multimodal", choices=["multimodal", "caption", "textonly"])
    ap.add_argument("--retrieval-only", action="store_true")
    a = ap.parse_args()
    r = Retriever(a.mode)
    encoders.warmup()
    ret = r.retrieve(a.question)
    print(f"entities: {ret.entities}   timings: { {k: round(v) for k, v in ret.timings.items()} }")
    for i, c in enumerate(ret.candidates, 1):
        flag = "*" if c in ret.for_llm() else " "
        print(f"{flag}{i:2d} {c.score:6.2f} ce={c.ce:6.2f} fs={c.fs_norm:.2f} {c.modality:5s} {c.via:9s} {c.payload['text'][:90]}")
    if not a.retrieval_only:
        from .answer import synthesize
        out = synthesize(ret, "multimodal" if a.mode == "multimodal" else "caption")
        print("\n" + out["answer"])
        print(json.dumps(out["citations"], indent=1))
        print(f"llm {out['llm_ms']:.0f} ms, {out['usage']}")


if __name__ == "__main__":
    main()
