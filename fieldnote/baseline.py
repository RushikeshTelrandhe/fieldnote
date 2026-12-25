"""python -m fieldnote.baseline [--workers 8]

The caption-only baseline ('a text pipeline wearing a costume'), built fairly:
  * the SAME vision model that does final synthesis writes the captions
  * the caption prompt explicitly asks for visible text, labels and key values
  * captions get the same source context string the real system reranks on
  * text and audio chunks are identical to the main index
The only difference: images are represented by caption text in the text space
(chunks.caption_vec), and synthesis sees captions instead of pixels.
Resumable: only image chunks without a caption are sent.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

import anthropic
import numpy as np

from . import config, db, encoders
from .answer import _image_b64

CAPTION_PROMPT = ("Write a detailed caption of this image for a search index used by HVAC service technicians. "
                  "Describe what it shows and transcribe any visible text, labels, numbers and key values. "
                  "Plain prose, no preamble.")


def caption_one(client: anthropic.Anthropic, path: str) -> str:
    resp = client.beta.messages.create(
        model=config.LLM_MODEL, max_tokens=1500,
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": _image_b64(path)}},
            {"type": "text", "text": CAPTION_PROMPT}]}],
        output_config={"effort": "low"},
        betas=["server-side-fallback-2026-07-01"], fallbacks="default",
    )
    if resp.stop_reason == "refusal":
        return ""
    return " ".join(b.text for b in resp.content if b.type == "text").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    with db.conn() as c:
        todo = c.execute("SELECT id, payload FROM chunks WHERE modality = 'image' AND caption IS NULL ORDER BY id").fetchall()
    print(f"captioning {len(todo)} images with {config.LLM_MODEL}")
    client = anthropic.Anthropic(max_retries=5)
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(caption_one, client, str(config.ROOT / r["payload"]["image_path"])): r for r in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            r = futs[fut]
            cap = fut.result()
            vec = encoders.embed_texts([f"{r['payload']['text']}\nCaption: {cap}"])[0]
            with db.conn() as c:
                c.execute("UPDATE chunks SET caption = %s, caption_vec = %s WHERE id = %s",
                          (cap, np.asarray(vec, dtype=np.float32), r["id"]))
            if i % 25 == 0:
                print(f"  {i}/{len(todo)}", flush=True)
    print("caption baseline ready (chunks.caption_vec)")


if __name__ == "__main__":
    main()
