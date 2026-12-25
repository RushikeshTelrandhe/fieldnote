"""Final synthesis with a vision-capable Claude model.

Evidence is passed as it was retrieved: figure crops and photos as *pixels*,
prose and call transcripts as text. The model reads values straight off the
chart; nothing upstream summarised the image. In caption mode (the baseline)
the same function receives caption text instead of pixels.
"""
from __future__ import annotations

import base64
import functools
import io
import json
import time

import anthropic
from PIL import Image

from . import config
from .citations import citation, locator
from .retrieve import Candidate, Retrieval

SYSTEM = """You are Fieldnote, the service-knowledge assistant for a commercial HVAC contractor. \
A technician, often standing on a roof, asks a question. You are given numbered evidence retrieved from \
equipment manuals (text and figure images), job-site photos uploaded by techs, and support-call transcripts.

Rules:
- Answer only from the evidence. If the evidence does not contain the answer, say so and set answerable=false.
- Read values directly off charts, tables, gauges and nameplates in the images. For a chart, find the x value, \
follow the correct curve, and read y against the gridlines; interpolate between gridlines. State the value you read.
- The asset registry maps unit numbers to models; evidence headers tell you which model/unit each item belongs to. \
Ignore evidence for other models or units.
- Be brief: the tech is on a roof. 1-3 sentences, lead with the number or the fix.
- Put the single key numeric answer (if any) in `value` as a plain number string, else "".
- Cite every evidence item you relied on by its id (E1, E2, ...), with what you read from it in `detail`."""

SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "value": {"type": "string"},
        "unit": {"type": "string"},
        "answerable": {"type": "boolean"},
        "citations": {"type": "array", "items": {
            "type": "object",
            "properties": {"evidence": {"type": "string"}, "detail": {"type": "string"}},
            "required": ["evidence", "detail"], "additionalProperties": False}},
    },
    "required": ["answer", "value", "unit", "answerable", "citations"],
    "additionalProperties": False,
}


@functools.lru_cache(maxsize=1)
def _client() -> anthropic.Anthropic:
    return anthropic.Anthropic(timeout=60.0, max_retries=2)


@functools.lru_cache(maxsize=4096)
def _image_b64(path: str, max_side: int = 1100) -> str:
    im = Image.open(path).convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return base64.standard_b64encode(buf.getvalue()).decode()


def _evidence_blocks(items: list[Candidate], mode: str) -> list[dict]:
    blocks: list[dict] = []
    for i, c in enumerate(items, start=1):
        pl = c.payload
        head = f"[E{i}] {c.modality.upper()} | {locator(pl)}"
        if c.modality == "image" and mode == "multimodal":
            blocks.append({"type": "text", "text": f"{head}\nSource context: {pl['text']}"})
            blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                       "data": _image_b64(str(config.ROOT / pl["image_path"]))}})
        else:  # text, audio transcript, or (caption mode) the caption standing in for the image
            blocks.append({"type": "text", "text": f"{head}\n{pl['text']}"})
    return blocks


def synthesize(r: Retrieval, mode: str = "multimodal", n: int = config.N_TO_LLM) -> dict:
    items = r.for_llm(n)
    content = _evidence_blocks(items, mode) + [{"type": "text", "text": f"Technician's question: {r.query}"}]
    t0 = time.perf_counter()
    try:
        resp = _client().beta.messages.create(
            model=config.LLM_MODEL,
            max_tokens=4000,
            system=SYSTEM,
            messages=[{"role": "user", "content": content}],
            output_config={"effort": config.LLM_EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except anthropic.AuthenticationError as e:
        raise SystemExit("Claude API credentials missing/invalid: export ANTHROPIC_API_KEY") from e
    llm_ms = (time.perf_counter() - t0) * 1e3

    if resp.stop_reason == "refusal":
        out = {"answer": "The model declined to answer.", "value": "", "unit": "", "answerable": False, "citations": []}
    else:
        text = next((b.text for b in resp.content if b.type == "text"), "{}")
        try:
            out = json.loads(text)
        except json.JSONDecodeError:
            out = {"answer": text, "value": "", "unit": "", "answerable": True, "citations": []}

    by_id = {f"E{i}": c.payload for i, c in enumerate(items, start=1)}
    cites = [citation(ci["evidence"], by_id[ci["evidence"]], ci.get("detail", ""))
             for ci in out.get("citations", []) if ci.get("evidence") in by_id]
    return {
        "answer": out.get("answer", ""), "value": out.get("value", ""), "unit": out.get("unit", ""),
        "answerable": out.get("answerable", True), "citations": cites,
        "evidence_sent": [locator(c.payload) for c in items],
        "llm_ms": llm_ms, "model": resp.model,
        "usage": {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens},
    }
