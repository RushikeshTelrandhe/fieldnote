"""One encoder per modality. Lazy singletons so the API process pays load cost once.

  text  -> bge-small (384-d)           manuals' text layer, call transcripts
  image -> SigLIP image tower (768-d)  figure crops + job-site photos, raw pixels
  query -> both towers                 bge for text/audio, SigLIP text tower for images
  audio -> faster-whisper              speech -> timestamped segments (then text encoder)
  rerank-> MiniLM cross-encoder        (query, candidate) joint scoring
"""
from __future__ import annotations

import functools
import threading

import numpy as np

from . import config

_lock = threading.Lock()
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _torch():
    import torch
    torch.set_num_threads(config.TORCH_THREADS)
    return torch


@functools.lru_cache(maxsize=1)
def _bge():
    _torch()
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.TEXT_MODEL, device="cpu")


@functools.lru_cache(maxsize=1)
def _siglip():
    _torch()
    from transformers import AutoModel, AutoProcessor
    model = AutoModel.from_pretrained(config.IMAGE_MODEL).eval()
    proc = AutoProcessor.from_pretrained(config.IMAGE_MODEL)
    return model, proc


@functools.lru_cache(maxsize=1)
def _cross():
    _torch()
    import torch
    from sentence_transformers import CrossEncoder
    ce = CrossEncoder(config.RERANK_MODEL, device="cpu", max_length=config.RERANK_MAX_TOKENS)
    # int8 dynamic quantisation: rank correlation 0.988 vs fp32 on our candidates, top-1 unchanged
    torch.quantization.quantize_dynamic(ce, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
    return ce


@functools.lru_cache(maxsize=1)
def _whisper():
    from faster_whisper import WhisperModel
    return WhisperModel(config.WHISPER_MODEL, device="cpu", compute_type="int8", cpu_threads=config.TORCH_THREADS)


def text_dim() -> int:
    return _bge().get_sentence_embedding_dimension()


def image_dim() -> int:
    return _siglip()[0].config.vision_config.hidden_size


def embed_texts(texts: list[str], batch_size: int = 32) -> np.ndarray:
    return _bge().encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=len(texts) > 200)


def embed_query_text(q: str) -> np.ndarray:
    with _lock:
        return _bge().encode([BGE_QUERY_PREFIX + q], normalize_embeddings=True)[0]


def embed_images(images, batch_size: int = 16) -> np.ndarray:
    """images: list of PIL images. Returns L2-normalised SigLIP image embeddings."""
    torch = _torch()
    model, proc = _siglip()
    out = []
    for i in range(0, len(images), batch_size):
        batch = [im.convert("RGB") for im in images[i:i + batch_size]]
        with torch.inference_mode():
            px = proc(images=batch, return_tensors="pt")
            f = model.get_image_features(**px)
            f = getattr(f, "pooler_output", f)
        out.append(torch.nn.functional.normalize(f, dim=-1).numpy())
    return np.concatenate(out) if out else np.zeros((0, image_dim()), dtype=np.float32)


def embed_query_for_images(q: str) -> np.ndarray:
    torch = _torch()
    model, proc = _siglip()
    with _lock, torch.inference_mode():
        t = proc(text=[q], padding="max_length", truncation=True, max_length=64, return_tensors="pt")
        f = model.get_text_features(input_ids=t["input_ids"])
        f = getattr(f, "pooler_output", f)
        return torch.nn.functional.normalize(f, dim=-1).numpy()[0]


def rerank(query: str, docs: list[str]) -> np.ndarray:
    if not docs:
        return np.zeros(0)
    with _lock:
        return np.asarray(_cross().predict([(query, d) for d in docs], batch_size=64, show_progress_bar=False))


def _decode_16k(path: str) -> np.ndarray:
    """Decode any audio to 16 kHz mono float32 with ffmpeg (sidesteps PyAV version drift)."""
    import subprocess
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def transcribe(path: str) -> list[dict]:
    segs, _info = _whisper().transcribe(_decode_16k(path), beam_size=5, language="en", vad_filter=True,
                                        condition_on_previous_text=False)
    return [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segs]


def warmup():
    embed_query_text("warmup")
    embed_query_for_images("warmup")
    rerank("warmup", ["warmup"])
