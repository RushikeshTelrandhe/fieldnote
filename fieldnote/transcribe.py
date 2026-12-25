"""python -m fieldnote.transcribe <audio> <out.json>

Runs Whisper in its own short-lived process. The API server already holds SigLIP,
bge and the cross-encoder; loading Whisper into it as well on an 8 GB machine
fails with bad_alloc. A child process loads only Whisper and hands all of its
memory back when it exits."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main():
    audio, out = sys.argv[1], Path(sys.argv[2])
    from .encoders import transcribe
    segs = transcribe(audio)
    tmp = out.with_suffix(".part")
    tmp.write_text(json.dumps(segs, indent=1), encoding="utf-8")
    tmp.replace(out)


if __name__ == "__main__":
    main()
