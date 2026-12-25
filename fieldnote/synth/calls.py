"""Voice the support calls with offline Windows TTS (System.Speech, two voices),
then degrade to an 8 kHz telephone band like a real recorded support line."""
from __future__ import annotations

import json
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

from .world import Call

PS_SCRIPT = r"""
param([string]$JsonPath, [string]$OutDir)
Add-Type -AssemblyName System.Speech
$calls = Get-Content -Raw -Encoding UTF8 $JsonPath | ConvertFrom-Json
foreach ($c in $calls) {
  $s = New-Object System.Speech.Synthesis.SpeechSynthesizer
  $s.SetOutputToWaveFile((Join-Path $OutDir ($c.id + ".wav")))
  foreach ($t in $c.turns) {
    $s.SelectVoice($t.voice)
    $s.Rate = [int]$t.rate
    $s.Speak([string]$t.text)
    $pb = New-Object System.Speech.Synthesis.PromptBuilder
    $pb.AppendBreak([TimeSpan]::FromMilliseconds([int]$t.pause))
    $s.Speak($pb)
  }
  $s.Dispose()
}
"""

VOICES = ["Microsoft David Desktop", "Microsoft Zira Desktop"]


def render_calls(calls: list[Call], out_dir: Path, seed: int) -> list[dict]:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required to render call audio")
    rng = random.Random(seed)
    tmp = Path(tempfile.mkdtemp(prefix="fn_tts_"))
    jobs = []
    for c in calls:
        support_voice = rng.choice(VOICES)
        tech_voice = VOICES[1 - VOICES.index(support_voice)]
        jobs.append({"id": c.call_id, "turns": [
            {"voice": support_voice if spk == "support" else tech_voice, "text": text,
             "rate": rng.choice([-1, 0, 0, 1]), "pause": rng.randint(300, 900)}
            for spk, text in c.turns]})
    (tmp / "calls.json").write_text(json.dumps(jobs), encoding="utf-8")
    (tmp / "tts.ps1").write_text(PS_SCRIPT, encoding="utf-8")
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(tmp / "tts.ps1"),
                    str(tmp / "calls.json"), str(tmp)], check=True)
    meta = []
    for c in calls:
        wav, mp3 = tmp / f"{c.call_id}.wav", out_dir / f"{c.call_id}.mp3"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-ar", "8000", "-ac", "1",
                        "-af", "highpass=f=300,lowpass=f=3400", "-b:a", "24k", str(mp3)], check=True)
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                    str(mp3)], capture_output=True, text=True).stdout.strip() or 0)
        # What the support-line system logs alongside a recording (ingested metadata).
        meta.append({"call_id": c.call_id, "file": mp3.name, "date": c.date, "caller": c.tech,
                     "case_model": c.model_id, "duration_s": round(dur, 1)})
    shutil.rmtree(tmp, ignore_errors=True)
    return meta
