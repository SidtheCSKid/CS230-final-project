"""Sanity-check the environment: torch/torchaudio versions, accelerator, audio I/O, ffmpeg.

Run: uv run python scripts/env_check.py
"""

import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torchaudio

from ume.utils import audio


def main() -> int:
    ok = True
    print(f"python      {sys.version.split()[0]}")
    print(f"torch       {torch.__version__}")
    print(f"torchaudio  {torchaudio.__version__}")

    if torch.cuda.is_available():
        device = "cuda"
        print(f"device      cuda ({torch.cuda.get_device_name(0)})")
    elif torch.backends.mps.is_available():
        device = "mps"
        print("device      mps")
    else:
        device = "cpu"
        print("device      cpu (no accelerator found)")

    x = torch.randn(256, 256, device=device)
    y = (x @ x.T).sum().item()
    print(f"matmul      ok on {device} ({y:.1f})")

    sr = 48000
    t = torch.arange(sr) / sr
    wav = (0.5 * torch.sin(2 * math.pi * 440 * t)).unsqueeze(0)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "sine.wav"
        audio.save(path, wav, sr)
        loaded, _ = audio.load(path, sr=16000)
        print(f"soundfile   ok (48k -> 16k, {loaded.shape[-1]} samples)")

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            print("ffmpeg      MISSING (needed for codec/effects degradations)")
            ok = False
        else:
            out = Path(d) / "sine.mp3"
            r = subprocess.run(
                [ffmpeg, "-loglevel", "error", "-y", "-i", str(path),
                 "-af", "acrusher=bits=8", "-b:a", "16k", str(out)],
                capture_output=True, text=True,
            )
            if r.returncode == 0 and out.exists():
                back, back_sr = audio.load(out)
                print(f"ffmpeg      ok (acrusher + mp3 16k round-trip, {back_sr} Hz)")
            else:
                print(f"ffmpeg      FAILED: {r.stderr.strip()}")
                ok = False

    print("all checks passed" if ok else "some checks failed")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
