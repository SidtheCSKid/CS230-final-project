"""Run a trained checkpoint on audio files (e.g. real dev clips) for listening.

    uv run python scripts/enhance.py --run r2_m_v1 --step 12000 [--ema] \
        --in-dir data/real_eval/real_iphone_v1/dev --out runs/listen/r2_m_v1_12000_ema

Reads runs/train/<run>/config.yaml (model + sample rate), loads ckpt/step_<step>[_ema].pt (pulled
from S3 if missing), resamples each input to the model rate (mono, first channel), reflect-pads to
the model's length multiple (train.py pad_tail; zero-padding distorts the tail), and writes
<name>_input.wav and <name>_output.wav at the model rate. Whole clips in one pass (CPU is fine for
~10 s clips).
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
from pathlib import Path

import torch
import yaml

from ume.models.hifipp import HiFiPlusPlus
from ume.utils.audio import load, save

REPO = Path(__file__).resolve().parents[1]
# S3 bucket for run folders: $UME_BUCKET, else `bucket` in configs/aws.yaml.
BUCKET = os.environ.get("UME_BUCKET") or yaml.safe_load(
    (REPO / "configs/aws.yaml").read_text())["bucket"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--ema", action="store_true")
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--glob", default="*.flac")
    a = ap.parse_args()

    run = REPO / "runs/train" / a.run
    name = f"step_{a.step:06d}{'_ema' if a.ema else ''}.pt"
    for rel in ("config.yaml", f"ckpt/{name}"):
        if not (run / rel).exists():
            (run / rel).parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["aws", "s3", "cp", f"{BUCKET}/runs/train/{a.run}/{rel}", str(run / rel),
                            "--region", "us-east-2", "--only-show-errors"], check=True)  # fmt: skip
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    sr = cfg["data"]["model_sr"]
    model = HiFiPlusPlus(sr=sr, **cfg["model"]).eval()
    model.load_state_dict(torch.load(run / "ckpt" / name, map_location="cpu"))
    spec = importlib.util.spec_from_file_location("train_mod", REPO / "scripts/train.py")
    tm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tm)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.in_dir).glob(a.glob))
    with torch.no_grad():
        for f in files:
            y = load(f, sr=sr)[0][:1]  # [1, T] at sr
            t = y.shape[-1]
            o = model(tm.pad_tail(y, t + (-t) % model.crop_multiple, "reflect")[None])[0, :, :t]
            save(out / f"{f.stem}_input.wav", y, sr)
            save(out / f"{f.stem}_output.wav", o, sr)
    print(f"{len(files)} files → {out}")


if __name__ == "__main__":
    main()
