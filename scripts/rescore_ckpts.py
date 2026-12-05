"""Re-score saved checkpoints on train-dev with the fixed eval padding (reflect, see train.py
pad_tail).

Why: runs before 2026-11-21 (A, B, round 1) scored eval clips zero-padded to the model's length
multiple, which distorts the last ~2-3 s of each output (runs/diag/diagnose_v1 task 6). This
recomputes eval loss_full (MR-STFT L1), LSD (loudness-matched) and win rate per checkpoint with the
same clips, cached by scripts/diagnose_ckpts.py (runs/diag/diagnose_v1/cache/<set>.pt).

  uv run python scripts/rescore_ckpts.py --run train_s1_aws_v1 --steps 1000,2000,4000 [--ema]
  (pulls missing checkpoints from S3; appends to runs/diag/rescore/<run>.csv; skips done rows)
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
# S3 bucket for run folders: $UME_BUCKET, else `bucket` in configs/aws.yaml.
BUCKET = os.environ.get("UME_BUCKET") or yaml.safe_load(
    (REPO / "configs/aws.yaml").read_text())["bucket"]
COLS = ["step", "weights", "pad", "set", "loss_full", "lsd_output", "lsd_input", "win_rate", "n"]


def ckpt_path(run: str, step: int, ema: bool) -> Path:
    name = f"step_{step:06d}{'_ema' if ema else ''}.pt"
    p = REPO / "runs/train" / run / "ckpt" / name
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["aws", "s3", "cp", f"{BUCKET}/runs/train/{run}/ckpt/{name}", str(p),
                        "--region", "us-east-2", "--only-show-errors"], check=True)  # fmt: skip
    return p


def job(a: tuple) -> dict:
    run, step, ema, set_name, pad, idx = a
    torch.set_num_threads(1)
    from ume.eval.snapshots import lsd_at
    from ume.losses.stft import MultiResSTFTL1
    from ume.models.hifipp import HiFiPlusPlus

    sys_path = REPO / "scripts"
    import importlib.util

    spec = importlib.util.spec_from_file_location("train_mod", sys_path / "train.py")
    tm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tm)

    cfg = yaml.safe_load((REPO / "runs/train" / run / "config.yaml").read_text())
    ev, sr = cfg["eval"], cfg["data"]["model_sr"]
    S = torch.load(REPO / f"runs/diag/diagnose_v1/cache/{set_name}.pt", weights_only=False)
    model = HiFiPlusPlus(sr=sr, **cfg["model"]).eval()
    model.load_state_dict(torch.load(ckpt_path(run, step, ema), map_location="cpu"))
    loss_fn = MultiResSTFTL1(cfg["loss"]["n_ffts"], cfg["loss"]["hop_divisor"])
    mult = model.crop_multiple
    out = []
    with torch.no_grad():
        for i in idx:
            y, x = S["y"][i], S["x"][i]
            t = y.shape[-1]
            o = model(tm.pad_tail(y, t + (-t) % mult, pad)[None])[..., :t]
            loss = loss_fn(o, x[None]).item()
            lsd = lsd_at(o[0, 0].numpy(), x[0].numpy(), sr, ev)
            out.append((loss, lsd, S["lsd_in"][i], i))
    return {"key": (run, step, ema, set_name, pad), "rows": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--steps", required=True, help="comma-separated")
    ap.add_argument("--ema", action="store_true", help="also score step_N_ema.pt")
    ap.add_argument("--set", default="train_dev", help="cache name (train_dev | train_k0)")
    ap.add_argument("--pad", default="reflect")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="re-score rows already in the CSV")
    a = ap.parse_args()

    out = REPO / "runs/diag/rescore" / f"{a.run}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["step"], r["weights"], r["pad"], r["set"]) for r in csv.DictReader(open(out))}
    n = len(torch.load(REPO / f"runs/diag/diagnose_v1/cache/{a.set}.pt", weights_only=False)["y"])
    shards = [list(range(k, n, a.workers)) for k in range(a.workers)]
    keys = [(int(s), e) for s in a.steps.split(",") for e in ([False, True] if a.ema else [False])]
    if not a.force:
        keys = [k for k in keys if (str(k[0]), "ema" if k[1] else "raw", a.pad, a.set) not in done]
    cfg_p = REPO / "runs/train" / a.run / "config.yaml"
    if not cfg_p.exists():
        cfg_p.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["aws", "s3", "cp", f"{BUCKET}/runs/train/{a.run}/config.yaml", str(cfg_p),
                        "--region", "us-east-2", "--only-show-errors"], check=True)  # fmt: skip
    for step, ema in keys:
        ckpt_path(a.run, step, ema)  # download once, before the pool
        with ProcessPoolExecutor(a.workers) as ex:
            parts = list(ex.map(job, [(a.run, step, ema, a.set, a.pad, sh) for sh in shards]))
        rows = [r for p in parts for r in p["rows"]]
        rows.sort(key=lambda r: r[3])
        loss, lsd, lin, idx = (np.array(c) for c in zip(*rows, strict=True))
        cp = out.with_name(f"{a.run}_clips.csv")
        newc = not cp.exists()
        with open(cp, "a", newline="") as fh:
            w = csv.writer(fh)
            if newc:
                w.writerow(["step", "weights", "pad", "set", "pair", "lsd_output", "lsd_input",
                            "loss_full"])  # fmt: skip
            for j in range(len(idx)):
                w.writerow([step, "ema" if ema else "raw", a.pad, a.set, int(idx[j]),
                            f"{lsd[j]:.4f}", f"{lin[j]:.4f}", f"{loss[j]:.6f}"])  # fmt: skip
        rec = {"step": step, "weights": "ema" if ema else "raw", "pad": a.pad, "set": a.set,
               "loss_full": f"{loss.mean():.6f}", "lsd_output": f"{lsd.mean():.4f}",
               "lsd_input": f"{lin.mean():.4f}", "win_rate": f"{(lsd < lin).mean():.3f}",
               "n": len(rows)}  # fmt: skip
        new = not out.exists()
        with open(out, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLS)
            if new:
                w.writeheader()
            w.writerow(rec)
        print(" ".join(f"{k}={v}" for k, v in rec.items()), flush=True)


if __name__ == "__main__":
    main()
