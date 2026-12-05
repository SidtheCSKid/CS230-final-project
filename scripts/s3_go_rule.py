"""Stage-3 go/stop rule after the 5k chunk (set 2026-11-23). Numbers only.

GO to 10k if, for EMA weights on train-dev at 48 kHz, LSD or HF-LSD (>8 kHz) fell:
  Δ = mean(eval 4k, 5k) − mean(eval 2k, 3k) per clip, averaged over clips;
  Δ ≤ −0.005 and Δ < −2·SE, SE = √(SE_song² + SE_time²) with SE_song = song-clustered SE of
  the per-clip Δ (song = segment file) and SE_time = sd(Δ_4k−2k, Δ_5k−3k) / √2.
Veto (→ STOP): EMA train-dev LSD48 at the last eval worse than at step 0, or the train/train-dev
gap |EMA LSD48 train-dev − train clips| at the last eval wider than at step 0 by > 0.01
(absolute gap).

    uv run python scripts/s3_go_rule.py runs/train/s3_jazz_v1 [--early 2000 3000 --late 4000 5000]
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def per_clip(run: Path, metric: str) -> dict[int, np.ndarray]:
    by_step: dict[int, dict[int, float]] = defaultdict(dict)
    for r in csv.DictReader(open(run / "metrics_ema.csv")):
        by_step[int(r["step"])][int(r["pair"])] = float(r[metric])
    return {s: np.array([v[i] for i in sorted(v)]) for s, v in by_step.items()}


def clustered_se(x: np.ndarray, groups: list[str]) -> float:
    """SE of mean(x) with clusters (CR0): √(Σ_g (Σ_{i∈g} (x_i − x̄))²) / N."""
    xbar, n = float(np.nanmean(x)), np.sum(np.isfinite(x))
    sums: dict[str, float] = defaultdict(float)
    for xi, g in zip(x, groups, strict=True):
        if np.isfinite(xi):
            sums[g] += xi - xbar
    return float(np.sqrt(sum(v * v for v in sums.values())) / n)


def rule(run: Path, early: list[int], late: list[int], bar: float = 0.005) -> dict:
    songs = [r["song_id"] for r in csv.DictReader(open(run / "pairs.csv"))]
    out: dict = {"run": run.name, "early": early, "late": late, "bar": -bar, "metrics": {}}
    for metric in ("lsd_output", "hf_lsd_output"):
        pc = per_clip(run, metric)
        d = np.mean([pc[s] for s in late], 0) - np.mean([pc[s] for s in early], 0)
        dt = [float(np.nanmean(pc[a] - pc[b])) for a, b in zip(late, early, strict=True)]
        se_song = clustered_se(d, songs)
        se_time = float(np.std(dt, ddof=1) / np.sqrt(2)) if len(dt) > 1 else 0.0
        se = float(np.hypot(se_song, se_time))
        delta = float(np.nanmean(d))
        out["metrics"][metric] = {
            "delta": round(delta, 5), "se": round(se, 5), "se_song": round(se_song, 5),
            "se_time": round(se_time, 5), "delta_per_pair": [round(x, 5) for x in dt],
            "fell": bool(delta <= -bar and delta < -2 * se),
            "frac_clips_better": round(float(np.nanmean(d < 0)), 3),
        }  # fmt: skip
    ev = {int(r["step"]): r for r in csv.DictReader(open(run / "eval_ema.csv"))}
    tr = {int(r["step"]): r for r in csv.DictReader(open(run / "eval_train_ema.csv"))}
    last = max(late)
    lsd0, lsd_last = float(ev[0]["lsd_output"]), float(ev[last]["lsd_output"])
    gap0 = abs(float(ev[0]["lsd_output"]) - float(tr[0]["lsd_output"]))  # absolute gap
    gap_last = abs(float(ev[last]["lsd_output"]) - float(tr[last]["lsd_output"]))
    out["veto"] = {
        "lsd48_step0": lsd0, f"lsd48_{last}": lsd_last, "worse_than_step0": lsd_last > lsd0,
        "gap_step0": round(gap0, 5), f"gap_{last}": round(gap_last, 5),
        "gap_widened_gt_0.01": gap_last - gap0 > 0.01,
    }  # fmt: skip
    vetoed = out["veto"]["worse_than_step0"] or out["veto"]["gap_widened_gt_0.01"]
    fell = any(m["fell"] for m in out["metrics"].values())
    out["decision"] = "GO" if fell and not vetoed else "STOP"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--early", type=int, nargs="+", default=[2000, 3000])
    ap.add_argument("--late", type=int, nargs="+", default=[4000, 5000])
    a = ap.parse_args()
    res = rule(a.run, a.early, a.late)
    (a.run / "go_rule.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
