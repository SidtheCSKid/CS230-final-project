"""scripts/s3_go_rule.py on a synthetic run folder."""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from s3_go_rule import rule  # noqa: E402


def _run(tmp: Path, drop: float, train_drop: float) -> Path:
    rng = np.random.default_rng(0)
    n = 40
    with open(tmp / "pairs.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["song_id"])
        w.writerows([[f"s{i % 8}"] for i in range(n)])
    base = 0.6 + 0.05 * rng.standard_normal(n)
    steps = [0, 1000, 2000, 3000, 4000, 5000]
    with open(tmp / "metrics_ema.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["step", "pair", "lsd_output", "hf_lsd_output"])
        for s in steps:
            for i in range(n):
                v = base[i] - drop * s / 1000 + 0.001 * rng.standard_normal()
                w.writerow([s, i, v, v + 0.2])
    for name, d in (("eval_ema.csv", drop), ("eval_train_ema.csv", train_drop)):
        with open(tmp / name, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["step", "lsd_output"])
            w.writerows([[s, 0.6 - d * s / 1000] for s in steps])
    return tmp


def test_go_when_falling(tmp_path):
    r = rule(_run(tmp_path, drop=0.004, train_drop=0.004), [2000, 3000], [4000, 5000])
    assert r["metrics"]["lsd_output"]["delta"] < -0.0075
    assert r["decision"] == "GO"


def test_stop_when_flat(tmp_path):
    assert rule(_run(tmp_path, 0.0, 0.0), [2000, 3000], [4000, 5000])["decision"] == "STOP"


def test_veto_gap(tmp_path):
    r = rule(_run(tmp_path, drop=0.004, train_drop=0.01), [2000, 3000], [4000, 5000])
    assert r["veto"]["gap_widened_gt_0.01"] and r["decision"] == "STOP"
