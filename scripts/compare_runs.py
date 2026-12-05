"""Matched-step table for two or more training runs (facts only: numbers from each run's CSVs).

    uv run python scripts/compare_runs.py runs/train/train_s1_aws_v1 runs/train/train_s1_aws_mert_v1

Per eval step present in every run: train-dev LSD out / in, win rate, eval loss_full (MR-STFT L1),
and the mean train loss over the 100 steps up to that step (loss.csv `loss` = the run's total
training loss, so it includes the MERT term for a run with loss.mert). Markdown to stdout.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--window", type=int, default=100, help="train-loss averaging window (steps)")
    args = ap.parse_args()
    ev = {r: {int(x["step"]): x for x in rows(r / "eval.csv")} for r in args.runs}
    tl = {r: [(int(x["step"]), float(x["loss"])) for x in rows(r / "loss.csv")] for r in args.runs}
    steps = sorted(set.intersection(*(set(e) for e in ev.values())))
    names = [r.name for r in args.runs]
    cols = ("LSD out/in", "win", "eval loss", "train loss")
    head = ["step"] + [f"{n} {c}" for n in names for c in cols]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for s in steps:
        cells = [str(s)]
        for r in args.runs:
            e = ev[r][s]
            win = [v for st, v in tl[r] if s - args.window < st <= s]
            tr = f"{sum(win) / len(win):.4f}" if win else "–"
            lsd = f"{float(e['lsd_output']):.3f} / {float(e['lsd_input']):.3f}"
            cells += [lsd, f"{float(e['win_rate']):.0%}", f"{float(e['loss_full']):.4f}", tr]
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
