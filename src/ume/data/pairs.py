"""Read precomputed (degraded, clean) pairs built by scripts/build_pairs.py.

The clean target isn't copied: each index row points at the clean file and the sample offset of
its chunk. Both signals are scaled by the same stored `gain` (stage D8.3),
so the loudness error the phone chain introduced is still there
for the model to fix.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import soundfile as sf


def read_index(pairs_dir: str | Path, split: str | None = None) -> list[dict]:
    with open(Path(pairs_dir) / "index.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return [r for r in rows if split is None or r["split"] == split]


def load_pair(row: dict, pairs_dir: str | Path, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """(degraded, clean) as mono float32 arrays at `sr`, same length, sample-aligned."""
    y, sr_y = sf.read(Path(pairs_dir) / row["file"], dtype="float32")
    start, n = int(row["start"]), int(row["n"])
    x, sr_x = sf.read(row["clean_path"], start=start, frames=n, dtype="float32")
    if sr_y != sr or sr_x != sr:
        raise ValueError(f"pair at {sr_y}/{sr_x} Hz, expected {sr}")
    x = x.mean(axis=1) if x.ndim == 2 else x
    return y, (x * float(row["gain"])).astype(np.float32)
