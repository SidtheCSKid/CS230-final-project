"""Training pairs for the first model: rows of a built pair set, resampled and cropped.

Pairs are stored at `pairs_sr` (44.1 kHz for pairs_moisesdb2_deg1) and resampled to `model_sr`
(16 kHz, FINALLY stage 1) when loaded. Both signals go through the same resampler, so the pair
stays sample-aligned.
"""

from __future__ import annotations

import random
from pathlib import Path

import torch

from ume.data.pairs import load_pair, read_index
from ume.opt.augment import match_target_rms, paired_gain_polarity
from ume.utils.audio import resample


def pick_rows(
    pairs_dir: str | Path, split: str, n: int, seed: int, variant: int | None = 0
) -> list[dict]:
    """n rows from n different songs (one chunk each), chosen with `seed`.

    `variant` keeps only that degraded rendering k (None = any).
    """
    rows = [r for r in read_index(pairs_dir, split) if variant is None or int(r["k"]) == variant]
    by_song: dict[str, list[dict]] = {}
    for r in rows:
        by_song.setdefault(r["song_id"], []).append(r)
    rng = random.Random(seed)
    songs = sorted(by_song)
    rng.shuffle(songs)
    if n > len(songs):
        raise ValueError(f"asked for {n} songs, {split} has {len(songs)}")
    return [rng.choice(by_song[s]) for s in songs[:n]]


def load_crop(
    row: dict, pairs_dir: str | Path, pairs_sr: int, model_sr: int, offset_s: float, crop: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """(degraded, clean), each [1, crop] at model_sr, starting offset_s into the chunk."""
    y, x = load_pair(row, pairs_dir, pairs_sr)
    y = resample(torch.from_numpy(y)[None], pairs_sr, model_sr)
    x = resample(torch.from_numpy(x)[None], pairs_sr, model_sr)
    start = int(round(offset_s * model_sr))
    if start + crop > y.shape[-1]:
        raise ValueError(f"crop {start}+{crop} exceeds {y.shape[-1]} samples at {model_sr} Hz")
    return y[:, start : start + crop], x[:, start : start + crop]


def song_subset(rows: list[dict], fraction: float, seed: int) -> list[dict]:
    """Rows of a seeded `fraction` of the songs (at least one song); 1.0 keeps all rows."""
    songs = sorted({r["song_id"] for r in rows})
    if fraction >= 1.0:
        return rows
    random.Random(seed).shuffle(songs)
    keep = set(songs[: max(1, round(fraction * len(songs)))])
    return [r for r in rows if r["song_id"] in keep]


class RandomCrops(torch.utils.data.Dataset):
    """(degraded, clean) random `crop`-sample windows at model_sr, one per index row.

    The crop start is drawn with torch's RNG, which DataLoader seeds per worker.
    `aug` (config `data.aug`, None = off): {gain_db: [lo, hi], flip_p} applies one random gain
    and polarity per example, shared by both signals, after cropping (ume.opt.augment).
    """

    def __init__(self, rows: list[dict], pairs_dir: str | Path, pairs_sr: int, model_sr: int,
                 crop: int, aug: dict | None = None, match_rms: bool = False):  # fmt: skip
        self.rows, self.pairs_dir = rows, str(pairs_dir)
        self.pairs_sr, self.model_sr, self.crop = pairs_sr, model_sr, crop
        self.aug, self.match_rms = aug, match_rms

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        y, x = load_pair(self.rows[i], self.pairs_dir, self.pairs_sr)
        y = resample(torch.from_numpy(y)[None], self.pairs_sr, self.model_sr)
        x = resample(torch.from_numpy(x)[None], self.pairs_sr, self.model_sr)
        n = y.shape[-1]
        if n < self.crop:
            raise ValueError(f"pair has {n} samples at {self.model_sr} Hz, crop is {self.crop}")
        s = int(torch.randint(0, n - self.crop + 1, ()).item())
        y, x = y[:, s : s + self.crop], x[:, s : s + self.crop]
        if self.match_rms:  # target keeps the degraded crop's level
            x = match_target_rms(y, x)
        if self.aug:
            ya, xa = paired_gain_polarity(
                y[None], x[None], gain_db=tuple(self.aug.get("gain_db", (0.0, 0.0))),
                flip_p=float(self.aug.get("flip_p", 0.0)),
            )  # fmt: skip
            y, x = ya[0], xa[0]
        return y, x
