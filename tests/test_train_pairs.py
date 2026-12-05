import csv

import numpy as np
import soundfile as sf

from ume.data.pairs import read_index
from ume.data.train_pairs import RandomCrops, load_crop, pick_rows, song_subset


def _make_pairs(tmp_path, n_songs=3, sr=44100):
    rng = np.random.default_rng(0)
    rows = []
    for s in range(n_songs):
        clean = (0.1 * rng.standard_normal(10 * sr)).astype(np.float32)
        cp = tmp_path / f"clean_{s}.flac"
        sf.write(cp, clean, sr, subtype="PCM_24")
        for k in range(2):
            f = f"train/song{s}/000_{k}.flac"
            (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
            sf.write(
                tmp_path / f, clean, sr, subtype="PCM_16"
            )  # degraded = clean, for alignment checks
            rows.append(
                {
                    "split": "train",
                    "song_id": f"song{s}",
                    "k": k,
                    "file": f,
                    "clean_path": str(cp),
                    "start": 0,
                    "n": 10 * sr,
                    "gain": 1.0,
                }
            )
    with open(tmp_path / "index.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_pick_rows_distinct_songs_and_variant(tmp_path):
    _make_pairs(tmp_path)
    rows = pick_rows(tmp_path, "train", 3, seed=0, variant=1)
    assert len({r["song_id"] for r in rows}) == 3
    assert all(int(r["k"]) == 1 for r in rows)
    assert rows == pick_rows(tmp_path, "train", 3, seed=0, variant=1)  # deterministic


def test_load_crop_resamples_and_stays_aligned(tmp_path):
    _make_pairs(tmp_path, n_songs=1)
    row = pick_rows(tmp_path, "train", 1, seed=0)[0]
    y, x = load_crop(row, tmp_path, pairs_sr=44100, model_sr=16000, offset_s=2.0, crop=65536)
    assert y.shape == x.shape == (1, 65536)
    # PCM_16 vs PCM_24 quantisation only; resampling must not shift one against the other
    assert (y - x).abs().max() < 1e-3


def test_song_subset_keeps_whole_songs(tmp_path):
    _make_pairs(tmp_path, n_songs=4)
    rows = read_index(tmp_path, "train")
    assert song_subset(rows, 1.0, seed=0) == rows
    half = song_subset(rows, 0.5, seed=0)
    assert len({r["song_id"] for r in half}) == 2
    assert len(half) == 4  # both variants of each kept song
    assert half == song_subset(rows, 0.5, seed=0)  # deterministic


def test_random_crops_shape_alignment_and_varying_start(tmp_path):
    _make_pairs(tmp_path, n_songs=1)
    ds = RandomCrops(read_index(tmp_path, "train"), tmp_path, 44100, 16000, crop=16384)
    crops = [ds[0] for _ in range(4)]
    for y, x in crops:
        assert y.shape == x.shape == (1, 16384)
        assert (y - x).abs().max() < 1e-3
    assert len({float(x[0, 0]) for _, x in crops}) > 1  # crop start is random


def test_random_crops_aug_off_by_default_and_paired_when_on(tmp_path):
    import torch

    _make_pairs(tmp_path, n_songs=1)
    rows = read_index(tmp_path, "train")
    torch.manual_seed(0)
    y0, x0 = RandomCrops(rows, tmp_path, 44100, 16000, crop=16384)[0]
    torch.manual_seed(0)
    y1, x1 = RandomCrops(rows, tmp_path, 44100, 16000, crop=16384, aug=None)[0]
    assert torch.equal(y0, y1) and torch.equal(x0, x1)  # aug=None changes nothing

    ds = RandomCrops(rows, tmp_path, 44100, 16000, crop=16384,
                     aug={"gain_db": [-6.0, 6.0], "flip_p": 0.5})  # fmt: skip
    signs, gains = set(), set()
    for s in range(8):
        torch.manual_seed(s)
        yr, xr = RandomCrops(rows, tmp_path, 44100, 16000, crop=16384)[0]
        torch.manual_seed(s)
        ya, xa = ds[0]  # same crop start (drawn first), then gain and sign
        g = (xa * xr).sum() / (xr * xr).sum()
        assert torch.allclose(xa, g * xr, atol=1e-6) and torch.allclose(ya, g * yr, atol=1e-6)
        assert 10 ** (-6 / 20) - 1e-4 <= abs(g) <= 10 ** (6 / 20) + 1e-4
        signs.add(bool(g > 0))
        gains.add(round(float(abs(g)), 4))
    assert signs == {True, False} and len(gains) > 1
