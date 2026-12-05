"""MoisesDB loading.

Layout (checked on disk, moisesdb_v0.1): <root>/<song_id>/data.json plus
<root>/<song_id>/<stemName>/<track_id>.wav, 44.1 kHz stereo 24-bit. There is no mix file; the
mix is the sum of all tracks. data.json can list the same stemName in several entries (23 of
240 songs), so tracks are summed per stem name, never overwritten.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[3]


def song_dirs(root: str | Path) -> list[Path]:
    """Song folders under `root`. A relative root is taken from the repo root."""
    root = REPO / Path(root).expanduser()
    return sorted(p for p in root.iterdir() if (p / "data.json").exists())


def read_meta(song_dir: Path) -> dict:
    return json.loads((song_dir / "data.json").read_text())


def track_files(song_dir: Path, meta: dict | None = None) -> list[tuple[str, str, Path]]:
    """[(stem name, track type, file path)] for every track listed in data.json."""
    meta = meta or read_meta(song_dir)
    return [
        (s["stemName"], t["trackType"], song_dir / s["stemName"] / f"{t['id']}.{t['extension']}")
        for s in meta["stems"]
        for t in s["tracks"]
    ]


def _add(acc: np.ndarray | None, x: np.ndarray) -> np.ndarray:
    if acc is None:
        return x.copy()
    n = max(len(acc), len(x))
    out = np.pad(acc, ((0, n - len(acc)), (0, 0)))
    out += np.pad(x, ((0, n - len(x)), (0, 0)))
    return out


def load_stems(
    song_dir: Path, exclude: tuple[str, ...] = ()
) -> tuple[dict, dict[str, np.ndarray], dict[str, list[str]], int]:
    """Load a song as summed stems.

    Returns (meta, {stem: (samples, 2) float32}, {stem: [track types]}, sample rate).
    Stems named in `exclude` are skipped. Mono tracks are duplicated to stereo.
    """
    meta = read_meta(song_dir)
    stems: dict[str, np.ndarray] = {}
    tracks: dict[str, list[str]] = {}
    sr = None
    for name, ttype, f in track_files(song_dir, meta):
        if name in exclude or not f.exists():
            continue
        x, file_sr = sf.read(str(f), dtype="float32", always_2d=True)
        if sr is None:
            sr = file_sr
        if file_sr != sr:
            raise ValueError(f"{f}: {file_sr} Hz, expected {sr} Hz")
        if x.shape[1] == 1:
            x = np.repeat(x, 2, axis=1)
        stems[name] = _add(stems.get(name), x)
        tracks.setdefault(name, []).append(ttype)
    if sr is None:
        raise ValueError(f"{song_dir}: no audio (exclude={exclude})")
    return meta, stems, tracks, sr


def mix_of(stems: dict[str, np.ndarray]) -> np.ndarray:
    """Sum of stems, zero-padded to the longest. (samples, channels)."""
    acc = None
    for x in stems.values():
        acc = _add(acc, x)
    return acc
