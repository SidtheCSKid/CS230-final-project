"""Helpers for listening previews and reverb score records (shared by the MoisesDB scripts)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from ume.data import reverb


def record(est: reverb.ReverbEstimate, x: np.ndarray) -> dict:
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))

    def f(v: float) -> float | None:
        return round(v, 4) if np.isfinite(v) else None

    return {
        "rt60": f(est.rt60),
        "tail_depth_db": f(est.tail_depth_db),
        "n_decays": est.n_decays,
        "n_tail": est.n_tail,
        "rms_db": f(20 * np.log10(rms + 1e-12)),
        "band_rt60": {str(int(k)): f(v) for k, v in est.band_rt60.items()},
    }


def preview_window(est: reverb.ReverbEstimate, n_samples: int, sr: int, cfg: dict) -> int:
    """Start sample of the preview window that contains the most detected decays in the mix."""
    win = int(cfg["seconds"] * sr)
    if n_samples <= win:
        return 0
    counts = est.decay_frames.astype(np.float64)
    frame_t = np.arange(counts.size) / est.frame_rate
    best, best_start = -1.0, 0
    for start_s in np.arange(0, n_samples / sr - cfg["seconds"], cfg["hop_seconds"]):
        sel = (frame_t >= start_s) & (frame_t < start_s + cfg["seconds"])
        c = counts[sel].sum()
        if c > best:
            best, best_start = c, int(start_s * sr)
    return best_start


def write_mp3(path: Path, x: np.ndarray, sr: int, cfg: dict) -> None:
    rms = np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12
    gain = 10 ** (cfg["target_rms_dbfs"] / 20) / rms
    peak = np.abs(x).max() * gain
    lim = 10 ** (cfg["peak_limit_dbfs"] / 20)
    if peak > lim:
        gain *= lim / peak
    y = (x * gain).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-loglevel", "error", "-y",
        "-f", "f32le", "-ar", str(sr), "-ac", str(y.shape[1]), "-i", "pipe:0",
        "-b:a", cfg["bitrate"], str(path),
    ]  # fmt: skip
    subprocess.run(cmd, input=y.tobytes(), check=True)
