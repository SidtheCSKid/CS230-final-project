"""Non-learned baselines. Every function takes and returns mono float32
audio at an explicit sample rate.

- identity: the unprocessed input.
- dsp_chain: loudness norm -> stationary spectral subtraction -> long-term-spectrum (LTAS) EQ
  toward the clean training set -> loudness norm. Parameters in configs/dsp_v1.yaml.
"""

from __future__ import annotations

import numpy as np
import scipy.ndimage as ndi
import scipy.signal as sig
import torch
import torchaudio.functional as AF


def lufs(x: np.ndarray, sr: int) -> float:
    return float(AF.loudness(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None], sr))


def to_lufs(x: np.ndarray, sr: int, target: float, peak_ceiling: float) -> np.ndarray:
    cur = lufs(x, sr)
    if not np.isfinite(cur):
        return x.astype(np.float32)
    g = 10 ** ((target - cur) / 20)
    peak = float(np.abs(x).max()) * g
    if peak > peak_ceiling:
        g *= peak_ceiling / peak
    return (x * g).astype(np.float32)


def identity(x: np.ndarray, sr: int) -> np.ndarray:
    return x.astype(np.float32)


def _stft(x: np.ndarray, sr: int, n_fft: int, hop: int):
    return sig.stft(x, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, boundary="even", padded=True)


def _istft(z: np.ndarray, sr: int, n_fft: int, hop: int, n: int) -> np.ndarray:
    _, y = sig.istft(z, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, boundary=True)
    y = y[:n]
    return np.pad(y, (0, n - len(y))) if len(y) < n else y


def ltas_db(x: np.ndarray, sr: int, n_fft: int, hop: int) -> np.ndarray:
    """Long-term average power spectrum in dB, one value per STFT bin."""
    _, _, z = _stft(x, sr, n_fft, hop)
    return 10 * np.log10(np.mean(np.abs(z) ** 2, axis=1) + 1e-12)


def smooth_octave(curve_db: np.ndarray, freqs: np.ndarray, octaves: float) -> np.ndarray:
    """Average each bin over +-octaves/2 around it (log-frequency smoothing)."""
    out = curve_db.copy()
    half = 2 ** (octaves / 2)
    for i, f in enumerate(freqs):
        if f <= 0:
            continue
        m = (freqs >= f / half) & (freqs <= f * half)
        out[i] = curve_db[m].mean()
    return out


def denoise(z: np.ndarray, cfg: dict) -> np.ndarray:
    p = np.abs(z) ** 2
    # Per-bin power of stationary noise is ~exponential, so its q-th percentile is -ln(1-q) x mean.
    # Divide that out to estimate the mean noise power (q=10% -> x9.5).
    q = cfg["noise_percentile"] / 100
    noise = np.percentile(p, 100 * q, axis=1, keepdims=True) / -np.log1p(-q)
    floor = 10 ** (cfg["gain_floor_db"] / 20)
    g = np.maximum(1 - cfg["over_subtraction"] * noise / (p + 1e-12), floor**2) ** 0.5
    g = np.maximum(g, floor)
    if cfg["time_smooth_frames"] > 1:
        g = ndi.median_filter(g, size=(1, cfg["time_smooth_frames"]))
    return z * g


def eq_gain_db(x_ltas_db: np.ndarray, target_ltas_db: np.ndarray, freqs: np.ndarray,
               cfg: dict) -> np.ndarray:  # fmt: skip
    """Per-bin correction toward the target spectrum shape (levels matched at the mean)."""
    diff = target_ltas_db - x_ltas_db
    diff -= np.mean(diff[(freqs > 100) & (freqs < 10000)])  # shape only, not overall level
    diff = smooth_octave(diff, freqs, cfg["smooth_octaves"])
    return np.clip(diff, -cfg["max_cut_db"], cfg["max_boost_db"])


def dsp_chain(x: np.ndarray, sr: int, cfg: dict, target_ltas_db: np.ndarray) -> np.ndarray:
    if sr != cfg["sr"]:
        raise ValueError(f"input at {sr} Hz, dsp config says {cfg['sr']}")
    n_fft, hop = cfg["stft"]["n_fft"], cfg["stft"]["hop"]
    x = to_lufs(x, sr, cfg["target_lufs"], cfg["peak_ceiling"])
    freqs, _, z = _stft(x, sr, n_fft, hop)
    if cfg["denoise"].get("enabled", True):
        z = denoise(z, cfg["denoise"])
    if cfg["eq"].get("enabled", True):
        x_ltas = 10 * np.log10(np.mean(np.abs(z) ** 2, axis=1) + 1e-12)
        g = eq_gain_db(x_ltas, target_ltas_db, freqs, cfg["eq"])
        z = z * (10 ** (g / 20))[:, None]
    y = _istft(z, sr, n_fft, hop, len(x))
    return to_lufs(y, sr, cfg["target_lufs"], cfg["peak_ceiling"])
