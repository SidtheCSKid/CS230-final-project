"""Objective metrics that need no pretrained model. Mono float32 audio, explicit sample rate.

Full-reference (synthetic sets): lsd, hf_lsd, si_sdr. Reference-free: bandwidth (99% energy) and
effective_bandwidth (edge of the spectrum, an alternative).
Model-based metrics (ViSQOL, Audiobox PQ, KAD, Beat F) live elsewhere.
"""

from __future__ import annotations

import numpy as np
import scipy.signal as sig

from ume.eval.baselines import lufs, smooth_octave


def power_spec(x: np.ndarray, sr: int, n_fft: int, hop: int,
               interior: bool = False) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """|STFT|^2, Hann window. interior=True keeps only frames that lie fully inside the clip: the
    padded edge frames carry broadband energy that puts a floor ~45-50 dB under the in-band
    level of a long-term spectrum, which hides spectral edges (see test_metrics)."""
    if interior:
        kw = {"boundary": None, "padded": False}
    else:
        kw = {"boundary": "even", "padded": True}
    f, _, z = sig.stft(x, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, **kw)
    return f, np.abs(z) ** 2


def match_loudness(y: np.ndarray, ref: np.ndarray, sr: int) -> np.ndarray:
    ly, lr = lufs(y, sr), lufs(ref, sr)
    if not (np.isfinite(ly) and np.isfinite(lr)):
        return y
    return (y * 10 ** ((lr - ly) / 20)).astype(np.float32)


def lsd(y: np.ndarray, ref: np.ndarray, sr: int, n_fft: int, hop: int, eps: float = 1e-10,
        f_min: float | None = None) -> float:  # fmt: skip
    """Log-spectral distance (Kuleshov et al. 2017 form, as used by AudioSR):
    mean over frames of sqrt(mean over bins of (log10 P_ref - log10 P_y)^2). Lower is better."""
    f, py = power_spec(y, sr, n_fft, hop)
    _, pr = power_spec(ref, sr, n_fft, hop)
    m = slice(None) if f_min is None else f >= f_min
    d = np.log10(pr[m] + eps) - np.log10(py[m] + eps)
    return float(np.mean(np.sqrt(np.mean(d**2, axis=0))))


def effective_bandwidth_hz(x: np.ndarray, sr: int, n_fft: int, hop: int, drop_db: float,
                           ref_band: tuple[float, float],
                           smooth_octaves: float) -> float:  # fmt: skip
    """Highest frequency where the clip's smoothed long-term spectrum is within drop_db of its
    mean level in ref_band. Uses only the clip itself (no reference)."""
    f, p = power_spec(x, sr, n_fft, hop, interior=True)
    lt = smooth_octave(10 * np.log10(p.mean(axis=1) + 1e-20), f, smooth_octaves)
    level = np.mean(lt[(f >= ref_band[0]) & (f <= ref_band[1])])
    ok = np.where((lt >= level - drop_db) & (f > 0))[0]
    return float(f[ok[-1]]) if len(ok) else 0.0


def hf_lsd(y: np.ndarray, ref: np.ndarray, x: np.ndarray, sr: int, n_fft: int, hop: int,
           cfg: dict, eps: float = 1e-10,
           known_lowpass_hz: float | None = None) -> tuple[float, float]:  # fmt: skip
    """LSD above the input's cutoff. Cutoff = the input's effective bandwidth (finds codec brick
    walls), lowered to a known low-pass if one was applied (gentle filters the edge test misses).
    Returns (hf_lsd, cutoff_hz); NaN if less than min_band_hz lies above the cutoff."""
    fc = effective_bandwidth_hz(x, sr, n_fft, hop, cfg["cutoff_drop_db"],
                                tuple(cfg["align_band_hz"]), cfg["smooth_octaves"])  # fmt: skip
    if known_lowpass_hz:
        fc = min(fc, float(known_lowpass_hz))
    if sr / 2 - fc < cfg["min_band_hz"]:
        return float("nan"), fc
    return lsd(y, ref, sr, n_fft, hop, eps, f_min=fc), fc


def si_sdr(y: np.ndarray, ref: np.ndarray) -> float:
    """Scale-invariant SDR (Le Roux et al. 2019), dB. Higher is better."""
    y, ref = y.astype(np.float64) - y.mean(), ref.astype(np.float64) - ref.mean()
    a = np.dot(y, ref) / (np.dot(ref, ref) + 1e-12)
    t = a * ref
    return float(10 * np.log10(np.dot(t, t) / (np.dot(y - t, y - t) + 1e-12) + 1e-12))


def bandwidth_hz(x: np.ndarray, sr: int, n_fft: int, hop: int, fraction: float = 0.99) -> float:
    """Frequency below which `fraction` of the clip's spectral energy sits. Higher = wider band."""
    f, p = power_spec(x, sr, n_fft, hop, interior=True)
    c = np.cumsum(p.sum(axis=1))
    return float(f[np.searchsorted(c, fraction * c[-1])])
