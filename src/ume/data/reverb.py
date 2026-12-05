"""Blind (reference-free) reverb estimate for a single signal.

Idea: decay-rate distribution, in the spirit of Wen, Habets & Naylor, "Blind estimation of
reverberation time based on the distribution of signal decay rates" (ICASSP 2008). That
citation is from memory and the method here is a simplified variant, not a reimplementation.

In each octave band we look for short "free decay" windows: stretches where the band energy
falls steadily (a note or hit stopping). Reverb puts a speed limit on how fast energy can fall,
since a tail cannot fade faster than the reverb lets it. So the *fastest* decays found in a
signal give an RT60-like number:

    rt60_est = -60 / (fast-percentile of decay slopes in dB/s)

A dry track shows near-vertical drops (small rt60_est). A track with a long reverb never drops
faster than its tail (large rt60_est). Limits: this measures the slowest the signal is allowed
to fade, so long natural sustain (pads, pedal piano, synth release) also reads as "reverb", and
gates or edits after the reverb make a track look dry. Dense signals (full mixes) have few free
decays, so the mix estimate is noisier than stem estimates (see `n_decays`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import resample_poly, stft

SR = 22050
N_FFT = 1024
HOP = 256  # ~11.6 ms frames at 22.05 kHz
BAND_CENTERS = (250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0)
WIN_S = (0.1, 0.4)  # fit windows (s): short catches fast drops, long catches slow tails
DYN_RANGE_DB = 45.0  # windows must start within this many dB of the band's loud level
MIN_DROP_DB = 3.0  # a window must fall at least this much to count as a decay
FAST_PCT = 10.0  # percentile of slopes (most negative end) used as the "speed limit"
MIN_R2 = 0.8  # a decay window must be well fit by a straight line (in dB)
SMOOTH_FRAMES = 5  # moving average on band energy (~58 ms), since reverb tails are noise-like
MIN_DECAYS = 20  # fewer qualifying windows than this -> estimate is NaN
TAIL_MIN_RT = 0.5  # a long-window decay this slow (implied RT60, s) or slower counts as "tail"
LOOKBACK_S = 0.5  # tail depth is measured against the band peak in this lookback
NO_TAIL_DB = 60.0  # tail_depth_db reported when there are no tail windows


@dataclass
class ReverbEstimate:
    rt60: float  # seconds; NaN if not enough decays
    n_decays: int  # number of qualifying decay windows (confidence proxy)
    tail_depth_db: float  # median dB below the recent peak at which slow tails sit (small = loud)
    n_tail: int  # number of tail windows behind tail_depth_db
    band_rt60: dict[float, float]  # per band, same statistic
    decay_frames: np.ndarray  # (n_frames,) count of decay windows starting at each frame
    frame_rate: float


def to_analysis_rate(x: np.ndarray, sr: int) -> np.ndarray:
    """Mono float64 at SR. x is (samples,) or (samples, channels)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != SR:
        g = np.gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g)
    return x


def band_energies_db(x: np.ndarray) -> np.ndarray:
    """(n_bands, n_frames) band energy in dB. x is mono at SR."""
    _, _, Z = stft(x, fs=SR, nperseg=N_FFT, noverlap=N_FFT - HOP, boundary=None, padded=False)
    P = np.abs(Z) ** 2
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)
    out = []
    for fc in BAND_CENTERS:
        lo, hi = fc / np.sqrt(2), min(fc * np.sqrt(2), SR / 2)
        sel = (freqs >= lo) & (freqs < hi)
        out.append(P[sel].sum(axis=0))
    E = np.stack(out)
    return 10 * np.log10(E + 1e-12)


def _band_slopes(e_db: np.ndarray, L: int) -> tuple[np.ndarray, np.ndarray]:
    """Slopes (dB/frame) of qualifying free-decay windows in one band, and their start frames."""
    n = e_db.shape[0]
    if n < L + 1:
        return np.empty(0), np.empty(0, dtype=int)
    active = e_db > e_db.max() - 100  # ignore digital silence
    if active.sum() < L:
        return np.empty(0), np.empty(0, dtype=int)
    loud = np.percentile(e_db[active], 95)
    floor = np.percentile(e_db[active], 5)
    # sliding windows
    W = np.lib.stride_tricks.sliding_window_view(e_db, L)  # (n-L+1, L)
    start, end = W[:, 0], W[:, -1]
    t = np.arange(L) - (L - 1) / 2
    Wc = W - W.mean(axis=1, keepdims=True)
    slopes = Wc @ t / (t @ t)
    resid = Wc - slopes[:, None] * t[None, :]
    r2 = 1 - (resid**2).sum(axis=1) / np.maximum((Wc**2).sum(axis=1), 1e-12)
    ok = (
        (start >= loud - DYN_RANGE_DB)
        & (end >= floor + 6.0)  # stay above the noise floor
        & (start - end >= MIN_DROP_DB)
        & (r2 >= MIN_R2)  # steady fall, no new onset inside the window
        & (W.argmax(axis=1) == 0)  # window starts at its peak
    )
    return slopes[ok], np.nonzero(ok)[0]


def estimate(x: np.ndarray, sr: int) -> ReverbEstimate:
    """Blind RT60-like reverb estimate. x is (samples,) or (samples, channels)."""
    x = to_analysis_rate(x, sr)
    frame_rate = SR / HOP
    Ls = [max(3, int(round(w * frame_rate))) for w in WIN_S]
    E = band_energies_db(x)
    # scale_slopes[i]: all bands' slopes at window length Ls[i]
    scale_slopes: list[list[np.ndarray]] = [[] for _ in Ls]
    band_rt60 = {}
    decay_frames = np.zeros(E.shape[1], dtype=np.int32)
    depths: list[np.ndarray] = []
    P = int(round(LOOKBACK_S * frame_rate))
    k = np.ones(SMOOTH_FRAMES) / SMOOTH_FRAMES
    for fc, e in zip(BAND_CENTERS, E, strict=True):
        e = np.convolve(e, k, mode="same")
        per_scale = []
        for i, L in enumerate(Ls):
            s, idx = _band_slopes(e, L)
            decay_frames[idx] += 1
            scale_slopes[i].append(s * frame_rate)
            per_scale.append(_rt(s * frame_rate))
            if L == max(Ls) and s.size:
                slow = (s < 0) & (-60.0 / np.minimum(s * frame_rate, -1e-9) >= TAIL_MIN_RT)
                if slow.any():
                    # peak over the lookback before each tail window
                    padded = np.concatenate([np.full(P, -np.inf), e])
                    look = np.lib.stride_tricks.sliding_window_view(padded, P + 1)
                    i = idx[slow]
                    depths.append(look[i].max(axis=1) - e[i])
        band_rt60[fc] = _nanmax(per_scale)
    pooled = [np.concatenate(ss) for ss in scale_slopes]
    d = np.concatenate(depths) if depths else np.empty(0)
    return ReverbEstimate(
        rt60=_nanmax([_rt(s) for s in pooled]),
        n_decays=int(sum(s.size for s in pooled)),
        tail_depth_db=float(np.median(d)) if d.size >= MIN_DECAYS else NO_TAIL_DB,
        n_tail=int(d.size),
        band_rt60=band_rt60,
        decay_frames=decay_frames,
        frame_rate=frame_rate,
    )


def _nanmax(vals: list[float]) -> float:
    """Reverb is a speed limit, so short windows can only under-read a long tail (their fits
    pick up the tail's random wiggles). Take the largest scale estimate that has enough data."""
    v = [x for x in vals if np.isfinite(x)]
    return max(v) if v else float("nan")


def _rt(slopes_db_per_s: np.ndarray) -> float:
    if slopes_db_per_s.size < MIN_DECAYS:
        return float("nan")
    fast = np.percentile(slopes_db_per_s, FAST_PCT)  # most negative end
    return float(-60.0 / fast) if fast < 0 else float("nan")
