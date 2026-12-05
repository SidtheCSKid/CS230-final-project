import numpy as np
import scipy.signal as sig

from ume.eval import metrics as M

SR = 44100
N_FFT, HOP = 2048, 512
HF = {"cutoff_drop_db": 50, "align_band_hz": [1000, 4000], "smooth_octaves": 0.1667,
      "min_band_hz": 1000}  # fmt: skip


def _noise(sec=3.0, seed=0):
    return (0.1 * np.random.default_rng(seed).standard_normal(int(sec * SR))).astype(np.float32)


def _lowpass(x, fc):
    sos = sig.butter(12, fc, fs=SR, output="sos")
    return sig.sosfiltfilt(sos, x).astype(np.float32)


def test_lsd_zero_for_identical_and_grows_with_damage():
    x = _noise()
    assert M.lsd(x, x, SR, N_FFT, HOP) < 1e-6
    lo, hi = _lowpass(x, 8000), _lowpass(x, 16000)
    assert M.lsd(lo, x, SR, N_FFT, HOP) > M.lsd(hi, x, SR, N_FFT, HOP)


def test_si_sdr_scale_invariant():
    x = _noise()
    y = x + 0.01 * _noise(seed=1)
    assert abs(M.si_sdr(3 * y, x) - M.si_sdr(y, x)) < 1e-6
    assert M.si_sdr(y, x) > 15


def test_cutoff_and_hf_lsd():
    x = _noise()
    y = _lowpass(x, 8000) + 1e-5 * _noise(seed=3)  # noise floor 100 dB down fills the band
    fc = M.effective_bandwidth_hz(y, SR, N_FFT, HOP, 50, (1000, 4000), 0.1667)
    assert 7500 < fc < 10000
    h, fc2 = M.hf_lsd(y, x, y, SR, N_FFT, HOP, HF)
    assert np.isfinite(h) and fc2 == fc
    assert M.effective_bandwidth_hz(x, SR, N_FFT, HOP, 50, (1000, 4000), 0.1667) > 20000
    # full-band input: no measurable loss -> NaN
    h, _ = M.hf_lsd(x, x, x, SR, N_FFT, HOP, HF)
    assert np.isnan(h)


def test_bandwidth_tracks_lowpass():
    x = _noise()
    assert M.bandwidth_hz(_lowpass(x, 4000), SR, N_FFT, HOP) < M.bandwidth_hz(x, SR, N_FFT, HOP)
    assert M.bandwidth_hz(_lowpass(x, 4000), SR, N_FFT, HOP) < 5000


def test_effective_bandwidth_finds_steep_edge_in_10s_clip():
    # A codec-like brick wall at 16 kHz, >100 dB down at 20 kHz. Padded edge frames used to put a
    # floor ~56 dB down in the long-term spectrum, so an 80 dB rule read this clip as full-band.
    x = _noise(sec=10.0)
    y = _lowpass(x, 16000)
    assert 15500 < M.effective_bandwidth_hz(y, SR, N_FFT, HOP, 50, (1000, 4000), 0.1667) < 18000
    assert 15500 < M.effective_bandwidth_hz(y, SR, N_FFT, HOP, 80, (1000, 4000), 0.1667) < 18500
