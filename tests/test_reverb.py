import numpy as np
from scipy.signal import fftconvolve

from ume.data import reverb

SR = 44100


def _plucks(seconds=12, seed=0):
    """Dry signal: decaying sine notes (own RT60 ~0.08 s) with gaps, plus a tiny noise floor."""
    rng = np.random.default_rng(seed)
    x = np.zeros(SR * seconds)
    n = int(0.5 * SR)
    t = np.arange(n) / SR
    for _ in range(40):
        s = int(rng.uniform(0, seconds - 1) * SR)
        f = rng.uniform(150, 2000)
        x[s : s + n] += np.sin(2 * np.pi * f * t) * 10 ** (-3 * t / 0.08)
    return x + 1e-5 * rng.standard_normal(x.size)


def _ir(rt60, seed=1):
    rng = np.random.default_rng(seed)
    n = int(rt60 * 1.5 * SR)
    t = np.arange(n) / SR
    h = rng.standard_normal(n) * 10 ** (-3 * t / rt60)
    return h / np.sqrt((h**2).sum())


def _wet(x, rt60, send_db=0.0):
    w = fftconvolve(x, _ir(rt60))[: x.size]
    w *= np.sqrt((x**2).sum() / (w**2).sum()) * 10 ** (send_db / 20)
    return x + w


def test_dry_reads_short_and_no_tail():
    e = reverb.estimate(_plucks(), SR)
    assert e.rt60 < 0.15
    assert e.tail_depth_db == reverb.NO_TAIL_DB


def test_rt60_tracks_true_value():
    x = _plucks()
    ests = [reverb.estimate(_wet(x, rt), SR).rt60 for rt in (0.3, 0.8, 2.0)]
    assert ests[0] < ests[1] < ests[2]
    for est, rt in zip(ests, (0.3, 0.8, 2.0), strict=True):
        assert 0.6 * rt < est < 1.3 * rt


def test_tail_depth_tracks_send_level():
    x = _plucks()
    d = [reverb.estimate(_wet(x, 1.2, s), SR).tail_depth_db for s in (-10, -20, -30)]
    assert d[0] < d[1] < d[2]


def test_stereo_and_sample_rate_handling():
    x = _wet(_plucks(), 0.8)
    mono = reverb.estimate(x, SR).rt60
    stereo = reverb.estimate(np.stack([x, x], axis=1), SR).rt60
    assert abs(mono - stereo) < 1e-6
