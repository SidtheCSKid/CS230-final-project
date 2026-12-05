import numpy as np
import yaml

from ume.eval import baselines as B

SR = 44100
CFG = yaml.safe_load(open("configs/dsp_v1.yaml"))


def _tone(sec=4.0, f=440.0):
    t = np.arange(int(sec * SR)) / SR
    # gated tone so some frames are near-silent (noise estimate comes from those)
    env = (np.sin(2 * np.pi * 0.5 * t) > 0).astype(float)
    return (0.3 * env * np.sin(2 * np.pi * f * t)).astype(np.float32)


def test_identity_unchanged():
    x = _tone()
    assert np.array_equal(B.identity(x, SR), x)


def test_dsp_chain_keeps_length_and_level():
    rng = np.random.default_rng(0)
    x = _tone() + 0.01 * rng.standard_normal(int(4 * SR)).astype(np.float32)
    flat = np.zeros(CFG["stft"]["n_fft"] // 2 + 1)
    y = B.dsp_chain(x, SR, CFG, flat)
    assert y.shape == x.shape and y.dtype == np.float32
    assert abs(B.lufs(y, SR) - CFG["target_lufs"]) < 0.5
    assert np.abs(y).max() <= CFG["peak_ceiling"] + 1e-6


def test_denoise_lowers_noise_in_gaps():
    rng = np.random.default_rng(1)
    clean = _tone()
    noise = 0.02 * rng.standard_normal(len(clean)).astype(np.float32)
    cfg = CFG | {"eq": CFG["eq"] | {"enabled": False}}
    y = B.dsp_chain(clean + noise, SR, cfg, None)
    gaps = clean == 0
    # compare noise in the gaps relative to tone level, before and after
    before = np.std((clean + noise)[gaps]) / np.std((clean + noise)[~gaps])
    after = np.std(y[gaps]) / np.std(y[~gaps])
    assert after < 0.5 * before


def test_eq_moves_spectrum_toward_target():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(int(4 * SR)).astype(np.float32) * 0.1
    n_fft, hop = CFG["stft"]["n_fft"], CFG["stft"]["hop"]
    freqs = np.fft.rfftfreq(n_fft, 1 / SR)
    target = np.where(freqs > 4000, -10.0, 0.0)  # target: highs 10 dB down
    cfg = CFG | {"denoise": CFG["denoise"] | {"enabled": False}}
    y = B.dsp_chain(x, SR, cfg, target)
    ly = B.ltas_db(y, SR, n_fft, hop)
    lo, hi = ly[(freqs > 500) & (freqs < 2000)].mean(), ly[(freqs > 6000) & (freqs < 12000)].mean()
    assert lo - hi > 6
