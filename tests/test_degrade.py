import shutil

import numpy as np
import pytest

from ume.data import degrade as D

SR = 44100


def _signal(seed=0, seconds=3):
    rng = np.random.default_rng(seed)
    env = np.repeat(rng.uniform(0.02, 0.5, seconds * 10), SR // 10)
    return (rng.standard_normal(len(env)) * env).astype(np.float32)


def test_rir_direct_path_at_zero():
    rng = np.random.default_rng(1)
    p = D.sample_room(rng, volume=150, rt_mid=0.5, distance=2.0)
    rir = D.simulate_rir(p, SR, n_cal=0)
    assert rir[0] == pytest.approx(1.0)
    assert np.argmax(np.abs(rir[:200])) == 0


def test_room_keeps_length_and_alignment():
    x = _signal()
    p = D.sample_room(np.random.default_rng(2), volume=100, rt_mid=0.4, distance=1.5)
    y = D.apply_room(x, SR, p | {})
    assert len(y) == len(x)
    assert D.estimate_lag(y, x) == 0


def test_mic_no_clamp_and_aligned():
    x = _signal() * 5  # peaks well above 1
    p = D.sample_mic(np.random.default_rng(3), severity=1.0)
    y = D.apply_mic(x, SR, p)
    assert np.abs(y).max() > 1.5
    assert D.estimate_lag(y, x) == 0


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_dyn_limits_and_aligned():
    x = _signal()
    p = D.sample_dyn(np.random.default_rng(4), severity=1.0)
    y = D.apply_dyn(x, SR, p)
    assert len(y) == len(x)
    assert np.abs(y).max() <= 10 ** (-0.3 / 20) + 1e-3
    assert abs(D.estimate_lag(y, x)) <= 1


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
@pytest.mark.parametrize("codec_sr", [44100, 48000])
def test_codec_aligned(codec_sr):
    x = _signal()
    try:
        y = D.aac_roundtrip(x, SR, 64, codec_sr)
    except Exception:
        pytest.skip("aac_at encoder unavailable (macOS only)")
    assert len(y) == len(x)
    assert D.estimate_lag(y, x) == 0


def test_params_reproducible():
    a = D.sample_mic(np.random.default_rng(7))
    b = D.sample_mic(np.random.default_rng(7))
    assert a == b
    x = _signal()
    assert np.array_equal(D.apply_mic(x, SR, a), D.apply_mic(x, SR, b))


def test_shift_no_wraparound():
    y = np.arange(1, 6, dtype=np.float32)
    assert D.shift(y, 2).tolist() == [0, 0, 1, 2, 3]
    assert D.shift(y, -2).tolist() == [3, 4, 5, 0, 0]


# --- phone-general stages (2026-11-15) ---------------------------------------------------------
HAVE_IRS = bool(D.list_phones())


@pytest.mark.skipif(not HAVE_IRS, reason="POLIPHONE IRs not on disk")
def test_phone_ir_aligned_and_unit_gain():
    x = _signal()
    for ph in D.list_phones()[:5]:
        y = D.apply_mic(x, SR, {"phone": ph, "peaks": [], "self_noise_db": -200, "noise_seed": 0})
        assert len(y) == len(x)
        assert abs(D.estimate_lag(D._hp(y, SR), D._hp(x, SR))) <= 2


def test_phone_split_is_disjoint():
    cfg = D.load_config()
    held = set(cfg["mic"]["phone_ir"]["test_phones"])
    seen = {"train": set(), "test": set()}
    rng = np.random.default_rng(0)
    for split in seen:
        for _ in range(200):
            ph = D.sample_mic(
                rng,
                cfg=cfg,
                phones=[p for p in D.list_phones(cfg) if (p in held) == (split == "test")],
            )["phone"]
            if ph:
                seen[split].add(ph)
    assert not seen["train"] & held
    if HAVE_IRS:
        assert seen["test"] <= held and seen["test"]


def test_bandlimit_cuts_above_cutoff():
    from scipy.signal import welch

    x = np.random.default_rng(5).standard_normal(SR * 3).astype(np.float32)
    p = {
        "phone": None,
        "hpf_hz": None,
        "peaks": [],
        "lowpass_hz": 8000.0,
        "self_noise_db": -200,
        "noise_seed": 0,
    }
    y = D.apply_mic(x, SR, p)
    f, pxx = welch(y, SR, nperseg=4096)
    assert 10 * np.log10(pxx[f > 12000].mean() / pxx[f < 4000].mean()) < -40
    assert D.estimate_lag(y, x) == 0


def test_mic_clip_bounds():
    x = _signal()
    p = D.sample_mic(np.random.default_rng(6), cfg=D.load_config(), phones=[])
    p["clip"] = {"drive_db": 9.0, "soft": False}
    assert np.abs(D.apply_mic(x, SR, p)).max() <= 1.0


def test_gate_zeroes_quiet_frames():
    x = (np.random.default_rng(8).standard_normal(SR * 3) * 0.3).astype(np.float32)
    x[SR : 2 * SR] *= 1e-3  # quiet second
    y = D.apply_gate(x, SR, thresh_db=-30)
    assert np.abs(y[int(1.1 * SR) : int(1.9 * SR)]).max() == 0
    assert np.allclose(y[: int(0.9 * SR)], x[: int(0.9 * SR)])


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_denoise_aligned():
    x = _signal()
    y = D.apply_dsp(x, SR, {"denoise_db": 15.0, "gate_db": None})
    assert len(y) == len(x)
    assert abs(D.estimate_lag(D._hp(y, SR), D._hp(x, SR))) <= 1


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
@pytest.mark.parametrize(
    "p",
    [
        {"kind": "aac", "encoder": "aac", "kbps": 48, "codec_sr": 48000, "reshare_kbps": 96},
        {"kind": "opus", "kbps": 32, "codec_sr": 44100, "reshare_kbps": None},
    ],
)
def test_codec_kinds_aligned(p):
    x = _signal()
    y = D.apply_codec(x, SR, p)
    assert len(y) == len(x)
    assert D.estimate_lag(D._hp(y, SR), D._hp(x, SR)) == 0


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_full_chain_from_config():
    x = _signal(seconds=4)
    rng = np.random.default_rng(11)
    for _ in range(3):
        params = D.sample_params(rng)
        y = D.degrade(x, SR, params)  # raises if any stage after the room shifts the signal
        assert len(y) == len(x) and np.isfinite(y).all()
