"""Degradation pipeline stages (`deg_v1`; ranges and probabilities in
configs/deg_v1.yaml). Scope: phone recordings in general, small rooms.

Stages, in physical order:
  room   (D2)  simulated small room, pyroomacoustics shoebox, per-octave RT60 calibrated
  mic    (D4)  POLIPHONE phone IR (or a parametric response), extra low cut, HF peaks/dips,
               ~8 kHz band limit, notch, self-noise, mic/ADC overload clipping
  dsp          phone processing: noise-suppression artifacts (ffmpeg afftdn), quiet-passage gating
  dyn    (D5)  drive + compressor + limiter (ffmpeg acompressor/alimiter)
  codec  (D7)  AAC (Apple `aac_at` or ffmpeg `aac`) or Opus round-trip, optional second AAC pass
Not here: crowd noise (dropped 2026-11-15), FINALLY effects (D6, not implemented).

All signals are mono float32 numpy arrays at the clean signal's sample rate. Every stage returns a
signal of the same length that is sample-aligned with its input (the room stage aligns the direct
path to sample 0), so the clean input stays a valid target. Parameters are plain dicts so they can
be logged as JSON and replayed. `sample_params` draws one example's parameters from the config.
"""

from __future__ import annotations

import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
import yaml
from scipy.signal import correlate, fftconvolve

OCTAVES = [125, 250, 500, 1000, 2000, 4000, 8000]
C_SOUND = 343.0


# --------------------------------------------------------------------------------------------
# D2 room
# --------------------------------------------------------------------------------------------
def room_dims(volume: float, rng: np.random.Generator) -> list[float]:
    """Shoebox dimensions for a volume: height 2.4-4 m (scaled with volume), L/W ratio 1-1.8."""
    h = float(np.clip(2.4 + 1.6 * (np.log(volume / 40) / np.log(800 / 40)), 2.4, 4.0))
    ratio = float(rng.uniform(1.0, 1.8))
    w = (volume / h / ratio) ** 0.5
    return [w * ratio, w, h]


def band_rt60(rt_mid: float, lf_ratio: float, hf_ratio: float) -> list[float]:
    """Per-octave RT60: lf_ratio at 125 Hz, 1 at 500-1000 Hz, hf_ratio at 4-8 kHz (log-interp)."""
    anchors = {125: lf_ratio, 500: 1.0, 1000: 1.0, 4000: hf_ratio, 8000: hf_ratio}
    xs = np.log2(list(anchors))
    ys = np.log(list(anchors.values()))
    return [float(rt_mid * np.exp(np.interp(np.log2(f), xs, ys))) for f in OCTAVES]


def _band_t30(rir: np.ndarray, sr: int, f: float) -> float:
    import pyroomacoustics as pra
    from scipy.signal import butter, sosfilt

    sos = butter(4, [f / 2**0.5, min(f * 2**0.5, 0.45 * sr)], btype="band", fs=sr, output="sos")
    return float(pra.experimental.measure_rt60(sosfilt(sos, rir), fs=sr, decay_db=30))


def _rir_once(p: dict, sr: int, alpha: list[float], max_order: int) -> np.ndarray:
    import pyroomacoustics as pra

    mat = pra.Material(energy_absorption={"coeffs": alpha, "center_freqs": OCTAVES})
    room = pra.ShoeBox(
        p["dims"],
        fs=sr,
        materials=mat,
        max_order=max_order,
        air_absorption=True,
        use_rand_ism=True,
        max_rand_disp=0.05,
    )
    room.add_source(p["src"])
    room.add_microphone(p["mic"])
    room.compute_rir()
    return np.asarray(room.rir[0][0], dtype=np.float64)


CAL_BANDS = [
    250,
    500,
    1000,
    2000,
    4000,
]  # bands measured for calibration (125/8k follow neighbours)


def simulate_rir(p: dict, sr: int, n_cal: int = 3) -> np.ndarray:
    """Room impulse response with the direct path at sample 0 and direct-path amplitude 1.

    Absorption per octave starts from Sabine (alpha = 0.161 V / (S RT)). The shoebox image-source
    model decays slower than Sabine predicts (measured locally 2026-11-15: 1.2-1.7x too long), so
    alpha is rescaled per band by measured/target T30 for `n_cal` rounds. Image order is set from
    the longest band RT via pyroomacoustics.inverse_sabine, capped at 100.
    """
    import pyroomacoustics as pra

    L, W, H = p["dims"]
    surface = 2 * (L * W + L * H + W * H)
    volume = L * W * H
    target = p["rt60_bands"]
    alpha = [float(np.clip(0.161 * volume / (surface * rt), 0.01, 0.99)) for rt in target]
    _, max_order = pra.inverse_sabine(max(target), p["dims"])
    max_order = int(min(max_order, 100))
    for it in range(n_cal + 1):
        rir = _rir_once(p, sr, alpha, max_order)
        if it == n_cal:
            break
        meas = {f: _band_t30(rir, sr, f) for f in CAL_BANDS}
        ratio = []
        for f in OCTAVES:
            g = f if f in meas else min(CAL_BANDS, key=lambda b: abs(np.log2(b / f)))
            ratio.append(meas[g] / target[OCTAVES.index(g)])
        if max(abs(r - 1) for r in ratio) < 0.1:
            break
        alpha = [float(np.clip(a * r, 0.01, 0.99)) for a, r in zip(alpha, ratio, strict=True)]
    p["alpha"] = alpha
    p["max_order_used"] = max_order
    # direct path: pyroomacoustics delays everything by half its fractional-delay filter
    dist = float(np.linalg.norm(np.subtract(p["src"], p["mic"])))
    expected = int(round(dist / C_SOUND * sr)) + pra.constants.get("frac_delay_length") // 2
    lo, hi = max(expected - 8, 0), expected + 9
    onset = lo + int(np.argmax(np.abs(rir[lo:hi])))
    rir = rir[onset:]
    return (rir / rir[0]).astype(np.float32)


def sample_room(
    rng: np.random.Generator,
    *,
    volume=None,
    rt_mid=None,
    distance=None,
    lf_ratio=None,
    hf_ratio=None,
) -> dict:
    """Sample room parameters (spec D2 ranges). Any argument given overrides the random draw."""
    volume = volume if volume is not None else float(np.exp(rng.uniform(np.log(40), np.log(800))))
    rt_mid = rt_mid if rt_mid is not None else float(rng.uniform(0.3, 1.0))
    lf_ratio = lf_ratio if lf_ratio is not None else float(rng.uniform(1.0, 2.0))
    hf_ratio = hf_ratio if hf_ratio is not None else float(rng.uniform(0.6, 1.0))
    distance = distance if distance is not None else float(rng.uniform(1.0, 4.0))
    dims = room_dims(volume, rng)
    # place source (band) and mic (phone) at ear/stand height, at the requested distance
    for _ in range(200):
        src = [
            rng.uniform(0.5, dims[0] - 0.5),
            rng.uniform(0.5, dims[1] - 0.5),
            rng.uniform(1.0, 1.6),
        ]
        ang = rng.uniform(0, 2 * np.pi)
        mic = [
            src[0] + distance * np.cos(ang),
            src[1] + distance * np.sin(ang),
            rng.uniform(1.0, 1.6),
        ]
        if 0.3 < mic[0] < dims[0] - 0.3 and 0.3 < mic[1] < dims[1] - 0.3:
            break
    else:  # room too small for that distance: shrink distance to fit
        distance = min(distance, 0.8 * min(dims[:2]) / 2)
        src = [dims[0] / 2 - distance / 2, dims[1] / 2, 1.3]
        mic = [dims[0] / 2 + distance / 2, dims[1] / 2, 1.3]
    rt_bands = band_rt60(rt_mid, lf_ratio, hf_ratio)
    return {
        "volume": volume,
        "dims": [float(d) for d in dims],
        "rt60_mid": rt_mid,
        "lf_ratio": lf_ratio,
        "hf_ratio": hf_ratio,
        "rt60_bands": rt_bands,
        "distance": float(np.linalg.norm(np.subtract(src, mic))),
        "src": [float(v) for v in src],
        "mic": [float(v) for v in mic],
    }


def apply_room(x: np.ndarray, sr: int, p: dict) -> np.ndarray:
    rir = simulate_rir(p, sr)
    return fftconvolve(x, rir)[: len(x)].astype(np.float32)


# --------------------------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------------------------
REPO = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPO / "configs" / "deg_v1.yaml"


@lru_cache(maxsize=4)
def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text())


def _loguniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


# --------------------------------------------------------------------------------------------
# D4 phone mic (POLIPHONE IR or parametric) + analog/ADC overload
# --------------------------------------------------------------------------------------------
def list_phones(cfg: dict | None = None) -> list[str]:
    cfg = cfg or load_config()
    d = REPO / cfg["mic"]["phone_ir"]["dir"]
    return sorted(f.stem[3:] for f in d.glob("IR_*.npy"))


@lru_cache(maxsize=64)
def load_phone_ir(name: str, sr: int, ir_dir: str) -> np.ndarray:
    """POLIPHONE IR (44.1 kHz, 3000 samples, main peak mid-buffer), resampled to sr, gain-normalized
    so the 500 Hz-2 kHz band is 0 dB. Returned with the peak index as the first element's offset:
    use with `apply_phone_ir`, which removes that offset."""
    from scipy.signal import freqz, resample_poly

    h = np.load(Path(ir_dir) / f"IR_{name}.npy", allow_pickle=False).astype(np.float64)
    if sr != 44100:
        g = np.gcd(sr, 44100)
        h = resample_poly(h, sr // g, 44100 // g)
    w, H = freqz(h, worN=4096, fs=sr)
    ref = np.median(np.abs(H[(w > 500) & (w < 2000)]))
    return (h / ref).astype(np.float64)


def ir_delay(h: np.ndarray, sr: int) -> int:
    """Bulk delay of an IR = peak of the IR band-passed to 1-4 kHz (samples), i.e. exactly what the
    1-4 kHz cross-correlation check in `degrade` measures. POLIPHONE IRs are dispersive: group
    delay differs by ~7-13 samples between 1-4 kHz and 8-16 kHz (measured locally 2026-11-15), so
    no single shift aligns every band. 1-4 kHz is where most musical energy above the bass sits."""
    return int(np.argmax(np.abs(_hp(h, sr))))


def apply_phone_ir(x: np.ndarray, h: np.ndarray, sr: int) -> np.ndarray:
    """Convolve and remove the IR's bulk delay (`ir_delay`) so the output stays aligned with the
    input in the 1-4 kHz band. Samples before that delay act non-causally, fine offline."""
    k = ir_delay(h, sr)
    y = fftconvolve(x, h)
    return y[k : k + len(x)]


def sample_mic(
    rng: np.random.Generator,
    severity: float | None = None,
    cfg: dict | None = None,
    phones: list[str] | None = None,
) -> dict:
    """Random phone-mic parameters from cfg["mic"].

    severity (0-1) gives the parametric-only variant used by the realism-test sweep; None draws
    everything from the config. `phones` restricts which POLIPHONE phones may be drawn (split).
    """
    c = (cfg or load_config())["mic"]
    if severity is not None:  # legacy fixed-severity sweep: parametric, no IR, no overload
        s = severity
        use_ir, extra, lowpass, notch, clip = False, s >= 0.5, False, s >= 0.9, None
        peak_db = c["parametric"]["hf_peak_db"] * s
    else:
        s = None
        use_ir = bool(phones) and rng.uniform() < c["phone_ir"]["p"]
        extra = rng.uniform() < c["extra_hpf"]["p"]
        lowpass = rng.uniform() < c["bandlimit"]["p"]
        notch = rng.uniform() < c["notch"]["p"]
        peak_db = c["jitter_db"] if use_ir else c["parametric"]["hf_peak_db"]
        clip = None
        if rng.uniform() < c["clip"]["p"]:
            clip = {
                "drive_db": float(rng.uniform(*c["clip"]["drive_db"])),
                "soft": bool(rng.uniform() < c["clip"]["soft_p"]),
            }
    n_peaks = int(rng.integers(2, 4))
    lo_hz, hi_hz = c["extra_hpf"]["hz"]
    return {
        "phone": str(rng.choice(phones)) if use_ir else None,
        "hpf_hz": None if use_ir else float(rng.uniform(*c["parametric"]["hpf_hz"])),
        "extra_hpf_hz": (
            float(lo_hz + (hi_hz - lo_hz) * s) if s is not None else _loguniform(rng, lo_hz, hi_hz)
        )
        if extra
        else None,
        "peaks": [
            {
                "f": _loguniform(rng, 8000, 16000),
                "gain_db": float(rng.choice([-1, 1]) * peak_db * rng.uniform(0.5, 1.0)),
                "q": float(rng.uniform(1, 4)),
            }
            for _ in range(n_peaks)
        ],
        "lowpass_hz": float(rng.uniform(*c["bandlimit"]["hz"])) if lowpass else None,
        "notch": {
            "f": float(rng.uniform(*c["notch"]["hz"])),
            "gain_db": float(
                -(c["notch"]["depth_db"][0] + 15 * s)
                if s is not None
                else -rng.uniform(*c["notch"]["depth_db"])
            ),
            "q": 8.0,
        }
        if notch
        else None,
        "self_noise_db": float(rng.uniform(*c["self_noise_db"])),
        "noise_seed": int(rng.integers(2**31)),
        "clip": clip,
    }


def _rbj(kind: str, f0: float, sr: int, q: float, gain_db: float = 0.0):
    """Biquad coefficients from the RBJ Audio EQ Cookbook (highpass, peaking). Returns (b, a)."""
    w0 = 2 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2 * q)
    cw = np.cos(w0)
    if kind == "highpass":
        b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == "peaking":
        A = 10 ** (gain_db / 40)
        b = [1 + alpha * A, -2 * cw, 1 - alpha * A]
        a = [1 + alpha / A, -2 * cw, 1 - alpha / A]
    else:
        raise ValueError(kind)
    return np.array(b) / a[0], np.array(a) / a[0]


def apply_mic(x: np.ndarray, sr: int, p: dict, cfg: dict | None = None) -> np.ndarray:
    """Phone IR or parametric response, then extra HPF, HF peaks, band limit, notch, self-noise,
    overload clipping. IIR filters run without clamping (torchaudio's biquads clip to [-1, 1]).
    High-passes are causal (phone-like low-frequency phase shift); the band limit is zero-phase."""
    from scipy.signal import butter, lfilter, sosfiltfilt

    y = x.astype(np.float64)
    if p.get("phone"):
        ir_dir = str(REPO / (cfg or load_config())["mic"]["phone_ir"]["dir"])
        y = apply_phone_ir(y, load_phone_ir(p["phone"], sr, ir_dir), sr)
    filters = [("highpass", p["hpf_hz"], 0.707, 0.0)] if p.get("hpf_hz") else []
    if p.get("extra_hpf_hz"):
        filters.append(("highpass", p["extra_hpf_hz"], 0.707, 0.0))
    filters += [("peaking", pk["f"], pk["q"], pk["gain_db"]) for pk in p["peaks"]]
    if p.get("notch"):
        filters.append(("peaking", p["notch"]["f"], p["notch"]["q"], p["notch"]["gain_db"]))
    for kind, f0, q, g in filters:
        if f0 < 0.45 * sr:
            b, a = _rbj(kind, f0, sr, q, g)
            y = lfilter(b, a, y)
    if p.get("lowpass_hz"):
        y = sosfiltfilt(butter(8, p["lowpass_hz"], fs=sr, output="sos"), y)
    rms = float(np.sqrt(np.mean(y**2)) + 1e-12)
    noise = np.random.default_rng(p["noise_seed"]).standard_normal(len(y))
    y = y + noise * rms * 10 ** (p["self_noise_db"] / 20)
    if p.get("clip"):
        y = y * (10 ** (p["clip"]["drive_db"] / 20) / (np.max(np.abs(y)) + 1e-12))
        y = np.tanh(y) if p["clip"]["soft"] else np.clip(y, -1.0, 1.0)
    return y.astype(np.float32)


# --------------------------------------------------------------------------------------------
# phone DSP: noise suppression, gating (new for phones in general; parameters unverified)
# --------------------------------------------------------------------------------------------
def sample_dsp(rng: np.random.Generator, cfg: dict | None = None) -> dict | None:
    c = (cfg or load_config())["dsp"]
    p = {
        "denoise_db": float(rng.uniform(*c["denoise"]["nr_db"]))
        if rng.uniform() < c["denoise"]["p"]
        else None,
        "gate_db": float(rng.uniform(*c["gate"]["thresh_db"]))
        if rng.uniform() < c["gate"]["p"]
        else None,
    }
    return p if any(v is not None for v in p.values()) else None


def apply_gate(
    x: np.ndarray, sr: int, thresh_db: float, frame_s: float = 0.02, ramp_s: float = 0.005
) -> np.ndarray:
    """Zero frames whose RMS is `thresh_db` below the loud (95th percentile) frame level, with short
    linear ramps. Mimics phones that gate non-speech frames (POLIPHONE Sec. IV, Moto G9 Power)."""
    n = max(int(frame_s * sr), 1)
    m = len(x) // n
    rms = np.sqrt(np.mean(x[: m * n].reshape(m, n) ** 2, axis=1) + 1e-20)
    ref = np.percentile(rms, 95)
    keep = (20 * np.log10(rms / ref) > thresh_db).astype(np.float64)
    g = np.repeat(keep, n)
    g = np.concatenate([g, np.full(len(x) - len(g), keep[-1] if m else 1.0)])
    r = max(int(ramp_s * sr), 1)
    g = np.convolve(np.pad(g, (r, r), mode="edge"), np.ones(r) / r, mode="same")[r:-r]
    return (x * g).astype(np.float32)


@lru_cache(maxsize=8)
def _afftdn_delay(sr: int) -> int:
    """ffmpeg afftdn delays its output by a fixed block latency and does not compensate
    (1102 samples at 44.1 kHz, measured locally 2026-11-15). Measured once per rate with an
    impulse."""
    x = np.zeros(sr, np.float32)
    x[sr // 2] = 1.0
    y = _ffmpeg_filter(x, sr, "afftdn=nr=10:nf=-50")
    return int(np.argmax(np.abs(y))) - sr // 2


def apply_dsp(x: np.ndarray, sr: int, p: dict) -> np.ndarray:
    y = x
    if p.get("denoise_db") is not None:
        k = _afftdn_delay(sr)
        z = np.concatenate([y, np.zeros(k, np.float32)]).astype(np.float32)
        z = _ffmpeg_filter(z, sr, f"afftdn=nr={p['denoise_db']:.2f}:nf=-50:tn=1")
        y = z[k : k + len(x)]
    if p.get("gate_db") is not None:
        y = apply_gate(y, sr, p["gate_db"])
    return y.astype(np.float32)


# --------------------------------------------------------------------------------------------
# D5 level and dynamics (ffmpeg)
# --------------------------------------------------------------------------------------------
def sample_dyn(
    rng: np.random.Generator, severity: float | None = None, cfg: dict | None = None
) -> dict:
    s = rng.uniform(0, 1) if severity is None else severity
    lim = (
        -0.3
        if severity is not None
        else float(rng.uniform(*(cfg or load_config())["dyn"]["limit_dbfs"]))
    )
    return {
        "drive_db": float(12 * s),  # peaks pushed this far over full scale before limiting
        "ratio": float(2 + 6 * s),
        "attack_ms": float(np.exp(np.interp(s, [0, 1], np.log([50, 1])))),
        "release_ms": float(np.exp(np.interp(s, [0, 1], np.log([2000, 100])))),
        "threshold_over_rms_db": float(6 - 6 * s),  # compressor threshold relative to signal RMS
        "limit_dbfs": lim,
    }


def _ffmpeg_filter(x: np.ndarray, sr: int, af: str) -> np.ndarray:
    with tempfile.TemporaryDirectory() as d:
        i, o = Path(d) / "i.wav", Path(d) / "o.wav"
        sf.write(i, x, sr, subtype="FLOAT")
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(i), "-af", af, "-c:a", "pcm_f32le", str(o)],
            check=True,
        )
        y, _ = sf.read(o, dtype="float32")
    return _fit_length(y, len(x))


def apply_dyn(x: np.ndarray, sr: int, p: dict) -> np.ndarray:
    peak = float(np.max(np.abs(x)) + 1e-12)
    x = x * (10 ** (p["drive_db"] / 20) / peak)  # peak at +drive dBFS
    rms = float(np.sqrt(np.mean(x**2)) + 1e-12)
    thr = float(np.clip(rms * 10 ** (p["threshold_over_rms_db"] / 20), 0.000976563, 1.0))
    lim = 10 ** (p["limit_dbfs"] / 20)
    # acompressor passes floats >1.0 unchanged (checked locally 2026-11-15). alimiter: latency=1
    # removes its lookahead delay, level=0 turns off auto-levelling (checked locally 2026-11-14).
    af = (
        f"acompressor=threshold={thr:.6f}:ratio={p['ratio']:.3f}:attack={p['attack_ms']:.3f}:"
        f"release={p['release_ms']:.3f}:makeup=1,"
        f"alimiter=limit={lim:.5f}:attack=5:release=50:latency=1:level=0"
    )
    return _ffmpeg_filter(x.astype(np.float32), sr, af).astype(np.float32)


# --------------------------------------------------------------------------------------------
# D7 codec
# --------------------------------------------------------------------------------------------
LEGACY_PATHS = {"camera": (60, 110), "voice_memos": (56, 72)}  # realism-test sweep (iPhone)


def sample_codec(
    rng: np.random.Generator, path: str | None = None, cfg: dict | None = None
) -> dict:
    """kind = aac | opus | lossless. `path` = camera/voice_memos gives the old iPhone settings."""
    c = (cfg or load_config())["codec"]
    p = {"codec_sr": int(rng.choice(c["codec_sr"])), "reshare_kbps": None}
    if path in LEGACY_PATHS:
        lo, hi = LEGACY_PATHS[path]
        return p | {"kind": "aac", "encoder": "aac_at", "kbps": int(rng.integers(lo, hi + 1))}
    kinds = list(c["weights"])
    kind = str(path or rng.choice(kinds, p=np.array([c["weights"][k] for k in kinds])))
    p["kind"] = kind
    if kind == "aac":
        p["kbps"] = int(round(_loguniform(rng, *c["aac"]["kbps"])))
        p["encoder"] = str(rng.choice(c["aac"]["encoders"]))
    elif kind == "opus":
        p["kbps"] = int(round(_loguniform(rng, *c["opus"]["kbps"])))
    if kind != "lossless" and rng.uniform() < c["reshare"]["p"]:
        p["reshare_kbps"] = int(rng.integers(c["reshare"]["kbps"][0], c["reshare"]["kbps"][1] + 1))
    return p


def codec_roundtrip(
    x: np.ndarray, sr: int, encoder: str, kbps: int, codec_sr: int, ext: str
) -> np.ndarray:
    """Encode into a container (.m4a / .opus), decode back to sr. The container carries the
    encoder delay (AAC priming, Opus pre-skip), so ffmpeg trims it: lag 0 (checked locally)."""
    with tempfile.TemporaryDirectory() as d:
        i, m, o = Path(d) / "i.wav", Path(d) / f"c.{ext}", Path(d) / "o.wav"
        sf.write(i, x, sr, subtype="FLOAT")
        enc = ["ffmpeg", "-v", "error", "-y", "-i", str(i)]
        if ext != "opus":  # libopus always runs at 48 kHz internally
            enc += ["-ar", str(codec_sr)]
        enc += ["-c:a", encoder, "-b:a", f"{kbps}k", str(m)]
        subprocess.run(enc, check=True)
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                str(m),
                "-ar",
                str(sr),
                "-c:a",
                "pcm_f32le",
                str(o),
            ],
            check=True,
        )
        y, _ = sf.read(o, dtype="float32")
    return _fit_length(y, len(x))


def aac_roundtrip(
    x: np.ndarray, sr: int, kbps: int, codec_sr: int, encoder: str = "aac_at"
) -> np.ndarray:
    return codec_roundtrip(x, sr, encoder, kbps, codec_sr, "m4a")


def apply_codec(x: np.ndarray, sr: int, p: dict) -> np.ndarray:
    kind = p.get("kind", "lossless" if p.get("path") == "lossless" else "aac")
    if kind == "lossless":
        return x
    if kind == "opus":
        y = codec_roundtrip(x, sr, "libopus", p["kbps"], 48000, "opus")
    else:
        y = aac_roundtrip(x, sr, p["kbps"], p["codec_sr"], p.get("encoder", "aac_at"))
    if p.get("reshare_kbps"):
        y = aac_roundtrip(y, sr, p["reshare_kbps"], 44100, "aac")
    return y


# --------------------------------------------------------------------------------------------
# full parameter draw
# --------------------------------------------------------------------------------------------
def sample_params(rng: np.random.Generator, cfg: dict | None = None, split: str = "train") -> dict:
    """One example's parameters from the config. split='test' draws only the held-out phones;
    any other split draws only the rest."""
    cfg = cfg or load_config()
    held = set(cfg["mic"]["phone_ir"]["test_phones"])
    phones = [ph for ph in list_phones(cfg) if (ph in held) == (split == "test")]
    r = cfg["room"]
    return {
        "room": sample_room(
            rng,
            volume=_loguniform(rng, *r["volume_m3"]),
            rt_mid=float(rng.uniform(*r["rt60_mid_s"])),
            distance=float(rng.uniform(*r["distance_m"])),
            lf_ratio=float(rng.uniform(*r["lf_ratio"])),
            hf_ratio=float(rng.uniform(*r["hf_ratio"])),
        )
        if rng.uniform() < r["p"]
        else None,
        "mic": sample_mic(rng, cfg=cfg, phones=phones),
        "dsp": sample_dsp(rng, cfg),
        "dyn": sample_dyn(rng, cfg=cfg) if rng.uniform() < cfg["dyn"]["p"] else None,
        "codec": sample_codec(rng, cfg=cfg),
    }


# --------------------------------------------------------------------------------------------
# chain + D8
# --------------------------------------------------------------------------------------------
STAGES = {
    "room": apply_room,
    "mic": apply_mic,
    "dsp": apply_dsp,
    "dyn": apply_dyn,
    "codec": apply_codec,
}
ORDER = ["room", "mic", "dsp", "dyn", "codec"]


def degrade(x: np.ndarray, sr: int, params: dict, check: bool = True, tol: int = 16) -> np.ndarray:
    """Apply the stages present in `params` (keys from ORDER) in physical order.

    The room stage is aligned by construction (direct path at sample 0). Every later stage must not
    move the signal: with check=True its output is cross-correlated against its own input and a
    stage that shifts by more than `tol` samples raises. Default 16 (0.36 ms at 44.1 kHz): on
    white noise every stage measures within 1-2 samples, but on tonal music the correlation peak is
    ambiguous and dispersive phone IRs tip it by up to ~10 samples (measured locally 2026-11-15,
    11 of 60 draws on RWC_J016). The bugs this catches were 100-1100 samples.

    The check runs in the 1-4 kHz band: the mic stage's causal high-passes add real (phone-like)
    phase delay at low frequencies, about 1 ms near a 150 Hz corner, and phone IRs are dispersive
    above 4 kHz (see `ir_delay`), either of which would pull a broadband peak.
    (Correlating the final output against the clean input is unreliable: with negative DRR the
    peak can land on a reflection.)
    """
    y = x.astype(np.float32)
    for name in ORDER:
        if params.get(name) is None:
            continue
        z = STAGES[name](y, sr, params[name])
        if check and name != "room":
            lag = estimate_lag(_hp(z, sr), _hp(y, sr))
            if abs(lag) > tol:
                raise RuntimeError(f"stage {name} shifted the signal by {lag} samples")
        y = z
    return y


def _hp(x: np.ndarray, sr: int, band: tuple[float, float] = (1000.0, 4000.0)) -> np.ndarray:
    """Zero-phase band-pass used for alignment checks (default 1-4 kHz, see `ir_delay`)."""
    from scipy.signal import butter, sosfiltfilt

    return sosfiltfilt(butter(4, band, btype="band", fs=sr, output="sos"), x)


def estimate_lag(y: np.ndarray, x: np.ndarray, max_lag: int = 2048) -> int:
    """Lag of y relative to x (positive = y late), from the cross-correlation peak."""
    n = min(len(x), len(y))
    c = correlate(y[:n], x[:n], mode="full", method="fft")
    mid = n - 1
    win = c[mid - max_lag : mid + max_lag + 1]
    return int(np.argmax(np.abs(win)) - max_lag)


def shift(y: np.ndarray, k: int) -> np.ndarray:
    """Shift right by k samples (left if negative), zero-padding; no wrap-around."""
    out = np.zeros_like(y)
    if k >= 0:
        out[k:] = y[: len(y) - k]
    else:
        out[: len(y) + k] = y[-k:]
    return out


def _fit_length(y: np.ndarray, n: int) -> np.ndarray:
    y = y.mean(axis=1) if y.ndim == 2 else y
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


def loudness_normalize(x: np.ndarray, sr: int, lufs: float = -23.0) -> tuple[np.ndarray, float]:
    """Scale to a target integrated loudness (ITU-R BS.1770 via torchaudio). Returns (y, gain)."""
    cur = float(AF.loudness(torch.from_numpy(x.astype(np.float32))[None], sr))
    g = 10 ** ((lufs - cur) / 20)
    return (x * g).astype(np.float32), g
