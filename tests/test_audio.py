import math

import torch

from ume.utils import audio


def sine(sr: int, freq: float = 440.0, seconds: float = 0.5) -> torch.Tensor:
    t = torch.arange(int(sr * seconds)) / sr
    return (0.5 * torch.sin(2 * math.pi * freq * t)).unsqueeze(0)


def test_save_load_roundtrip(tmp_path):
    wav = sine(16000)
    path = tmp_path / "x.wav"
    audio.save(path, wav, 16000)
    loaded, sr = audio.load(path)
    assert sr == 16000
    assert loaded.shape == wav.shape
    assert torch.allclose(loaded, wav, atol=1e-6)


def test_load_resamples(tmp_path):
    path = tmp_path / "x.wav"
    audio.save(path, sine(48000), 48000)
    loaded, sr = audio.load(path, sr=16000)
    assert sr == 16000
    assert loaded.shape == (1, 8000)


def test_load_mono_downmix(tmp_path):
    stereo = torch.cat([sine(16000), sine(16000, freq=220.0)], dim=0)
    path = tmp_path / "s.wav"
    audio.save(path, stereo, 16000)
    loaded, _ = audio.load(path, mono=True)
    assert loaded.shape[0] == 1
    assert torch.allclose(loaded, stereo.mean(0, keepdim=True), atol=1e-6)


def test_resample_preserves_tone():
    out = audio.resample(sine(48000, freq=1000.0), 48000, 16000)
    spectrum = torch.fft.rfft(out[0]).abs()
    peak_hz = spectrum.argmax().item() * 16000 / out.shape[-1]
    assert abs(peak_hz - 1000.0) < 5.0
