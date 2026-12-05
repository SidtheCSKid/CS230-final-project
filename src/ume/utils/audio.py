"""Audio I/O helpers.

Waveforms are float32 torch tensors shaped (channels, samples). The sample rate always
travels alongside the waveform. Nothing here guesses it.
"""

from __future__ import annotations

from pathlib import Path

import soundfile as sf
import torch
import torchaudio.functional as AF


def load(path: str | Path, sr: int | None = None, mono: bool = True) -> tuple[torch.Tensor, int]:
    """Load an audio file.

    Args:
        path: file to read.
        sr: if given, resample to this rate. If None, keep the file's native rate.
        mono: average channels down to one.

    Returns:
        (waveform of shape (channels, samples), sample rate)
    """
    data, file_sr = sf.read(str(path), dtype="float32", always_2d=True)  # (samples, channels)
    wav = torch.from_numpy(data.T.copy())
    if mono and wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr is not None and sr != file_sr:
        wav = resample(wav, file_sr, sr)
        file_sr = sr
    return wav, file_sr


def save(path: str | Path, wav: torch.Tensor, sr: int) -> None:
    """Write a (channels, samples) or (samples,) waveform as 32-bit float audio."""
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav.detach().cpu().numpy().T, sr, subtype="FLOAT")


def resample(wav: torch.Tensor, orig_sr: int, new_sr: int) -> torch.Tensor:
    """Resample along the last dimension (band-limited sinc interpolation)."""
    if orig_sr == new_sr:
        return wav
    return AF.resample(wav, orig_freq=orig_sr, new_freq=new_sr)
