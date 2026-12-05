"""PANNs Cnn14_DecisionLevelMax: frame-level AudioSet tagger (speech / music / applause / ...).

Port of `Cnn14_DecisionLevelMax` from qiuqiangkong/audioset_tagging_cnn (pytorch/models.py, MIT),
Kong et al. 2020, "PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern
Recognition".
Checkpoint: Zenodo record 3987831, `Cnn14_DecisionLevelMax_mAP=0.385.pth` (CC BY 4.0).

Front end: the checkpoint stores torchlibrosa's DFT conv weights (hann window, n_fft 1024) and the
mel matrix `melW` (513 x 64). We load those tensors and apply them directly (reflect pad n_fft/2 =
torchlibrosa's center=True), so the log-mel matches the original exactly without torchlibrosa.
Log: 10*log10(max(x, amin)) - 10*log10(max(amin, ref)), ref 1.0, amin 1e-10, top_db None.

Inference settings from the PANNs SED demo: 32 kHz, hop 320 (100 frames/s), 64 mel, fmin 50,
fmax 14000 (fmin/fmax are baked into melW). Output here is the segment-wise output, one frame per
32 input frames = 0.32 s (the original upsamples it by repetition, which adds nothing).
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 32000  # model sample rate (Hz)
N_FFT = 1024
HOP = 320
FRAME_S = HOP * 32 / SR  # 0.32 s per output frame


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, 1, 1, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.bn2 = nn.BatchNorm2d(cout)

    def forward(self, x: torch.Tensor, pool: tuple[int, int]) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        return F.avg_pool2d(x, kernel_size=pool)


class Cnn14DecisionLevelMax(nn.Module):
    def __init__(self, classes: int = 527):
        super().__init__()
        self.register_buffer("dft_real", torch.zeros(N_FFT // 2 + 1, 1, N_FFT))
        self.register_buffer("dft_imag", torch.zeros(N_FFT // 2 + 1, 1, N_FFT))
        self.register_buffer("melW", torch.zeros(N_FFT // 2 + 1, 64))
        self.bn0 = nn.BatchNorm2d(64)
        chans = [1, 64, 128, 256, 512, 1024, 2048]
        self.blocks = nn.ModuleList(
            ConvBlock(a, b) for a, b in zip(chans[:-1], chans[1:], strict=True)
        )
        self.fc1 = nn.Linear(2048, 2048)
        self.fc_audioset = nn.Linear(2048, classes)

    def logmel(self, wav: torch.Tensor) -> torch.Tensor:
        """wav (B, samples) at 32 kHz -> (B, 1, T, 64)."""
        x = F.pad(wav[:, None, :], (N_FFT // 2, N_FFT // 2), mode="reflect")
        re = F.conv1d(x, self.dft_real, stride=HOP)
        im = F.conv1d(x, self.dft_imag, stride=HOP)
        power = (re**2 + im**2).transpose(1, 2)  # (B, T, 513)
        mel = power @ self.melW  # (B, T, 64)
        return (10 * torch.log10(mel.clamp(min=1e-10)))[:, None]  # ref 1.0 -> offset 0

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """wav (B, samples) at 32 kHz -> segment-wise probs (B, T/32, 527), one row per 0.32 s."""
        x = self.logmel(wav)
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
        for i, blk in enumerate(self.blocks):
            x = blk(x, (2, 2) if i < 5 else (1, 1))
        x = x.mean(dim=3)  # (B, 2048, T')
        x = F.max_pool1d(x, 3, 1, 1) + F.avg_pool1d(x, 3, 1, 1)
        x = F.relu(self.fc1(x.transpose(1, 2)))
        return torch.sigmoid(self.fc_audioset(x))


def load_panns(ckpt: Path, device: str = "cpu") -> Cnn14DecisionLevelMax:
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)["model"]
    new = {}
    for k, v in sd.items():
        if k == "spectrogram_extractor.stft.conv_real.weight":
            new["dft_real"] = v
        elif k == "spectrogram_extractor.stft.conv_imag.weight":
            new["dft_imag"] = v
        elif k == "logmel_extractor.melW":
            new["melW"] = v
        elif k.startswith("conv_block"):
            n = int(k[len("conv_block")]) - 1
            new[f"blocks.{n}" + k[len("conv_blockN") :]] = v
        else:
            new[k] = v
    m = Cnn14DecisionLevelMax()
    m.load_state_dict(new, strict=True)
    return m.eval().to(device)


@torch.no_grad()
def tag_frames(
    model: Cnn14DecisionLevelMax,
    wav: torch.Tensor,
    sr: int,
    chunk_s: float = 60.0,
    device: str = "cpu",
) -> torch.Tensor:
    """Mono wav (samples,) at `sr` (must equal 32 kHz) -> (n_frames, 527) probs, 0.32 s per frame.

    Runs in chunks of `chunk_s` (a multiple of 0.32 s) with 3.2 s of context on each side, so chunk
    edges don't change the result much.
    """
    assert sr == SR, f"PANNs expects {SR} Hz, got {sr}"
    step = int(round(chunk_s / FRAME_S)) * HOP * 32
    ctx = 10 * HOP * 32
    n_frames = wav.shape[0] // (HOP * 32)
    out = []
    for s in range(0, wav.shape[0], step):
        a, b = max(0, s - ctx), min(wav.shape[0], s + step + ctx)
        seg = wav[a:b]
        if seg.shape[0] < N_FFT:
            break
        p = model(seg[None].to(device))[0].float().cpu()
        f0 = (s - a) // (HOP * 32)
        out.append(p[f0 : f0 + step // (HOP * 32)])
    probs = torch.cat(out)[:n_frames]
    return probs
