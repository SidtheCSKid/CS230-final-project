"""Multi-scale STFT (MS-STFT) discriminator for stage 2 (FINALLY, Babaev et al. 2024).

Ported from EnCodec, facebookresearch/encodec @ 0e2d0aed29362c8e8f52494baf3e6f99056b214f,
`encodec/msstftd.py` (DiscriminatorSTFT, MultiScaleSTFTDiscriminator) and
`encodec/modules/conv.py` (NormConv2d). MIT License, Copyright (c) Meta Platforms, Inc. and
affiliates (LICENSE read 2026-11-21). audiocraft @ 896ec7c4
`audiocraft/adversarial/discriminators/msstftd.py` has the same layer stack.

Changes vs the EnCodec code (behaviour otherwise identical):
- STFT via torch.stft + the window-norm torchaudio applies for `normalized=True`
  (spec / sqrt(sum(window²)); checked against torchaudio 2.11 functional.spectrogram), always in
  fp32 with autocast off (torch.stft has no bf16 kernel). The convs run under the caller's autocast.
- einops rearrange 'b c w t -> b c t w' replaced by transpose(2, 3).
- NormConv2d = torch.nn.utils.parametrizations.weight_norm(Conv2d) (EnCodec uses the old
  torch.nn.utils.weight_norm; same reparametrisation). As in the EnCodec code, the FIRST conv has
  no weight norm (it is built without `norm=`, so NormConv2d's default 'none' applies), although
  the paper (arXiv 2210.13438 Sec. 3.4) says weight norm is applied to the discriminator.

Architecture (EnCodec paper Sec. 3.4 / Fig. 2, code defaults): per scale, complex STFT (real and
imaginary as 2 channels, time × freq) → Conv2d(2→F, 3×9) → 3 × Conv2d(F→F, 3×9, stride (1, 2),
time dilation 1/2/4) → Conv2d(F→F, 3×3) → Conv2d(F→1, 3×3) logits; LeakyReLU 0.2 after every conv
but the last. Feature maps = the 5 post-activation outputs (used by feature matching).
Not conditional: each discriminator scores one signal (FINALLY Sec. 3).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


def _pad2d(kernel: tuple[int, int], dilation: tuple[int, int] = (1, 1)) -> tuple[int, int]:
    return ((kernel[0] - 1) * dilation[0]) // 2, ((kernel[1] - 1) * dilation[1]) // 2


class DiscriminatorSTFT(nn.Module):
    """One STFT sub-discriminator. Input [B, 1, T] audio; returns (logits [B, 1, frames, bins'],
    feature maps list)."""

    def __init__(self, filters: int, n_fft: int, hop: int, win: int | None = None,
                 kernel: tuple[int, int] = (3, 9), dilations: tuple[int, ...] = (1, 2, 4),
                 stride: tuple[int, int] = (1, 2), slope: float = 0.2):  # fmt: skip
        super().__init__()
        self.n_fft, self.hop, self.win = n_fft, hop, win or n_fft
        self.register_buffer("window", torch.hann_window(self.win), persistent=False)
        self.slope = slope
        k2 = (kernel[0], kernel[0])
        self.convs = nn.ModuleList([nn.Conv2d(2, filters, kernel, padding=_pad2d(kernel))])
        for d in dilations:
            self.convs.append(weight_norm(nn.Conv2d(
                filters, filters, kernel, stride=stride, dilation=(d, 1),
                padding=_pad2d(kernel, (d, 1)))))  # fmt: skip
        self.convs.append(weight_norm(nn.Conv2d(filters, filters, k2, padding=_pad2d(k2))))
        self.conv_post = weight_norm(nn.Conv2d(filters, 1, k2, padding=_pad2d(k2)))

    def spec(self, x: torch.Tensor) -> torch.Tensor:
        """[B, 1, T] → [B, 2, frames, bins] (real, imag), fp32, center=False, window-normalised."""
        with torch.autocast(x.device.type, enabled=False):
            z = torch.stft(x.float().reshape(-1, x.shape[-1]), self.n_fft, self.hop, self.win,
                           self.window, center=False, return_complex=True)  # fmt: skip
            z = z / self.window.pow(2.0).sum().sqrt()
            z = torch.stack([z.real, z.imag], dim=1)  # [B, 2, bins, frames]
        return z.transpose(2, 3)  # 'b c w t -> b c t w'

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        z = self.spec(x)
        fmap = []
        for conv in self.convs:
            z = F.leaky_relu(conv(z), self.slope)
            fmap.append(z)
        return self.conv_post(z), fmap


class MultiScaleSTFTDiscriminator(nn.Module):
    """K sub-discriminators, one per (n_fft, hop). forward(x) → (logits list, feature-map lists)."""

    def __init__(self, filters: int = 32, n_ffts: list[int] = (2048, 1024, 512, 256, 128),
                 hops: list[int] | None = None, **kw):  # fmt: skip
        super().__init__()
        hops = list(hops) if hops is not None else [n // 4 for n in n_ffts]  # EnCodec: hop = w/4
        if len(hops) != len(n_ffts):
            raise ValueError(f"{len(n_ffts)} n_ffts but {len(hops)} hops")
        self.discriminators = nn.ModuleList(
            [DiscriminatorSTFT(filters, n, h, **kw) for n, h in zip(n_ffts, hops, strict=True)]
        )

    def forward(self, x: torch.Tensor) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
        logits, fmaps = [], []
        for d in self.discriminators:
            lg, fm = d(x)
            logits.append(lg)
            fmaps.append(fm)
        return logits, fmaps
