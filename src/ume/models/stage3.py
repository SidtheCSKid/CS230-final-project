"""Stage-3 generator (stage 3, option A): the 16 kHz HiFi++ body (S2 weights) plus an
upsampling head that writes 48 kHz audio.

FINALLY (Babaev et al. 2024, App. D.3, Table 9; docs/finally_reference.md "Upsample WaveUNet",
VERIFIED from the paper): "5 levels, channels [128, 128, 128, 128, 256], depth 3, each level
downsamples ×4, extra ×3 upsampling block, 512-feature output head → 48 kHz". The paper gives no
code or kernel sizes; everything below that is not in that sentence is this project's own choice:
- the U-Net reuses this repo's MultiScaleResnet (kernel 5, weight norm, LeakyReLU 0.1, conv
  kernel=stride down, nearest-up + 1×1, concat skips), at the body rate (16 kHz);
- ×3 block = weight-normed ConvTranspose1d(C, C, 9, stride 3, padding 3) (output exactly 3T);
- output head = 1×1 Conv(C → 512) → LeakyReLU → 1×1 Conv(512 → 1), the last conv zero-initialised.
The unofficial inverse-ai FINALLY code (no license) was not used.

Option A: the head also gets the full-band
48 kHz degraded input x48, through zero-initialised 1×1 convs at two places: (a) the polyphase
view of x48 ([B, 3, T]: samples 3t, 3t+1, 3t+2) concatenated with the body output at the U-Net
input, (b) x48 itself added to the 48 kHz feature map after the ×3 block. Output:

    y48 = sinc_up(body(x16)) + head(body(x16), x48)

with sinc_up = torchaudio Resample(16000 → 48000) (sinc_interp_hann, width 6, rolloff 0.99; the
same kernel as ume.utils.audio.resample). Since the head's last conv and both x48 convs start at
zero, step 0 output = the S2 body output resampled to 48 kHz, exactly (tests/test_stage3.py).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.nn.utils.parametrizations import weight_norm

from ume.models.hifipp import LRELU, HiFiPlusPlus, MultiScaleResnet


def _zero_conv(cin: int, cout: int) -> nn.Conv1d:
    c = nn.Conv1d(cin, cout, 1)
    nn.init.zeros_(c.weight)
    nn.init.zeros_(c.bias)
    return c


class UpsampleWaveUNet(nn.Module):
    """16 kHz body output (+ 48 kHz degraded input) → 48 kHz residual [B, 1, 3T]."""

    def __init__(self, widths=(128, 128, 128, 128, 256), depth: int = 3, scale: int = 4,
                 factor: int = 3, out_feat: int = 512, x48_input: bool = True):  # fmt: skip
        super().__init__()
        self.factor, self.x48_input = factor, x48_input
        c = widths[0]
        self.unet = MultiScaleResnet(widths, depth, 1 + (factor if x48_input else 0), c, scale,
                                     dim=1)  # fmt: skip
        self.multiple = self.unet.multiple
        k = 3 * factor  # (T-1)·f - 2p + k = f·T  with p = (k - f) / 2
        self.up = weight_norm(nn.ConvTranspose1d(c, c, k, factor, padding=(k - factor) // 2))
        self.feat = weight_norm(nn.Conv1d(c, out_feat, 1))
        self.out = _zero_conv(out_feat, 1)
        if x48_input:
            self.x48_poly = _zero_conv(factor, factor)  # (a) U-Net input
            self.x48_add = _zero_conv(1, c)  # (b) 48 kHz feature map

    def forward(self, y16: torch.Tensor, x48: torch.Tensor) -> torch.Tensor:
        b, _, t = y16.shape
        if x48.shape[-1] != self.factor * t:
            raise ValueError(f"x48 has {x48.shape[-1]} samples, expected {self.factor} × {t}")
        h = y16
        if self.x48_input:
            poly = x48.reshape(b, t, self.factor).transpose(1, 2)  # [B, f, T]
            h = torch.cat([y16, self.x48_poly(poly)], 1)
        h = self.up(F.leaky_relu(self.unet(h), LRELU))
        if self.x48_input:
            h = h + self.x48_add(x48)
        return self.out(F.leaky_relu(self.feat(F.leaky_relu(h, LRELU)), LRELU))


class Stage3Generator(nn.Module):
    """body: HiFiPlusPlus at sr_in (16 kHz). forward(x16, x48) → (y48, y16)."""

    def __init__(self, body: dict, head: dict | None = None, sr_in: int = 16000,
                 sr_out: int = 48000):  # fmt: skip
        super().__init__()
        if sr_out % sr_in:
            raise ValueError(f"sr_out {sr_out} must be a multiple of sr_in {sr_in}")
        self.sr_in, self.sr_out, self.factor = sr_in, sr_out, sr_out // sr_in
        self.body = HiFiPlusPlus(sr=sr_in, **body)
        self.head = UpsampleWaveUNet(factor=self.factor, **(head or {}))
        self.up = torchaudio.transforms.Resample(sr_in, sr_out)  # kernel buffer, not trained
        m = self.body.crop_multiple
        self.crop_multiple = m * self.head.multiple // torch.gcd(
            torch.tensor(m), torch.tensor(self.head.multiple)).item()  # fmt: skip

    def sinc_up(self, y16: torch.Tensor) -> torch.Tensor:
        with torch.autocast(y16.device.type, enabled=False):
            return self.up(y16.float())

    def forward(self, x16: torch.Tensor, x48: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y16 = self.body(x16)
        base = self.sinc_up(y16)
        r = self.head(y16, x48)
        return base + r.float(), y16

    def body_state_keys(self) -> set[str]:
        return {k for k in self.state_dict() if k.startswith("body.")}
