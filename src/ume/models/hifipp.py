"""HiFi++ generator (Andreev et al. 2022, arXiv 2203.13086) without WavLM, at 16 kHz.

Written for this project from the paper and the layer shapes of the HiFi++ mirror
(ishine/hifi_plusplus, `models/hifi.py` A2AHiFiPlusGeneratorV2 and `nn_utils.py`, read on
GitHub; CC BY-NC 4.0, so no code is copied). Defaults are the mirror's ("paper size", ~1.7M
params).

Waveforms are [B, 1, T] float tensors at `sr`. T must be a multiple of `crop_multiple` (1024),
as in the mirror, which crops its input to that.

Known deviations from the mirror (all small, none checked against the mirror's outputs):
- mel → linear map: pseudo-inverse of the mel filterbank (clamped at 0) instead of the
  mirror's fixed triangle interpolation matrix. The learnable 1x1 mel → linear conv is kept.
- the mel filterbank is torchaudio's Slaney-scale, Slaney-normalised one, meant to match the
  librosa default that Kong's HiFi-GAN `mel_spectrogram` uses (from memory, not checked).
- SpectralUNet pads time and frequency to a multiple of 16 (mirror: time to the next power of 2).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchaudio.functional as AF
from torch.nn.utils.parametrizations import weight_norm

LRELU = 0.1


# ----------------------------------------------------------------------------- building blocks
class ResBlock1(nn.Module):
    """HiFi-GAN (Kong 2020) ResBlock1: dilated conv pairs with additive skips."""

    def __init__(self, ch: int, k: int, dilations: tuple[int, ...]):
        super().__init__()

        def pad(d: int) -> int:
            return (k * d - d) // 2

        self.c1 = nn.ModuleList(
            [weight_norm(nn.Conv1d(ch, ch, k, dilation=d, padding=pad(d))) for d in dilations]
        )
        self.c2 = nn.ModuleList(
            [weight_norm(nn.Conv1d(ch, ch, k, padding=pad(1))) for _ in dilations]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for a, b in zip(self.c1, self.c2, strict=True):
            x = x + b(F.leaky_relu(a(F.leaky_relu(x, LRELU)), LRELU))
        return x


class HiFiUpsampler(nn.Module):
    """HiFi-GAN V2 generator body (Kong 2020) without conv_post: frames → multi-channel audio."""

    def __init__(
        self,
        in_ch: int,
        init_ch: int,
        rates,
        kernels,
        pre_kernel: int = 1,
        res_kernels=(3, 7, 11),
        res_dilations=((1, 3, 5),) * 3,
    ):
        super().__init__()
        self.pre = weight_norm(nn.Conv1d(in_ch, init_ch, pre_kernel, padding=pre_kernel // 2))
        self.ups, self.res = nn.ModuleList(), nn.ModuleList()
        for i, (u, k) in enumerate(zip(rates, kernels, strict=True)):
            cin, cout = init_ch // 2**i, init_ch // 2 ** (i + 1)
            self.ups.append(weight_norm(nn.ConvTranspose1d(cin, cout, k, u, padding=(k - u) // 2)))
            for rk, rd in zip(res_kernels, res_dilations, strict=True):
                self.res.append(ResBlock1(cout, rk, rd))
        self.n_res = len(res_kernels)
        self.out_ch = init_ch // 2 ** len(rates)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pre(x)
        for i, up in enumerate(self.ups):
            x = up(F.leaky_relu(x, LRELU))
            x = sum(self.res[i * self.n_res + j](x) for j in range(self.n_res)) / self.n_res
        return F.leaky_relu(x, LRELU)


class _Residual(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x):
        return x + self.net(x)


class _ConcatSkip(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x):
        return torch.cat([x, self.net(x)], dim=1)


def _res_stack(width: int, depth: int, dim: int) -> nn.Sequential:
    conv = nn.Conv2d if dim == 2 else nn.Conv1d
    k, p = (3, 1) if dim == 2 else (5, 2)
    return nn.Sequential(
        *[
            _Residual(
                nn.Sequential(nn.LeakyReLU(LRELU), weight_norm(conv(width, width, k, padding=p)))
            )
            for _ in range(depth)
        ]
    )


class _RowGRU(nn.Module):
    """x + W·BiGRU(x) along time, per frequency row of a 2D bottleneck [B, C, F, N] (rows → batch).

    BiGRU C → 2 × C/2, W = Linear(C, C) zero-initialised, so the block is an exact identity at init
    (round 4, model.sm_temporal: gru). Global context
    as in HiFi-GAN-2's BLSTM conditioning (Su et al. WASPAA 2021, Sec 2) and FullSubNet's BLSTMs.
    The GRU runs in fp32 under autocast
    (small: B·F sequences of N ≈ crop/2048 frames); the output is cast back to the input dtype.
    """

    def __init__(self, c: int):
        super().__init__()
        if c % 2:
            raise ValueError(f"_RowGRU needs an even channel count, got {c}")
        self.gru = nn.GRU(c, c // 2, batch_first=True, bidirectional=True)
        self.proj = nn.Linear(c, c)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, f, n = x.shape
        rows = x.permute(0, 2, 3, 1).reshape(b * f, n, c)  # [B·F, N, C]
        with torch.autocast(x.device.type, enabled=False):
            y = self.proj(self.gru(rows.float())[0])
        y = y.to(x.dtype).reshape(b, f, n, c).permute(0, 3, 1, 2)
        return x + y


class MultiScaleResnet(nn.Module):
    """U-Net of residual stacks (mirror's MultiScaleResnet / MultiScaleResnet2d).

    Down = conv with kernel = stride = scale; up = nearest upsample + 1x1 conv; skips are
    concatenated then mixed by a 1x1 conv. Pads the last (and for 2D, second-to-last) axis to a
    multiple of scale**levels and crops back. `bottleneck` (optional, round 4): a module appended
    after the innermost residual stack (appending keeps every existing state-dict key).
    """

    def __init__(self, widths, depth: int, in_ch: int, out_ch: int, scale: int, dim: int,
                 bottleneck: nn.Module | None = None):  # fmt: skip
        super().__init__()
        conv = nn.Conv2d if dim == 2 else nn.Conv1d
        net: nn.Module = _res_stack(widths[-1], depth, dim)
        if bottleneck is not None:
            net.append(bottleneck)
        for i in range(len(widths) - 1):
            w, inner = widths[-2 - i], widths[-1 - i]
            net = nn.Sequential(
                _res_stack(w, depth, dim),
                weight_norm(conv(w, inner, scale, scale)),
                net,
                nn.Upsample(scale_factor=scale, mode="nearest"),
                weight_norm(conv(inner, w, 1)),
                _res_stack(w, depth, dim),
            )
            net = nn.Sequential(_ConcatSkip(net), weight_norm(conv(2 * w, w, 1)))
        k, p = (3, 1) if dim == 2 else (5, 2)
        self.net = nn.Sequential(
            weight_norm(conv(in_ch, widths[0], k, padding=p)),
            net,
            weight_norm(conv(widths[0], out_ch, k, padding=p)),
        )
        self.multiple = scale ** (len(widths) - 1)
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[-1]
        tpad = (-n) % self.multiple
        if self.dim == 2:
            f = x.shape[-2]
            fpad = (-f) % self.multiple
            return self.net(F.pad(x, (0, tpad, 0, fpad)))[..., :f, :n]
        return self.net(F.pad(x, (0, tpad)))[..., :n]


class _Shared:
    """Holds a module outside nn.Module registration: not in parameters(), buffers() or
    state_dict(), and shared (not copied) by copy.deepcopy (EMA copies the generator)."""

    def __init__(self, module: nn.Module):
        self.module = module

    def __deepcopy__(self, memo):
        return self


class MERTCond(nn.Module):
    """FINALLY-style SSL conditioning with MERT (round 4, model.mert_cond).

    FINALLY (Babaev et al. 2024, App. D.3 Table 9, per docs/finally_reference.md): WavLM-large
    last hidden state, nearest-interpolated to the SpectralUNet frame count, concatenated with the
    SpectralUNet output → residual block (k3) → 1x1 conv + LeakyReLU → upsampler (the concat path
    replaces h). Here: the block is added residually to h instead, so a warm start from
    a checkpoint without it is exact. Frozen MERT-v1-95M on the
    degraded input (per-clip normalised, resampled sr → 24 kHz, no grad), softmax-weighted sum of
    its 13 hidden states (learned logits, init equal; MERT model card's weighted-average recipe),
    linear time interpolation to the frame centres of the SpectralUNet output, then
    h + f(cat(h, m)) with f = Conv1d(C+768 → C, k3) → LeakyReLU → Conv1d(C → C, 1) zero-initialised,
    so the generator output is unchanged at init. The frozen MERT is held in a `_Shared` (not in
    state_dict / parameters / optimizer; one copy shared with the EMA model) and is moved by
    .to() via `_apply`.
    """

    def __init__(self, ch: int, sr: int, hop: int, dir: str, layers="all", interp: str = "linear"):
        super().__init__()
        from ume.losses.mert import load_mert_model, resolve_dir  # local: hifipp stays light

        mert = load_mert_model(resolve_dir(dir))
        self._mert = _Shared(mert)
        self._resample = _Shared(torchaudio.transforms.Resample(sr, mert.sample_rate))
        self.sr, self.hop, self.interp = sr, hop, interp
        if interp not in ("linear", "nearest"):
            raise ValueError(f"mert_cond.interp {interp!r}: expected 'linear' or 'nearest'")
        self.layers = list(range(mert.n_states)) if layers == "all" else [int(i) for i in layers]
        self.layer_logits = nn.Parameter(torch.zeros(len(self.layers)))
        self.mix = weight_norm(nn.Conv1d(ch + mert.hidden_size, ch, 3, padding=1))
        self.out = nn.Conv1d(ch, ch, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    @property
    def mert(self) -> nn.Module:
        return self._mert.module

    def _apply(self, fn, recurse: bool = True):
        super()._apply(fn, recurse)
        self._mert.module._apply(fn, recurse)
        self._resample.module._apply(fn, recurse)
        return self

    def layer_weights(self) -> list[float]:
        return torch.softmax(self.layer_logits.detach().float(), 0).cpu().tolist()

    def features(self, wav: torch.Tensor, n: int) -> torch.Tensor:
        """[B, T] at self.sr → [B, 768, n] MERT feature (weighted layer sum) at the frame centres
        (j + 0.5) · hop / sr of the SpectralUNet output (log_mel: n = T / hop frames)."""
        from ume.losses.mert import normalize

        m = self.mert
        with torch.no_grad():
            x = self._resample.module(normalize(wav.float()))  # Wav2Vec2 extractor norm, 24 kHz
            hs = m(x)
            hs = torch.stack([hs[i] for i in self.layers]).float()  # [L, B, M, 768]
        w = torch.softmax(self.layer_logits.float(), 0)
        feat = torch.einsum("l,lbmd->bdm", w, hs)  # [B, 768, M]
        # MERT frame i covers 24 kHz samples [i·hop_m, i·hop_m + rf): centre (i·hop_m + rf/2) / 24k
        t = (torch.arange(n, device=wav.device, dtype=torch.float32) + 0.5) * self.hop / self.sr
        pos = (t * m.sample_rate - m.rf / 2) / m.hop  # fractional MERT frame index
        pos = pos.clamp(0, feat.shape[-1] - 1)
        if self.interp == "nearest":
            return feat[..., pos.round().long()]
        i0 = pos.floor().long()
        i1 = (i0 + 1).clamp(max=feat.shape[-1] - 1)
        a = (pos - i0)[None, None]
        return feat[..., i0] * (1 - a) + feat[..., i1] * a

    def forward(self, h: torch.Tensor, wav: torch.Tensor) -> torch.Tensor:
        """h [B, C, N] SpectralUNet output, wav [B, T] degraded input at self.sr → h + f(cat)."""
        m = self.features(wav, h.shape[-1])
        f = self.out(F.leaky_relu(self.mix(torch.cat([h, m.to(h.dtype)], 1)), LRELU))
        return h + f.to(h.dtype)


# ----------------------------------------------------------------------------- generator
class HiFiPlusPlus(nn.Module):
    """SpectralUNet → HiFi upsampler → WaveUNet (+ raw input) → SpectralMaskNet → conv + tanh."""

    def __init__(
        self,
        sr: int = 16000,
        n_fft: int = 1024,
        hop: int = 256,
        n_mels: int = 80,
        f_max: float = 8000.0,
        su_widths=(8, 16, 24, 32, 64),
        su_depth: int = 5,
        su_out_ch: int = 128,
        up_init_ch: int = 128,
        up_rates=(8, 8, 2, 2),
        up_kernels=(16, 16, 4, 4),
        wu_widths=(10, 20, 40, 80),
        wu_depth: int = 4,
        sm_widths=(8, 12, 24, 32),
        sm_depth: int = 4,
        sm_n_fft: int = 1024,
        sm_hop: int = 256,
        crop_multiple: int = 1024,
        fp32_tail: bool = False,
        sm_temporal: str | None = None,
        mert_cond: dict | None = None,
    ):
        super().__init__()
        # Round 4 options, both off by default (None = the exact pre-round-4 module tree):
        # sm_temporal "gru": _RowGRU at the SpectralMaskNet bottleneck; mert_cond {dir, layers,
        # interp}: MERTCond on the SpectralUNet output. Both are zero-initialised identities.
        # fp32_tail: under autocast, run SpectralMaskNet (STFT/iSTFT) + skip + output conv in fp32,
        # so the waveform is not rounded to bf16 (8-bit mantissa ≈ −48 dB re. sample level), which
        # puts a floor under log-magnitude loss terms in quiet bins (critic check 2026-11-21).
        self.fp32_tail = fp32_tail
        if math.prod(up_rates) != hop:
            raise ValueError(f"upsample product {math.prod(up_rates)} must equal hop {hop}")
        self.sr, self.n_fft, self.hop = sr, n_fft, hop
        self.sm_n_fft, self.sm_hop = sm_n_fft, sm_hop
        self.crop_multiple = crop_multiple
        n_bins = n_fft // 2 + 1

        fb = AF.melscale_fbanks(n_bins, 0.0, f_max, n_mels, sr, norm="slaney", mel_scale="slaney")
        self.register_buffer("mel_fb", fb, persistent=False)  # [bins, mels]
        self.register_buffer("mel2lin", torch.linalg.pinv(fb.T).clamp(min=0), persistent=False)
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.register_buffer("sm_window", torch.hann_window(sm_n_fft), persistent=False)

        # SpectralUNet: 3-channel image [fixed mel→lin, learned mel→lin, freq position] → 128 ch
        self.learn_m2l = weight_norm(nn.Conv1d(n_mels, n_bins, 1))
        self.su = MultiScaleResnet(su_widths, su_depth, 3, su_widths[0], 2, dim=2)
        self.su_to_1 = weight_norm(nn.Conv2d(su_widths[0], 1, 1))
        self.su_to_ch = weight_norm(nn.Conv1d(n_bins, su_out_ch, 1))

        self.upsampler = HiFiUpsampler(su_out_ch, up_init_ch, up_rates, up_kernels)
        ch = self.upsampler.out_ch

        # WaveUNet on [upsampler output, raw input], with an identity-initialised 1x1 skip
        self.wu_in = weight_norm(nn.Conv1d(ch + 1, ch, 1))
        self.wu = MultiScaleResnet(wu_widths, wu_depth, ch, ch, 4, dim=1)
        self.wu_skip = nn.Conv1d(ch, ch, 1)

        # SpectralMaskNet: softplus mask on STFT magnitudes of each channel, phase kept
        if sm_temporal not in (None, "gru"):
            raise ValueError(f"sm_temporal {sm_temporal!r}: expected null or 'gru'")
        bneck = _RowGRU(sm_widths[-1]) if sm_temporal == "gru" else None
        self.sm = MultiScaleResnet(sm_widths, sm_depth, ch, ch, 2, dim=2, bottleneck=bneck)
        self.sm_skip = nn.Conv1d(ch, ch, 1)

        self.post = weight_norm(nn.Conv1d(ch, 1, 7, padding=3))
        self.mert_cond = None
        if mert_cond:
            self.mert_cond = MERTCond(su_out_ch, sr, hop, **mert_cond)
        for skip in (self.wu_skip, self.sm_skip):
            with torch.no_grad():
                skip.weight.copy_(torch.eye(ch).unsqueeze(-1))
                skip.bias.zero_()

    def log_mel(self, wav: torch.Tensor) -> torch.Tensor:
        """[B, T] → [B, mels, T // hop]; pad (n_fft - hop) / 2, no centring, log clamp 1e-5."""
        p = (self.n_fft - self.hop) // 2
        x = F.pad(wav.unsqueeze(1), (p, p), mode="reflect").squeeze(1)
        spec = torch.stft(
            x, self.n_fft, self.hop, window=self.window, center=False, return_complex=True
        )
        mag = torch.sqrt(spec.real**2 + spec.imag**2 + 1e-9)
        mel = torch.einsum("fm,bft->bmt", self.mel_fb, mag)
        return torch.log(mel.clamp(min=1e-5))

    def spectral_unet(self, mel: torch.Tensor) -> torch.Tensor:
        lin = torch.einsum("fm,bmt->bft", self.mel2lin, mel).unsqueeze(1)  # [B, 1, F, N]
        learned = self.learn_m2l(mel).unsqueeze(1)
        pos = torch.linspace(0, 1, lin.shape[2], device=mel.device)[None, None, :, None].expand_as(
            lin
        )
        h = self.su(torch.cat([lin, learned, pos], dim=1))
        return self.su_to_ch(self.su_to_1(h).squeeze(1))  # [B, 128, N]

    def spectral_mask(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t = x.shape
        spec = torch.stft(
            x.reshape(b * c, t),
            self.sm_n_fft,
            self.sm_hop,
            window=self.sm_window,
            center=True,
            return_complex=True,
        )
        mag = spec.abs()[:, 1:, 1:]  # DC bin and first frame are left unmasked, as in the mirror
        mask = F.softplus(self.sm(mag.reshape(b, c, *mag.shape[1:]))).reshape(b * c, *mag.shape[1:])
        mask = F.pad(mask, (1, 0, 1, 0), value=1.0)
        y = torch.istft(
            spec * mask, self.sm_n_fft, self.sm_hop, window=self.sm_window, center=True, length=t
        )
        return y.reshape(b, c, t)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.dim() != 3 or wav.shape[1] != 1:
            raise ValueError(f"expected [B, 1, T], got {tuple(wav.shape)}")
        t = wav.shape[-1]
        if t % self.crop_multiple:
            raise ValueError(f"length {t} is not a multiple of {self.crop_multiple}")
        h = self.spectral_unet(self.log_mel(wav.squeeze(1)))
        if self.mert_cond is not None:
            h = self.mert_cond(h, wav.squeeze(1))
        x = self.upsampler(h)[..., :t]
        x = self.wu_in(torch.cat([x, wav], dim=1))
        x = self.wu(x) + self.wu_skip(x)
        if self.fp32_tail and torch.is_autocast_enabled(x.device.type):
            with torch.autocast(x.device.type, enabled=False):
                x = x.float()
                x = self.spectral_mask(x) + self.sm_skip(x)
                return torch.tanh(self.post(x))
        x = self.spectral_mask(x) + self.sm_skip(x)
        return torch.tanh(self.post(x))


    def optional_state_keys(self) -> set[str]:
        """State-dict keys of the round-4 optional modules (_RowGRU, MERTCond): the only keys a
        warm start from a pre-round-4 checkpoint may be missing (train.init_from.strict false)."""
        new = (_RowGRU, MERTCond)
        prefixes = [n + "." for n, mod in self.named_modules() if isinstance(mod, new)]
        return {k for k in self.state_dict() if any(k.startswith(p) for p in prefixes)}


def count_params(model: nn.Module) -> dict[str, int]:
    parts = {
        "spectral_unet": [model.learn_m2l, model.su, model.su_to_1, model.su_to_ch],
        "upsampler": [model.upsampler],
        "wave_unet": [model.wu_in, model.wu, model.wu_skip],
        "spectral_mask_net": [model.sm, model.sm_skip],
        "post": [model.post],
    }
    if getattr(model, "mert_cond", None) is not None:
        parts["mert_cond"] = [model.mert_cond]  # learned parts only; frozen MERT is not a param
    out = {k: sum(p.numel() for m in ms for p in m.parameters()) for k, ms in parts.items()}
    out["total"] = sum(p.numel() for p in model.parameters())
    return out
