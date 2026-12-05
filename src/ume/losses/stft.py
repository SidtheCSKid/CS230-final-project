"""Multi-resolution STFT magnitude L1 (the first-model loss), with optional extra spectral terms.

FINALLY's LMOS (Babaev et al. 2024, Sec. 3 / docs/finally_reference.md "Losses") is
100·||WavLM-conv(y) - WavLM-conv(ŷ)||² + || |STFT(y)| - |STFT(ŷ)| ||₁. This loss drops the
WavLM term (speech-only) and uses the STFT L1 at several resolutions. FINALLY does not give its STFT
parameters; the resolutions here come from the config.

Optional terms (config `loss.{w_lin, w_log, w_sc, w_mel}`; defaults 1, 0, 0, 0 = the first-model
loss, bit-identical to the original class). Conventions checked 2026-11-20 against the sources:
- log-magnitude L1 and spectral convergence follow ParallelWaveGAN
  (kan-bayashi/ParallelWaveGAN, parallel_wavegan/losses/stft_loss.py; Yamamoto et al. 2020,
  arXiv 1910.11480 Sec. 2.3): |S| = sqrt(clamp(re² + im², min=1e-7)); log term
  = mean |log|S_y| - log|S_ŷ||; SC = ||S_y - S_ŷ||_F / ||S_y||_F over the whole batch tensor;
  each averaged over resolutions. auraloss (csteinmetz1/auraloss, auraloss/freq.py STFTLoss) is
  the same with eps 1e-8 on the power.
- mel L1 follows HiFi-GAN (Kong et al. 2020, arXiv 2010.05646 Sec. 2.3; jik876/hifi-gan
  meldataset.py `mel_spectrogram` + train.py): reflect-pad (n_fft - hop) / 2, center=False,
  |S| = sqrt(re² + im² + 1e-9), Slaney mel filterbank, log(clamp(mel, 1e-5)), L1 (mean).
  Kong weights it 45 against the GAN losses; here the weight is `w_mel`.
The linear term keeps the original |STFT| (no clamp), so its value is unchanged.
All terms are computed in fp32.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.functional as AF

PWG_POWER_EPS = 1e-7  # ParallelWaveGAN stft(): clamp(re² + im², min=1e-7) before sqrt


class LogMelL1(nn.Module):
    """HiFi-GAN (Kong 2020) mel loss: mean |log-mel(ŷ) - log-mel(y)|. Audio at `sr`."""

    def __init__(self, sr: int, n_fft: int = 1024, hop: int = 256, n_mels: int = 80,
                 f_min: float = 0.0, f_max: float | None = None):  # fmt: skip
        super().__init__()
        self.sr, self.n_fft, self.hop = sr, n_fft, hop
        fb = AF.melscale_fbanks(n_fft // 2 + 1, f_min, f_max or sr / 2, n_mels, sr,
                                norm="slaney", mel_scale="slaney")  # fmt: skip  # librosa default
        self.register_buffer("fb", fb, persistent=False)  # [bins, mels]
        self.register_buffer("win", torch.hann_window(n_fft), persistent=False)

    def log_mel(self, wav: torch.Tensor) -> torch.Tensor:
        p = (self.n_fft - self.hop) // 2
        x = F.pad(wav.unsqueeze(1), (p, p), mode="reflect").squeeze(1)
        s = torch.stft(x, self.n_fft, self.hop, window=self.win, center=False, return_complex=True)
        mag = torch.sqrt(s.real**2 + s.imag**2 + 1e-9)
        mel = torch.einsum("fm,bft->bmt", self.fb, mag)
        return torch.log(mel.clamp(min=1e-5))

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        y_hat = y_hat.float().reshape(-1, y_hat.shape[-1])
        y = y.float().reshape(-1, y.shape[-1])
        return (self.log_mel(y_hat) - self.log_mel(y)).abs().mean()


class MultiResSTFTL1(nn.Module):
    """w_lin·mean over resolutions of mean |(|STFT(y)| - |STFT(ŷ)|)| + optional terms (above).

    Inputs [B, 1, T] or [B, T]. `terms()` returns the unweighted terms that have a nonzero
    weight ("lin" always); forward() returns their weighted sum. `sr` is needed only for mel.
    """

    def __init__(self, n_ffts=(512, 1024, 2048), hop_divisor: int = 4, w_lin: float = 1.0,
                 w_log: float = 0.0, w_sc: float = 0.0, w_mel: float = 0.0,
                 sr: int | None = None, mel: dict | None = None):  # fmt: skip
        super().__init__()
        self.res = [(n, n // hop_divisor) for n in n_ffts]
        for n in n_ffts:
            self.register_buffer(f"win_{n}", torch.hann_window(n), persistent=False)
        self.w = {"lin": float(w_lin), "log": float(w_log), "sc": float(w_sc), "mel": float(w_mel)}
        self.mel = None
        if self.w["mel"]:
            if sr is None:
                raise ValueError("w_mel > 0 needs the sample rate sr")
            self.mel = LogMelL1(sr, **(mel or {}))

    def terms(self, y_hat: torch.Tensor, y: torch.Tensor) -> dict[str, torch.Tensor]:
        y_hat = y_hat.float().reshape(-1, y_hat.shape[-1])
        y = y.float().reshape(-1, y.shape[-1])
        want_log, want_sc = bool(self.w["log"]), bool(self.w["sc"])
        lin = y_hat.new_zeros(())
        log = y_hat.new_zeros(())
        sc = y_hat.new_zeros(())
        for n, hop in self.res:
            w = getattr(self, f"win_{n}")
            sa = torch.stft(y_hat, n, hop, window=w, return_complex=True)
            sb = torch.stft(y, n, hop, window=w, return_complex=True)
            a, b = sa.abs(), sb.abs()
            lin = lin + (a - b).abs().mean()
            if want_log or want_sc:
                ma = torch.sqrt(torch.clamp(sa.real**2 + sa.imag**2, min=PWG_POWER_EPS))
                mb = torch.sqrt(torch.clamp(sb.real**2 + sb.imag**2, min=PWG_POWER_EPS))
                if want_log:
                    log = log + (torch.log(mb) - torch.log(ma)).abs().mean()
                if want_sc:
                    sc = sc + torch.linalg.norm(mb - ma) / torch.linalg.norm(mb)
        k = len(self.res)
        out = {"lin": lin / k}
        if want_log:
            out["log"] = log / k
        if want_sc:
            out["sc"] = sc / k
        if self.mel is not None:
            out["mel"] = self.mel(y_hat, y)
        return out

    def combine(self, terms: dict[str, torch.Tensor]) -> torch.Tensor:
        if set(terms) == {"lin"} and self.w["lin"] == 1.0:
            return terms["lin"]  # the original first-model loss, untouched
        return sum(self.w[k] * v for k, v in terms.items())

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.combine(self.terms(y_hat, y))
