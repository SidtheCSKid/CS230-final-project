"""LS-GAN adversarial and feature-matching losses for stage 2 (FINALLY, Babaev et al. 2024).

FINALLY stage 2 (docs/finally_reference.md "Losses", "Training stages"): generator loss =
λ_GAN·LS-GAN + λ_FM·feature matching + λ_LMOS·LMOS; discriminators: LS-GAN loss, 5 MS-STFT
discriminators. The paper does not say how the per-discriminator / per-layer terms are reduced.
Reductions here follow EnCodec / audiocraft (FINALLY: "implementation follows EnCodec"):
- `reduce="mean"` (default): adversarial and discriminator losses divided by the number of
  discriminators K, as in the EnCodec paper (arXiv 2210.13438 Sec. 3.4: l_g = 1/K Σ_k ...,
  L_d = 1/K Σ_k ...) and audiocraft AdversarialLoss(normalize=True) (facebookresearch/audiocraft
  @ 896ec7c4, audiocraft/adversarial/losses.py). `reduce="sum"`: Σ_k (HiFi-GAN, Kong 2020).
- LS-GAN per discriminator = mean over all logit elements, as audiocraft mse_loss /
  mse_real_loss / mse_fake_loss (F.mse_loss against 1 or 0).
- Feature matching per discriminator = mean over its L layers of mean |f_real − f_fake|
  (audiocraft FeatureMatchingLoss(L1Loss, normalize=True)), then the same K reduction.
  `fm_relative=True` divides each layer term by mean |f_real| (EnCodec paper Eq. 2, "relative
  feature matching"; audiocraft computes that scale but does not apply it).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _reduce(vals: list[torch.Tensor], reduce: str) -> torch.Tensor:
    s = torch.stack(vals).sum()
    if reduce == "mean":
        return s / len(vals)
    if reduce == "sum":
        return s
    raise ValueError(f"reduce {reduce!r}: expected 'mean' or 'sum'")


def lsgan_g(logits_fake: list[torch.Tensor], reduce: str = "mean") -> torch.Tensor:
    """Generator LS-GAN: reduce_k mean((D_k(ŷ) − 1)²)."""
    return _reduce([F.mse_loss(lg.float(), torch.ones_like(lg, dtype=torch.float32))
                    for lg in logits_fake], reduce)  # fmt: skip


def lsgan_d(logits_real: list[torch.Tensor], logits_fake: list[torch.Tensor],
            reduce: str = "mean") -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    """Discriminator LS-GAN terms: (reduce_k mean((D_k(y) − 1)²), reduce_k mean(D_k(ŷ)²)).
    The discriminator loss is their sum."""
    real = _reduce([F.mse_loss(lg.float(), torch.ones_like(lg, dtype=torch.float32))
                    for lg in logits_real], reduce)  # fmt: skip
    fake = _reduce([lg.float().pow(2).mean() for lg in logits_fake], reduce)
    return real, fake


def feature_matching(fmaps_real: list[list[torch.Tensor]], fmaps_fake: list[list[torch.Tensor]],
                     reduce: str = "mean", relative: bool = False) -> torch.Tensor:  # fmt: skip
    """reduce_k (1/L Σ_l mean|D_k^l(y) − D_k^l(ŷ)| [/ mean|D_k^l(y)| if relative])."""
    per_k = []
    for fr, ff in zip(fmaps_real, fmaps_fake, strict=True):
        terms = []
        for a, b in zip(fr, ff, strict=True):
            # difference in the features' dtype (bf16 under autocast), so backward keeps one
            # bf16 copy of each map instead of two fp32 ones (memory); mean in fp32
            t = (b - a).abs().float().mean()
            if relative:
                t = t / a.float().abs().mean().clamp_min(1e-8)
            terms.append(t)
        per_k.append(torch.stack(terms).mean())
    return _reduce(per_k, reduce)
