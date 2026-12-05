"""Paired augmentation applied identically to degraded input x and clean target y.

Only level-independent transforms are safe AFTER degradation: clipping and the
limiter depend on level, so a gain change after them still keeps x and y consistent
(both scaled), but it is not the same as degrading a louder signal.
Demucs uses gain 0.25-1.25 and random sign flips (Defossez et al. 2019, arXiv
1911.13254 Sec. 5.3; checked 2026-11-20).
"""

from __future__ import annotations

import torch


def paired_gain_polarity(
    x: torch.Tensor,
    y: torch.Tensor,
    gain_db: tuple[float, float] = (-6.0, 6.0),
    flip_p: float = 0.5,
    peak_limit: float = 0.99,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """x, y: [B, 1, T]. One gain and one sign per example, shared by x and y.

    Gain is reduced per example if it would push either signal above peak_limit
    (the generator ends in tanh, so targets must stay inside (-1, 1)).
    """
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch {x.shape} vs {y.shape}")
    b = x.shape[0]
    lo, hi = gain_db
    db = torch.rand(b, 1, 1, generator=generator, device=x.device) * (hi - lo) + lo
    g = 10 ** (db / 20)
    peak = torch.maximum(x.abs().amax(-1, keepdim=True), y.abs().amax(-1, keepdim=True))
    g = torch.minimum(g, peak_limit / peak.clamp_min(1e-8))
    sign = torch.where(
        torch.rand(b, 1, 1, generator=generator, device=x.device) < flip_p, -1.0, 1.0
    )
    s = g * sign
    return x * s, y * s


def match_target_rms(
    deg: torch.Tensor, clean: torch.Tensor, max_db: float = 20.0, peak_limit: float = 0.99
) -> torch.Tensor:
    """Clean target rescaled to the degraded input's RMS (per example; shapes [..., T]).

    Why: in pairs_moisesdb2_deg1 the degraded is a median +7.6 dB louder than its clean target
    (p10/p90 −0.3/+13.7 dB), so with a fixed-level target the model
    must guess an arbitrary level that the loudness-matched eval (LSD) ignores. With this, the
    target convention is "keep the input's level". Gain is clamped to ±max_db and lowered if the
    target would peak above peak_limit (the generator ends in tanh).
    """
    eps = 1e-8
    r_deg = deg.pow(2).mean(-1, keepdim=True).sqrt()
    r_cln = clean.pow(2).mean(-1, keepdim=True).sqrt()
    g = (r_deg / (r_cln + eps)).clamp(10 ** (-max_db / 20), 10 ** (max_db / 20))
    g = torch.where(r_cln > 1e-5, g, torch.ones_like(g))  # near-silent crop: leave as is
    pk = clean.abs().amax(-1, keepdim=True)
    g = torch.minimum(g, peak_limit / pk.clamp_min(eps))
    return clean * g
