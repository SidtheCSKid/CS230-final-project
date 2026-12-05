"""Learning-rate schedules.

FINALLY stage 1 (Babaev et al. 2024, App. D.3): AdamW lr 2e-4, betas (0.8, 0.99),
lr decayed by 0.996 every 200 iterations, 100k iterations, batch 32.
Checked against arXiv 2410.05920 App. D.3, 2026-11-20.
"""

from __future__ import annotations

import math

import torch


def finally_step_decay(opt: torch.optim.Optimizer, gamma: float = 0.996, every: int = 200):
    """lr = lr0 * gamma ** (step // every). Call .step() once per training iteration."""
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda s: gamma ** (s // every))


def warmup_cosine(opt: torch.optim.Optimizer, warmup: int, total: int, floor: float = 0.05):
    """Linear warmup to lr0, then cosine to floor * lr0 at `total` steps."""

    def f(s: int) -> float:
        if s < warmup:
            return (s + 1) / warmup
        p = min(1.0, (s - warmup) / max(1, total - warmup))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p))

    return torch.optim.lr_scheduler.LambdaLR(opt, f)
