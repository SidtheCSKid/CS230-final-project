"""Helpers shared by the training scripts (overfit.py, train.py): LSD at the model rate and
spectrogram snapshots."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ume.eval.metrics import lsd, match_loudness  # noqa: E402


def lsd_at(y: np.ndarray, ref: np.ndarray, sr: int, ev: dict) -> float:
    """LSD of y vs ref at `sr` with the eval config's n_fft/hop/eps, loudness-matched."""
    if ev["match_loudness"]:
        y = match_loudness(y, ref, sr)
    return lsd(y, ref, sr, ev["n_fft"], ev["hop"], ev["eps"])


def spec_png(path: Path, rows: list[tuple[str, np.ndarray]], sr: int, title: str) -> None:
    """Side-by-side spectrograms of (name, audio at `sr`) rows; needs at least 2 rows."""
    fig, axes = plt.subplots(1, len(rows), figsize=(4 * len(rows), 3.2), sharey=True)
    for ax, (name, x) in zip(axes, rows, strict=True):
        ax.specgram(x, NFFT=1024, Fs=sr, noverlap=768, cmap="magma", vmin=-120, vmax=-20)
        ax.set_title(name)
        ax.set_xlabel("s")
    axes[0].set_ylabel("Hz")
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
