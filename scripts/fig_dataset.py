"""Final-report Dataset figure: (a) degradation chain, (b) clean vs degraded spectrogram of one test pair.

Usage: uv run python scripts/fig_dataset.py [--file test/RWC_J017/030_0.flac]
Writes reports/figures/fig_dataset.{png,pdf}.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from matplotlib.patches import FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
PAIRS = ROOT / "data/pairs/pairs_rwcjazz2_deg1"
OUT = ROOT / "reports/figures"

STAGES = ["Clean\nstudio mix", "Room\nreverb", "Phone\nmic", "Phone\nprocessing", "Limiter", "Codec", "Degraded\ninput"]


def load_pair(rel):
    row = next(r for r in csv.DictReader(open(PAIRS / "index.csv")) if r["file"] == rel)
    deg, sr = sf.read(PAIRS / rel, dtype="float32")
    start, n = int(row["start"]), int(row["n"])
    clean, sr_c = sf.read(ROOT / row["clean_path"], start=start, frames=n, dtype="float32")
    assert sr == sr_c
    params = next(json.loads(line)["params"] for line in open(PAIRS / "params.jsonl") if json.loads(line)["file"] == rel)
    return clean, deg, sr, params


def spec_db(x, sr, nfft=2048, hop=512):
    win = np.hanning(nfft)
    frames = np.lib.stride_tricks.sliding_window_view(x, nfft)[::hop] * win
    mag = np.abs(np.fft.rfft(frames, axis=1)).T
    db = 20 * np.log10(mag + 1e-9)
    return db - db.max()


def draw_chain(ax):
    ax.set_xlim(0, len(STAGES))
    ax.set_ylim(0, 1)
    ax.axis("off")
    w, h = 0.8, 0.7
    for i, name in enumerate(STAGES):
        x = i + (1 - w) / 2
        end = i in (0, len(STAGES) - 1)
        ax.add_patch(Rectangle((x, 0.15), w, h, fill=not end, facecolor="0.92", edgecolor="black", lw=0.8))
        ax.text(i + 0.5, 0.5, name, ha="center", va="center", fontsize=6.5)
        if i < len(STAGES) - 1:
            ax.add_patch(FancyArrowPatch((x + w, 0.5), (i + 1 + (1 - w) / 2, 0.5), arrowstyle="-|>", mutation_scale=8, lw=0.8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="test/RWC_J017/030_0.flac")
    ap.add_argument("--no-chain", action="store_true", help="spectrograms only, shorter (writes fig_dataset_compact)")
    a = ap.parse_args()
    clean, deg, sr, params = load_pair(a.file)
    print(json.dumps(params, indent=1)[:1500])

    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    if a.no_chain:
        fig = plt.figure(figsize=(6.5, 2.1))
        gs = fig.add_gridspec(1, 2, wspace=0.08)
        row, titles, n_ax = 0, ["(a) Clean target", "(b) Degraded input"], 0
    else:
        fig = plt.figure(figsize=(6.5, 3.6))
        gs = fig.add_gridspec(2, 2, height_ratios=[0.55, 2], hspace=0.35, wspace=0.08)
        ax0 = fig.add_subplot(gs[0, :])
        draw_chain(ax0)
        ax0.set_title("(a) Degradation chain", fontsize=8, loc="left")
        row, titles, n_ax = 1, ["(b) Clean target", "(c) Degraded input"], 1

    hop = 512
    for j, (x, title) in enumerate(zip([clean, deg], titles, strict=True)):
        ax = fig.add_subplot(gs[row, j])
        d = spec_db(x, sr, hop=hop)
        t = np.arange(d.shape[1]) * hop / sr
        f = np.fft.rfftfreq(2048, 1 / sr) / 1000
        im = ax.pcolormesh(t, f, d, vmin=-90, vmax=0, cmap="magma", shading="auto", rasterized=True)
        ax.set_title(title, fontsize=8, loc="left")
        ax.set_xlabel("Time (s)")
        if j == 0:
            ax.set_ylabel("Frequency (kHz)")
        else:
            ax.set_yticklabels([])
        ax.set_ylim(0, sr / 2000)
    cb = fig.colorbar(im, ax=fig.axes[n_ax:], fraction=0.03, pad=0.02)
    cb.set_label("dB")
    OUT.mkdir(parents=True, exist_ok=True)
    name = "fig_dataset_compact" if a.no_chain else "fig_dataset"
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    print("wrote", OUT / f"{name}.png")


if __name__ == "__main__":
    main()
