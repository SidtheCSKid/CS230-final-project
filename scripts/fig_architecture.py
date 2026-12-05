"""Final-report architecture figure, laid out after FINALLY Fig. 2 (arXiv 2410.05920).

Ink = same as FINALLY; accent = differs from FINALLY. What each box shows is read from
src/ume/models/hifipp.py (HiFiPlusPlus, MERTCond), src/ume/models/stage3.py (Stage3Generator,
UpsampleWaveUNet) and configs/train_v3_s1_100k.yaml, train_v3_r8_g3.yaml, train_v4_s3_jazz.yaml.

Usage: uv run python scripts/fig_architecture.py
Writes reports/figures/fig_architecture.{png,pdf}.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/figures"
INK, ACC = "#191919", "#257de0"  # text ink, accent (= C_OURS in fig_results.py)
FS = 6
LW = 0.8
H = 3.0  # box height (axis units = 0.1 in)
YM, YT = 11.6, 17.6  # main row, MERT row (centres)


def box(ax, x0, x1, y, text, new=False, fill=False):
    c = ACC if new else INK
    ax.add_patch(
        FancyBboxPatch(
            (x0, y - H / 2),
            x1 - x0,
            H,
            boxstyle="round,pad=0,rounding_size=0.35",
            facecolor="0.93" if fill else "white",
            edgecolor=c,
            lw=LW,
        )
    )
    ax.text((x0 + x1) / 2, y, text, ha="center", va="center", fontsize=FS, color=c, linespacing=1.1)


def line(ax, pts, new=False, arrow=True):
    c = ACC if new else INK
    xs, ys = zip(*pts, strict=True)
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=c, lw=LW, solid_capstyle="butt")
    if arrow:
        ax.annotate(
            "",
            xy=pts[-1],
            xytext=pts[-2],
            arrowprops=dict(
                arrowstyle="-|>", color=c, lw=LW, mutation_scale=6, shrinkA=0, shrinkB=0
            ),
        )
    else:
        ax.plot(xs[-2:], ys[-2:], color=c, lw=LW)


def plus(ax, x, y, new=False):
    c = ACC if new else INK
    ax.add_patch(Circle((x, y), 0.65, facecolor="white", edgecolor=c, lw=LW))
    ax.text(x, y - 0.05, "+", ha="center", va="center", fontsize=FS + 1, color=c)


def dot(ax, x, y, new=False):
    ax.add_patch(Circle((x, y), 0.22, color=ACC if new else INK, lw=0))


def bracket(ax, x0, x1, y, text):
    ax.plot([x0, x0, x1, x1], [y + 0.6, y, y, y + 0.6], color=INK, lw=0.6)
    ax.text(
        (x0 + x1) / 2, y - 0.5, text, ha="center", va="top", fontsize=FS, color=INK, style="italic"
    )


def main():
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    W, Hfig = 6.5, 1.9
    fig = plt.figure(figsize=(W, Hfig))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W * 10)
    ax.set_ylim(1.2, 1.2 + Hfig * 10)
    ax.axis("off")
    h2 = H / 2

    # ---------------------------------------------------------------- main row (16 kHz HiFi++ body)
    box(ax, 0.1, 5.0, YM, "Degraded\ninput\n(16 kHz)", fill=True)
    box(ax, 6.2, 10.1, YM, "Log-mel")
    box(ax, 11.2, 15.6, YM, "Spectral\nUNet")
    box(ax, 24.6, 30.2, YM, "Upsampler\n(HiFi-GAN\ngenerator)")
    box(ax, 31.3, 36.3, YM, "WaveUNet")
    box(ax, 37.4, 41.8, YM, "Spectral\nMaskNet")
    box(ax, 44.6, 49.6, YM, "Upsample\nWaveUNet")
    box(ax, 52.4, 56.3, YM, "Output\n(48 kHz)", fill=True)
    line(ax, [(5.0, YM), (6.2, YM)])
    line(ax, [(10.1, YM), (11.2, YM)])
    jx, px = 17.4, 23.2  # SpectralUNet output junction, MERT add
    line(ax, [(15.6, YM), (px - 0.65, YM)])
    dot(ax, jx, YM, new=True)
    plus(ax, px, YM, new=True)
    line(ax, [(px + 0.65, YM), (24.6, YM)])
    line(ax, [(30.2, YM), (31.3, YM)])
    line(ax, [(36.3, YM), (37.4, YM)])
    j2, p2 = 43.2, 51.1  # 16 kHz output junction, 48 kHz add
    line(ax, [(41.8, YM), (44.6, YM)])
    dot(ax, j2, YM, new=True)
    line(ax, [(49.6, YM), (p2 - 0.65, YM)], new=True)
    plus(ax, p2, YM, new=True)
    line(ax, [(p2 + 0.65, YM), (52.4, YM)])
    # sinc x3 skip (stage3.py: y48 = sinc_up(y16) + head)
    ys = YM + h2 + 1.4
    line(ax, [(j2, YM), (j2, ys), (p2, ys), (p2, YM + 0.65)], new=True)
    ax.text(
        (j2 + p2) / 2,
        ys + 0.3,
        "sinc resample \u00d73",
        ha="center",
        va="bottom",
        fontsize=FS,
        color=ACC,
    )

    # ---------------------------------------------------------------- MERT branch (MERTCond)
    box(ax, 0.1, 5.0, YT, "Resample\nto 24 kHz", new=True)
    box(ax, 6.0, 12.8, YT, "MERT-v1-95M\n(frozen)", new=True)
    box(ax, 13.8, 18.4, YT, "Weighted\nsum of\n13 layers", new=True)
    box(ax, 19.4, 26.4, YT, "Concat \u2192 conv\n\u2192 1\u00d71 conv\n(zero-init)", new=True)
    line(ax, [(2.5, YM + h2), (2.5, YT - h2)], new=True)
    line(ax, [(5.0, YT), (6.0, YT)], new=True)
    line(ax, [(12.8, YT), (13.8, YT)], new=True)
    line(ax, [(18.4, YT), (19.4, YT)], new=True)
    line(ax, [(jx, YM), (jx, YT - h2 - 1.0), (20.6, YT - h2 - 1.0), (20.6, YT - h2)], new=True)
    line(ax, [(px, YT - h2), (px, YM + 0.65)], new=True)

    # ---------------------------------------------------------------- raw-input paths (below)
    yr, yf = 7.5, 5.3
    line(ax, [(3.4, YM - h2), (3.4, yr), (33.75, yr), (33.75, YM - h2)])
    ax.text(18.5, yr + 0.25, "raw waveform", ha="center", va="bottom", fontsize=FS, color=INK)
    line(ax, [(1.6, YM - h2), (1.6, yf), (47.1, yf), (47.1, YM - h2)], new=True)
    ax.text(
        18.5,
        yf + 0.25,
        "same input at 48 kHz (full band)",
        ha="center",
        va="bottom",
        fontsize=FS,
        color=ACC,
    )

    # ---------------------------------------------------------------- losses
    xl0, xl1 = 57.8, 64.9
    yl1, yl2 = YM + 2.4, YM - 2.7
    box(ax, xl0, xl1, yl1, "MR-STFT loss\n(all stages)", new=True)
    ax.add_patch(
        FancyBboxPatch(
            (xl0, yl2 - 2.1),
            xl1 - xl0,
            4.2,
            boxstyle="round,pad=0,rounding_size=0.35",
            facecolor="white",
            edgecolor=INK,
            lw=LW,
        )
    )
    ax.text(
        (xl0 + xl1) / 2,
        yl2,
        "MS-STFT\ndiscriminators,\nLS-GAN + FM\n(stages 2\u20133)",
        ha="center",
        va="center",
        fontsize=FS,
        color=INK,
        linespacing=1.1,
    )
    jl = 57.05
    ax.plot([56.3, jl], [YM, YM], color=INK, lw=LW)
    line(ax, [(jl, YM), (jl, yl1), (xl0, yl1)])
    line(ax, [(jl, YM), (jl, yl2), (xl0, yl2)])

    # ---------------------------------------------------------------- stages, legend
    bracket(
        ax, 6.2, 41.8, 3.4, "stages 1\u20132: HiFi++ body, 16 kHz output (widths \u00d72 vs HiFi++)"
    )
    bracket(ax, 43.2, 56.3, 3.4, "stage 3 adds (48 kHz)")
    for y, c, t in ((YT + 0.8, ACC, "differs from FINALLY"), (YT - 0.8, INK, "as in FINALLY")):
        ax.plot([34.0, 36.0], [y, y], color=c, lw=1.4)
        ax.text(36.6, y, t, ha="left", va="center", fontsize=FS, color=c)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_architecture.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    print("wrote", OUT / "fig_architecture.png")


if __name__ == "__main__":
    main()
