"""Final-report architecture figure, simplified and colour-coded after FINALLY Fig. 2.

Fill colour = module family (spectral-domain U-Nets, waveform-domain U-Nets, HiFi-GAN upsampler, SSL
features). Dashed outline = differs from FINALLY (MERT in place of WavLM, added back instead of
replacing; the stage-3 upsampler also sees the full-band input). Read from src/ume/models/hifipp.py
and src/ume/models/stage3.py.

Usage: uv run python scripts/fig_architecture.py
Writes reports/figures/fig_architecture.{png,pdf}.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Patch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/figures"
INK = "#191919"
SPEC, WAVE, UPS, SSL = "#d9ead3", "#d6e4f5", "#fbe5cc", "#e6dcf2"  # module families
FS, LW, H = 6.5, 0.8, 3.0
YM, YT = 9.5, 15.6  # main row, MERT row


def box(ax, x0, w, y, text, fill, new=False):
    ax.add_patch(
        FancyBboxPatch(
            (x0, y - H / 2),
            w,
            H,
            boxstyle="round,pad=0,rounding_size=0.4",
            facecolor=fill,
            edgecolor=INK,
            lw=LW * (1.3 if new else 1),
            linestyle="--" if new else "-",
        )
    )
    ax.text(x0 + w / 2, y, text, ha="center", va="center", fontsize=FS, color=INK, linespacing=1.1)


def arrow(ax, p0, p1):
    ax.annotate(
        "",
        xy=p1,
        xytext=p0,
        arrowprops=dict(arrowstyle="-|>", color=INK, lw=LW, mutation_scale=6, shrinkA=0, shrinkB=0),
    )


def main():
    plt.rcParams.update({"font.family": "serif"})
    fig, ax = plt.subplots(figsize=(6.5, 2.1))
    ax.set_xlim(0, 71)
    ax.set_ylim(0, 20.5)
    ax.axis("off")

    gap = 1.6
    mods = [  # (label, width, fill, differs from FINALLY)
        ("Degraded\ninput", 6.8, "white", False),
        ("Spectral\nUNet", 6.0, SPEC, False),
        (None, 0, None, False),  # the add
        ("Upsampler\n(HiFi-GAN)", 8.4, UPS, False),
        ("WaveUNet", 7.4, WAVE, False),
        ("Spectral\nMaskNet", 6.6, SPEC, False),
        ("Upsample\nWaveUNet", 8.2, WAVE, True),
        ("Output\n48 kHz", 6.4, "white", False),
    ]
    x, spans = 0.6, []
    for lab, w, fill, new in mods:
        if lab is None:
            r = 1.0
            ax.add_patch(Circle((x + r, YM), r, facecolor="white", edgecolor=INK, lw=LW))
            ax.text(x + r, YM, "+", ha="center", va="center", fontsize=FS + 1)
            spans.append((x, x + 2 * r))
            x += 2 * r + gap
            continue
        box(ax, x, w, YM, lab, fill, new)
        spans.append((x, x + w))
        x += w + gap
    for (_a0, a1), (b0, _b1) in zip(spans[:-1], spans[1:], strict=True):
        arrow(ax, (a1, YM), (b0, YM))

    # MERT branch: from the input, added to the SpectralUNet output
    add_x = (spans[2][0] + spans[2][1]) / 2
    mx0 = (spans[0][0] + spans[0][1]) / 2 + 2.0
    mw = add_x - 1.2 - mx0
    box(ax, mx0, mw, YT, "MERT, frozen\n13 layers", SSL, new=True)
    in_x = (spans[0][0] + spans[0][1]) / 2
    ax.plot([in_x, in_x], [YM + H / 2, YT], color=INK, lw=LW)
    arrow(ax, (in_x, YT), (mx0, YT))
    ax.plot([mx0 + mw, add_x], [YT, YT], color=INK, lw=LW)
    arrow(ax, (add_x, YT), (add_x, YM + 1.0))

    # input paths below the main row: raw waveform into the WaveUNet (as in FINALLY) and the
    # full-band 48 kHz input into the stage-3 upsampler (differs from FINALLY)
    for dx, y, tgt, lab, dashed in [
        (-1.6, 5.6, spans[4], "raw input waveform", False),
        (1.6, 3.4, spans[6], "full-band input at 48 kHz", True),
    ]:
        x0, x1 = in_x + dx, (tgt[0] + tgt[1]) / 2
        ls = "--" if dashed else "-"
        ax.plot([x0, x0, x1], [YM - H / 2, y, y], color=INK, lw=LW, linestyle=ls)
        ax.annotate(
            "",
            xy=(x1, YM - H / 2),
            xytext=(x1, y),
            arrowprops=dict(
                arrowstyle="-|>",
                color=INK,
                lw=LW,
                mutation_scale=6,
                shrinkA=0,
                shrinkB=0,
                linestyle=ls,
            ),
        )
        ax.text((x0 + x1) / 2 + 6, y + 0.35, lab, ha="center", va="bottom", fontsize=FS - 1)

    # stage bands behind the modules (FINALLY-style colour by stage)
    for (s0, s1), fill, lab in [
        ((spans[1][0] - 0.8, spans[5][1] + 0.8), "#f1f1f1", "Stages 1 and 2, 16 kHz"),
        ((spans[6][0] - 0.8, spans[6][1] + 0.8), "#fdf3d4", "Stage 3, 48 kHz"),
    ]:
        ax.add_patch(
            FancyBboxPatch(
                (s0, 2.2),
                s1 - s0,
                YM + H / 2 + 0.8 - 2.2,
                boxstyle="round,pad=0,rounding_size=0.6",
                facecolor=fill,
                edgecolor="none",
                zorder=0,
            )
        )
        ax.text((s0 + s1) / 2, 1.1, lab, ha="center", va="center", fontsize=FS, style="italic")

    legend = [
        Patch(facecolor=SPEC, edgecolor=INK, lw=0.5, label="spectral domain"),
        Patch(facecolor=WAVE, edgecolor=INK, lw=0.5, label="waveform domain"),
        Patch(facecolor=UPS, edgecolor=INK, lw=0.5, label="upsampler"),
        Patch(facecolor=SSL, edgecolor=INK, lw=0.5, label="pretrained features"),
        Patch(
            facecolor="white", edgecolor=INK, lw=0.8, linestyle="--", label="differs from FINALLY"
        ),
    ]
    ax.legend(
        handles=legend,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.05),
        ncol=2,
        fontsize=FS - 0.5,
        frameon=False,
        handlelength=1.4,
        columnspacing=1.0,
        handletextpad=0.5,
    )

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_architecture.{ext}", dpi=200, bbox_inches="tight")
    print("wrote", OUT / "fig_architecture.png")


if __name__ == "__main__":
    main()
