"""Final-report results figures.

Fig 2 / 3: listening test, my model vs input and baselines vs input + full model; (a) mean ± 95% CI, (b) rating spread, (c–e) per song.
Fig 3: LSD on the synthetic test sets, one small panel per metric, input as a dashed reference.

Usage: uv run python scripts/fig_results.py [--offline]
  Pulls listening ratings from Supabase (configs/listening_test_v1.yaml, key in .env) and caches them to
  runs/listen/listening_test_v1/responses.json; --offline uses the cache. LSD means come from
  runs/eval_s29/summary.csv (input, dsp, s1, s2, s2r) and runs/eval_s3_25k/summary.csv (s3 @25k).
Writes reports/figures/fig_listening.{png,pdf} and fig_lsd.{png,pdf}.
"""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "reports/figures"
CACHE = ROOT / "runs/listen/listening_test_v1/responses.json"

NAME = {
    "s3": "Full model",
    "bandlab": "BandLab",
    "input": "Input",
    "sonicmaster": "SonicMaster",
    "dsp": "Signal processing",
    "s2r": "Stages 1\u20132 only",
    "s1": "Stage 1 only",
}
OURS = {"s1", "s2", "s2r", "s3"}
C_OURS, C_BASE, C_INPUT = (
    "#257de0",
    "#8a8a8a",
    "#191919",
)  # reference palette slot 1, neutral gray, text ink
REC = {
    "IMG_2969.MOV": "\u201cWarna\u201d",
    "youngarts2026_billies_bounce.mp3": "\u201cBillie's Bounce\u201d",
    "sixofspades_reel_CyMv6JeJHda.mp4": "\u201cHow Deep Is Your Love\u201d",
}  # source -> song title
LIKERT = ["Bad", "Poor", "Fair", "Good", "Excellent"]
C_LIKERT = [
    "#d93636",
    "#f08a8a",
    "#dedede",
    "#6aabf1",
    "#1b64be",
]  # same diverging scale as the results monitor


def color(k):
    return (
        C_OURS if k == "s3" else C_INPUT
    )  # one ink for every row; only the full model is accented


# two comparisons, each with the input on top (fixed order, no score sorting)
MODEL_ROWS = ["input", "s1", "s2r", "s3"]  # my model's stages vs the input
BASELINE_ROWS = ["input", "dsp", "sonicmaster", "bandlab", "s3"]  # outside baselines vs input and full model
ALL_ROWS = ["input", "s1", "s2r", "s3", "dsp", "sonicmaster", "bandlab"]  # every version in one figure; sorted by mean at plot time


def layout(keys):
    """Row y-positions, first key at the top."""
    return {k: -i for i, k in enumerate(keys)}


def label_rows(ax, y):
    ax.set_yticks(list(y.values()), [NAME[k] for k in y])


def load_rows(offline):
    if offline:
        return json.loads(CACHE.read_text())
    import serve_listen_results as s

    cfg = yaml.safe_load(open(ROOT / "configs/listening_test_v1.yaml"))["results"]
    rows = s.fetch_rows(cfg, s.secret_key())
    ex, pre = set(cfg["exclude_pids"]), tuple(p.lower() for p in cfg["exclude_pid_prefix"])
    rows = [r for r in rows if r["pid"] not in ex and not r["pid"].lower().startswith(pre)]
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(rows))
    return rows


def mean_ci(v):
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))
    return m, 1.96 * sd / math.sqrt(len(v))


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="0.9", lw=0.6)
    ax.set_axisbelow(True)


def fig_listening(rows, keys, name, per_song=True, sort=False):
    all_r, per_rec = defaultdict(list), defaultdict(lambda: defaultdict(list))
    for r in rows:
        for t in r["payload"]["trials"]:
            for k, v in t["rating"].items():
                all_r[k].append(v)
                per_rec[k][t["source"]].append(v)
    stats = {k: mean_ci(v) for k, v in all_r.items()}
    if sort:
        keys = sorted(keys, key=lambda k: -stats[k][0])  # highest mean (full model) on top
    y = layout(keys)
    order = list(y)
    n_l = len(rows)
    print(
        "listeners",
        n_l,
        {k: (round(m, 2), round(c, 2), len(all_r[k])) for k, (m, c) in stats.items()},
    )

    if per_song:
        fig = plt.figure(figsize=(6.5, 1.6 + 0.45 * len(keys)))
        gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.55, wspace=0.12)
    else:
        fig = plt.figure(figsize=(6.5, 0.5 + 0.22 * len(keys)))
        gs = fig.add_gridspec(1, 3, wspace=0.12)
    ax_m = fig.add_subplot(gs[0, 0])
    ax_d = fig.add_subplot(gs[0, 1:], sharey=ax_m)

    # (a) mean with 95% CI
    for k in order:
        m, c = stats[k]
        ax_m.errorbar(
            m,
            y[k],
            xerr=c,
            fmt="o",
            ms=4.5,
            color=color(k),
            ecolor=color(k),
            elinewidth=1.3,
            capsize=0,
        )
        ax_m.text(
            m + c + 0.06,
            y[k],
            f"{m:.2f}",
            va="center",
            fontsize=6.5,
            color="0.25",
            bbox=dict(fc="white", ec="none", pad=0.5),
        )
    ax_m.axvline(stats["input"][0], color=C_INPUT, lw=0.7, ls="--", zorder=0)
    ax_m.set_xlim(1.5, 4.5)
    ax_m.set_xticks([2, 3, 4])
    label_rows(ax_m, y)
    ax_m.set_xlabel("Mean rating, 95% CI", fontsize=6.5)
    ax_m.set_title(f"(a) Mean, {n_l} listeners", fontsize=7.5, loc="left")
    style(ax_m)

    # (b) how the ratings spread, bars centered on Fair
    for k in order:
        cnt = [all_r[k].count(v) for v in range(1, 6)]
        n = sum(cnt)
        left = -(cnt[0] + cnt[1] + cnt[2] / 2) / n * 100
        for v in range(5):
            w = cnt[v] / n * 100
            if w:
                ax_d.barh(
                    y[k], w, left=left, height=0.62, color=C_LIKERT[v], edgecolor="white", lw=0.8
                )
            left += w
        neg, pos = (cnt[0] + cnt[1]) / n * 100, (cnt[3] + cnt[4]) / n * 100
        ax_d.text(101, y[k], f"{neg:.0f}% \u00b7 {pos:.0f}%", va="center", fontsize=6, color="0.3")
    ax_d.axvline(0, color="0.6", lw=0.7)
    ax_d.set_xlim(-100, 100)
    ax_d.set_xticks([-100, -50, 0, 50, 100], ["100%", "50%", "0", "50%", "100%"])
    ax_d.tick_params(axis="y", labelleft=False)
    ax_d.set_title(
        "(b) How the ratings spread, centered on Fair. Right, % rated 1\u20132 \u00b7 % rated 4\u20135",
        fontsize=7.5,
        loc="left",
    )
    style(ax_d)
    ax_d.legend(
        handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in C_LIKERT],
        labels=[f"{i + 1} {lab}" for i, lab in enumerate(LIKERT)],
        ncol=5,
        fontsize=6,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.12),
        handlelength=1,
        columnspacing=1,
    )

    # (c-e) mean per song
    for i, (src, song) in enumerate(REC.items() if per_song else []):
        ax = fig.add_subplot(gs[1, i], sharey=ax_m)
        st = {k: mean_ci(per_rec[k][src]) for k in order}
        for k in order:
            m, c = st[k]
            ax.errorbar(
                m,
                y[k],
                xerr=c,
                fmt="o",
                ms=3.5,
                color=color(k),
                ecolor=color(k),
                elinewidth=1.2,
                capsize=0,
            )
        ax.axvline(st["input"][0], color=C_INPUT, lw=0.7, ls="--", zorder=0)
        ax.set_xlim(1.5, 4.5)
        ax.set_xticks([2, 3, 4])
        ax.set_title(f"({'cde'[i]}) {song}", fontsize=7.5, loc="left")
        if i:
            ax.tick_params(axis="y", labelleft=False)
        else:
            label_rows(ax, y)
        ax.set_xlabel("Mean rating, 95% CI", fontsize=6.5)
        style(ax)
    save(fig, name)


def read_summary(p):
    d = {}
    for r in csv.DictReader(open(p)):
        d[(r["testset"], r["system"], r["metric"])] = float(r["mean"])
    return d


def fig_lsd():
    d = read_summary(ROOT / "runs/eval_s29/summary.csv")
    d3 = read_summary(ROOT / "runs/eval_s3_25k/summary.csv")
    for (ts, sys_, met), v in d3.items():
        if sys_ == "s3":
            d[(ts, "s3", met)] = v
    panels = [
        ("synth_moisesdb", "lsd16", "MoisesDB, 16 kHz"),
        ("synth_jazz48", "lsd16", "Jazz, 16 kHz"),
        ("synth_jazz48", "lsd48", "Jazz, 48 kHz"),
        ("synth_jazz48", "hf48", "Jazz, above 8 kHz"),
    ]
    y = layout(MODEL_ROWS[::-1])  # full model on top, input at the bottom
    order = list(y)
    fig, axes = plt.subplots(1, 4, figsize=(6.5, 1.6), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, (ts, met, title) in zip(axes, panels, strict=True):
        for k in order:
            v = d.get((ts, k, met))
            if v is None:
                continue
            ax.plot(v, y[k], "o", ms=4.5, color=color(k))
        ax.axvline(d[(ts, "input", met)], color=C_INPUT, lw=0.7, ls="--", zorder=0)
        ax.set_title(title, fontsize=7, loc="left")
        ax.tick_params(axis="x", labelsize=6)
        style(ax)
    label_rows(axes[0], y)
    fig.supxlabel("LSD (lower is closer to the clean signal)", fontsize=7, y=-0.08)
    save(fig, "fig_lsd")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    print("wrote", OUT / f"{name}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    plt.rcParams.update({"font.size": 7, "font.family": "serif"})
    rows = load_rows(a.offline)
    fig_listening(rows, MODEL_ROWS, "fig_listening_model")
    fig_listening(rows, BASELINE_ROWS, "fig_listening_baselines")
    fig_listening(rows, ALL_ROWS, "fig_listening_all", per_song=False, sort=True)
    fig_lsd()


if __name__ == "__main__":
    main()
