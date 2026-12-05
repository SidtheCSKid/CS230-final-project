"""Catalog the real phone recordings: metadata, audio stats, and a visual contact sheet per clip.

For every video in the raw folder:
  - container metadata (device, iOS, date, duration, audio codec/rate/channels/bitrate)
  - audio stats on the decoded track (peak, RMS percentiles, crest factor, L/R correlation,
    clipped-sample fraction, approximate low-pass cutoff)
  - a contact sheet PNG: evenly spaced video frames + log spectrogram + loudness envelope,
    so the content (who is playing, room, distance) can be checked by eye

Outputs (all gitignored):
  data/meta/real/catalog.csv               one row per recording (machine-measured fields only)
  data/cache/real_catalog/sheets/<id>.png  contact sheets
Hand labels (content, room, split) live separately in data/labels/real_recordings.yaml.

Config: configs/real_catalog.yaml
Usage: uv run python scripts/catalog_real.py [--only IMG_2982 ...]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import signal  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def probe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams",
         str(path)],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    info = json.loads(out)
    tags = info["format"].get("tags", {})
    a = next(s for s in info["streams"] if s["codec_type"] == "audio")
    v = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    return {
        "id": path.stem,
        "file": str(path.relative_to(ROOT)),
        "device": tags.get("com.apple.quicktime.model", ""),
        "ios": tags.get("com.apple.quicktime.software", ""),
        "created_utc": tags.get("creation_time", "")[:19],
        "duration_s": round(float(info["format"]["duration"]), 2),
        "audio_codec": a.get("codec_name", ""),
        "audio_profile": a.get("profile", ""),
        "sr": int(a["sample_rate"]),
        "channels": int(a["channels"]),
        "audio_kbps": round(int(a.get("bit_rate", 0)) / 1000),
        "video": f"{v['width']}x{v['height']} {v['codec_name']}" if v else "",
    }


def decode_audio(path: Path, sr: int, channels: int) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", str(path), "-vn", "-f", "f32le",
         "-ac", str(channels), "-ar", str(sr), "pipe:1"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, channels)


def db(x: np.ndarray | float) -> np.ndarray | float:
    return 20 * np.log10(np.maximum(x, 1e-12))


def lowpass_cutoff_hz(mono: np.ndarray, sr: int, cfg: dict) -> tuple[float, np.ndarray, np.ndarray]:
    """Highest frequency whose long-term PSD is within `cutoff_drop_db` of the ref-band median.

    Approximate: a heuristic for where the codec/device low-pass sits, not a measured filter edge.
    """
    f, p = signal.welch(mono, fs=sr, nperseg=8192)
    pdb = 10 * np.log10(p + 1e-20)
    lo, hi = cfg["cutoff_ref_band_hz"]
    ref = np.median(pdb[(f >= lo) & (f <= hi)])
    above = np.where(pdb > ref - cfg["cutoff_drop_db"])[0]
    return float(f[above[-1]]), f, pdb


def audio_stats(x: np.ndarray, sr: int, cfg: dict) -> tuple[dict, dict]:
    mono = x.mean(axis=1)
    hop = int(cfg["rms_window_s"] * sr)
    n = len(mono) // hop
    rms_frames = np.sqrt(np.mean(mono[: n * hop].reshape(n, hop) ** 2, axis=1))
    rms_db = db(rms_frames)
    active = rms_db > cfg["silence_floor_dbfs"]  # skip digital silence
    p5, p50, p95 = np.percentile(rms_db[active], [5, 50, 95]) if active.any() else (np.nan,) * 3
    peak = float(np.abs(x).max())
    total_rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
    corr = float(np.corrcoef(x[:, 0], x[:, 1])[0, 1]) if x.shape[1] == 2 else np.nan
    cutoff, f, pdb = lowpass_cutoff_hz(mono, sr, cfg)
    stats = {
        "peak_dbfs": round(float(db(peak)), 2),
        "rms_p5_dbfs": round(float(p5), 1),
        "rms_p50_dbfs": round(float(p50), 1),
        "rms_p95_dbfs": round(float(p95), 1),
        "crest_db": round(float(db(peak) - db(total_rms)), 1),
        "clipped_frac": float(f"{np.mean(np.abs(x) >= 0.999):.2e}"),
        "lr_corr": round(corr, 3) if np.isfinite(corr) else "",
        "lowpass_hz_approx": round(cutoff, -1),
    }
    curves = {"rms_db": rms_db, "rms_t": np.arange(n) * hop / sr, "psd_f": f, "psd_db": pdb}
    return stats, curves


def grab_frame(path: Path, t: float, height: int) -> Image.Image | None:
    out = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(path), "-frames:v", "1",
         "-vf", f"scale=-2:{height}", "-f", "image2pipe", "-vcodec", "png", "pipe:1"],
        capture_output=True,
    ).stdout  # fmt: skip
    return Image.open(io.BytesIO(out)).convert("RGB") if out else None


def contact_sheet(
    path: Path, meta: dict, stats: dict, mono: np.ndarray, sr: int, curves: dict, out: Path,
    cfg: dict,
) -> None:
    dur = meta["duration_s"]
    n = cfg["n_frames"]
    times = [dur * (i + 0.5) / n for i in range(n)]
    frames = [grab_frame(path, t, cfg["frame_height"]) for t in times]

    fig = plt.figure(figsize=(16, 13), dpi=80)
    gs = fig.add_gridspec(4, 4, height_ratios=[1, 1, 1.1, 0.6], hspace=0.35, wspace=0.05)
    for i, (t, im) in enumerate(zip(times, frames, strict=True)):
        ax = fig.add_subplot(gs[i // 4, i % 4])
        if im is not None:
            ax.imshow(im)
        ax.set_title(f"{int(t // 60)}:{int(t % 60):02d}", fontsize=10)
        ax.axis("off")

    ax = fig.add_subplot(gs[2, :3])
    step = max(1, len(mono) // (sr * 600))  # keep the STFT cheap on long files
    ax.specgram(mono[::step], NFFT=2048, Fs=sr / step, noverlap=1024, cmap="magma", vmin=-130)
    ax.set_ylabel("Hz")
    ax.set_title("spectrogram (mono)" + (f", decimated x{step}" if step > 1 else ""), fontsize=10)
    ax2 = fig.add_subplot(gs[2, 3])
    ax2.plot(curves["psd_db"], curves["psd_f"] / 1000, lw=0.8)
    ax2.axhline(stats["lowpass_hz_approx"] / 1000, color="r", lw=0.8, ls="--")
    ax2.set_title("long-term PSD (dB), cutoff dashed", fontsize=10)
    ax2.set_yticks([])
    ax3 = fig.add_subplot(gs[3, :3])
    ax3.plot(curves["rms_t"], curves["rms_db"], lw=0.8)
    ax3.set_ylim(-70, 0)
    ax3.set_xlim(0, dur)
    ax3.set_ylabel("RMS dBFS (400 ms)")
    ax3.set_xlabel("s")

    fig.suptitle(
        f"{meta['id']}  |  {meta['device']}, iOS {meta['ios']}  |  {meta['created_utc']} UTC  |  "
        f"{dur / 60:.1f} min  |  {meta['audio_codec']} {sr / 1000:g} kHz "
        f"{meta['channels']}ch {meta['audio_kbps']} kb/s\n"
        f"peak {stats['peak_dbfs']} dBFS, RMS p5/50/95 {stats['rms_p5_dbfs']}/"
        f"{stats['rms_p50_dbfs']}/{stats['rms_p95_dbfs']}, crest {stats['crest_db']} dB, "
        f"L/R corr {stats['lr_corr']}, "
        f"cutoff ~{stats['lowpass_hz_approx'] / 1000:.1f} kHz",
        fontsize=12,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/real_catalog.yaml")
    ap.add_argument("--only", nargs="*", help="recording ids to (re)process")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config))

    raw = ROOT / cfg["raw_dir"]
    csv_path = ROOT / cfg["catalog_csv"]
    rows = {}
    if csv_path.exists():
        with open(csv_path) as fh:
            rows = {r["id"]: r for r in csv.DictReader(fh)}

    videos = sorted(p for p in raw.iterdir() if p.suffix.lower() == ".mov")
    for p in videos:
        if args.only and p.stem not in args.only:
            continue
        meta = probe(p)
        x = decode_audio(p, meta["sr"], meta["channels"])
        sr = meta["sr"]
        stats, curves = audio_stats(x, sr, cfg["stats"])
        sheet = ROOT / cfg["sheets_dir"] / f"{p.stem}.png"
        contact_sheet(p, meta, stats, x.mean(axis=1), sr, curves, sheet, cfg["sheet"])
        rows[p.stem] = {**meta, **stats}
        print(f"{p.stem}: {meta['device']}, {meta['duration_s'] / 60:.1f} min, {stats}", flush=True)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = [rows[k] for k in sorted(rows)]
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ordered[0].keys()))
        w.writeheader()
        w.writerows(ordered)
    print(f"wrote {csv_path.relative_to(ROOT)} ({len(ordered)} rows)")


if __name__ == "__main__":
    main()
