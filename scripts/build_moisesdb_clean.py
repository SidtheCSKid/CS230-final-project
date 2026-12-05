"""Build a clean set from MoisesDB: mixes of the kept stems, reverb-filtered, artist-disjoint
splits. v1 dropped vocals (instrumental mixes); v2 keeps every stem.

Stages:
  1. metadata + quality checks for every song (genre, track-length mismatch, duration)
  2. render: for each candidate, sum all stems except any excluded ones, score reverb on that
     mix, write mono FLAC, plus a 20 s preview for the listening page. Cached in scores.jsonl.
  3. select: drop the wettest fraction, assign artist-disjoint splits, write manifest.csv and
     dataset.json. `--select-only` reruns just this stage from the cache (e.g. a new threshold).

manifest.csv is the source of truth: audio/ holds FLACs for every rendered candidate, including
excluded ones, so changing the threshold doesn't need a re-render. Loaders must filter on
`included`.

Usage:
  uv run python scripts/build_moisesdb_clean.py [--config configs/clean_moisesdb_v1.yaml]
      [--select-only]
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from tqdm import tqdm

from ume.data import reverb
from ume.data.listening import preview_window, write_mp3
from ume.data.moisesdb import load_stems, mix_of, read_meta, song_dirs, track_files


def quality(song_dir: Path, cfg: dict) -> dict:
    meta = read_meta(song_dir)
    rec = {"song_id": song_dir.name, "song": meta.get("song"), "artist": meta.get("artist"),
           "genre": meta.get("genre"), "exclude_reason": ""}  # fmt: skip
    lens = [sf.info(str(f)).duration for _, _, f in track_files(song_dir, meta) if f.exists()]
    rec["duration_s"] = round(max(lens), 2) if lens else 0.0
    q = cfg["quality"]
    if meta.get("genre") not in cfg["genres"]:
        rec["exclude_reason"] = "genre"
    elif not lens:
        rec["exclude_reason"] = "no audio"
    elif max(lens) - min(lens) > q["max_stem_length_mismatch_s"]:
        rec["exclude_reason"] = f"track lengths differ ({min(lens):.0f}-{max(lens):.0f} s)"
    elif max(lens) < q["min_duration_s"]:
        rec["exclude_reason"] = "too short"
    return rec


def render(song_dir: Path, cfg: dict) -> dict:
    out_dir = Path(cfg["out_dir"])
    try:
        _, stems, tracks, sr = load_stems(song_dir, exclude=tuple(cfg["exclude_stems"]))
    except ValueError:
        return {"song_id": song_dir.name, "exclude_reason": "no audio after excluding stems"}
    mix = mix_of(stems)  # (samples, 2)
    est = reverb.estimate(mix, sr)
    y = mix.mean(axis=1, keepdims=True) if cfg["audio"]["mono"] else mix
    peak = float(np.abs(y).max())
    gain = min(1.0, cfg["audio"]["peak_ceiling"] / peak) if peak > 0 else 1.0
    path = out_dir / "audio" / f"{song_dir.name}.flac"
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y * gain, sr, format="FLAC", subtype=cfg["audio"]["subtype"])
    p = cfg["preview"]
    start = preview_window(est, len(mix), sr, p)
    name = "instrumental.mp3" if "vocals" in cfg["exclude_stems"] else "mix.mp3"
    prev = Path(p["dir"]) / "audio" / song_dir.name / name
    write_mp3(prev, mix[start : start + int(p["seconds"] * sr)], sr, p)

    def f(v: float) -> float | None:
        return round(v, 4) if np.isfinite(v) else None

    return {
        "song_id": song_dir.name,
        "rt60": f(est.rt60),
        "tail_depth_db": f(est.tail_depth_db),
        "n_decays": est.n_decays,
        "stems_used": "+".join(sorted(stems)),
        "tracks_used": len([t for ts in tracks.values() for t in ts]),
        "sample_rate": sr,
        "peak_gain_db": round(float(20 * np.log10(gain)), 2),
        "path": str(path.relative_to(out_dir)),
        "preview": str(prev.relative_to(p["dir"])),
        "preview_start_s": round(start / sr, 1),
    }


def assign_splits(rows: list[dict], cfg: dict) -> None:
    """Artist-disjoint split, greedy by hours: biggest artists first, each to the split that is
    furthest below its target share. Ties broken by a seeded shuffle."""
    fr = cfg["splits"]["fractions"]
    rng = np.random.default_rng(cfg["splits"]["seed"])
    hours: dict[str, float] = {}
    for r in rows:
        hours[r["artist"]] = hours.get(r["artist"], 0.0) + r["duration_s"] / 3600
    artists = list(hours)
    rng.shuffle(artists)
    artists.sort(key=lambda a: -hours[a])  # stable sort keeps the shuffle among equal sizes
    total = sum(hours.values())
    got = dict.fromkeys(fr, 0.0)
    where = {}
    for a in artists:
        s = max(fr, key=lambda k: fr[k] * total - got[k])
        where[a] = s
        got[s] += hours[a]
    for r in rows:
        r["split"] = where[r["artist"]]


def select(cfg: dict, qrecs: list[dict], rrecs: dict[str, dict]) -> None:
    out_dir = Path(cfg["out_dir"])
    rows = []
    for q in qrecs:
        r = dict(q) | rrecs.get(q["song_id"], {})
        r["exclude_reason"] = q["exclude_reason"] or rrecs.get(q["song_id"], {}).get(
            "exclude_reason", ""
        )
        if not r["exclude_reason"] and r.get("rt60") is None:
            r["exclude_reason"] = "no reverb estimate"
        rows.append(r)
    cand = [r for r in rows if not r["exclude_reason"]]
    rf = cfg["reverb_filter"]
    thr = float(np.quantile([r[rf["score"]] for r in cand], 1 - rf["drop_top_fraction"]))
    for r in cand:
        if r[rf["score"]] > thr:
            r["exclude_reason"] = f"reverb: {rf['score']} {r[rf['score']]:.2f} > {thr:.2f}"
    keep = [r for r in rows if not r["exclude_reason"]]
    assign_splits(keep, cfg)
    for r in rows:
        r["included"] = not r["exclude_reason"]
        r.setdefault("split", "")

    cols = ["song_id", "song", "artist", "genre", "duration_s", "included", "split",
            "exclude_reason", "rt60", "tail_depth_db", "n_decays", "stems_used", "tracks_used",
            "sample_rate", "peak_gain_db", "path", "preview", "preview_start_s"]  # fmt: skip
    rows.sort(key=lambda r: (not r["included"], r["split"], r["genre"], r["song"] or ""))
    with open(out_dir / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    def summary(rs):
        return {"songs": len(rs), "hours": round(sum(r["duration_s"] for r in rs) / 3600, 2)}

    reasons: dict[str, int] = {}
    for r in rows:
        if r["exclude_reason"]:
            k = r["exclude_reason"].split(":")[0].split(" (")[0]
            reasons[k] = reasons.get(k, 0) + 1
    try:
        git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True).stdout.strip()  # fmt: skip
    except OSError:
        git = ""
    info = {
        "name": cfg["name"],
        "built": datetime.datetime.now().isoformat(timespec="seconds"),
        "git": git,
        "reverb_threshold": {"score": rf["score"], "value": round(thr, 4),
                             "drop_top_fraction": rf["drop_top_fraction"]},  # fmt: skip
        "included": summary(keep),
        "splits": {s: summary([r for r in keep if r["split"] == s])
                   for s in cfg["splits"]["fractions"]},  # fmt: skip
        "genres_included": {g: summary([r for r in keep if r["genre"] == g])
                            for g in sorted({r["genre"] for r in keep})},  # fmt: skip
        "excluded_by_reason": reasons,
        "config": cfg,
    }
    (out_dir / "dataset.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: info[k] for k in ("reverb_threshold", "included", "splits",
                                           "excluded_by_reason")}, indent=1))  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/clean_moisesdb_v1.yaml")
    ap.add_argument("--select-only", action="store_true", help="reuse scores.jsonl, no render")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / "scores.jsonl"

    songs = song_dirs(cfg["moisesdb_root"])
    qrecs = [quality(s, cfg) for s in tqdm(songs, desc="metadata")]
    if args.select_only:
        rrecs = {json.loads(line)["song_id"]: json.loads(line) for line in cache.open()}
    else:
        todo = [s for s, q in zip(songs, qrecs, strict=True) if not q["exclude_reason"]]
        rrecs = {}
        with ProcessPoolExecutor(max_workers=cfg["workers"]) as ex:
            futs = {ex.submit(render, s, cfg): s for s in todo}
            for fut in tqdm(as_completed(futs), total=len(futs), desc="render"):
                r = fut.result()
                rrecs[r["song_id"]] = r
        with cache.open("w") as fh:
            for r in rrecs.values():
                fh.write(json.dumps(r) + "\n")
    select(cfg, qrecs, rrecs)


if __name__ == "__main__":
    main()
