"""Precompute synthetic (degraded, clean) training pairs from a clean manifest.

Design: 10 s chunks + 2 s pre-roll, K variants per train chunk,
degraded FLAC + params, target not copied, and a shared loudness gain (stage D8.3). Degradation
draws come from configs/deg_v1.yaml via ume.data.degrade.sample_params; split='test' uses the
held-out phones.

Per song, one worker renders every chunk x variant and writes `<split>/<song_id>/done.jsonl`.
Reruns skip songs that have it, so an interrupted build resumes. At the end the per-song records
are merged into `index.csv` (one row per pair) and `params.jsonl` (the full sampled parameters).

Seeds: each pair's rng is default_rng([seed, song_key, chunk, k, try]), so any pair can be
re-rendered from its index row.

Usage:
  uv run python scripts/build_pairs.py [--config configs/pairs_moisesdb2_deg1.yaml]
      [--songs N] [--out DIR]
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from tqdm import tqdm

REPO = Path(__file__).resolve().parents[1]
COLS = ["split", "song_id", "artist", "genre", "chunk", "k", "file", "clean_path", "start", "n",
        "gain", "seed_key", "tries", "degraded_lufs", "clean_lufs"]  # fmt: skip


def lufs(x: np.ndarray, sr: int) -> float:
    import torch
    import torchaudio.functional as AF

    return float(AF.loudness(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None], sr))


def song_key(song_id: str) -> int:
    """Stable per-song seed. MoisesDB UUIDs keep their original hex key (so pairs_moisesdb2_deg1
    seeds are unchanged); other ids (e.g. RWC_J015) use CRC32."""
    try:
        return int(song_id.replace("-", "")[:8], 16)
    except ValueError:
        return zlib.crc32(song_id.encode())


def render_song(row: dict, cfg: dict, deg_cfg: dict, out_dir: Path) -> list[dict]:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch

    torch.set_num_threads(1)
    from ume.data import degrade as D

    sr = cfg["sr"]
    split, sid = row["split"], row["song_id"]
    clean_path = Path(row["clean_path"])
    x, file_sr = sf.read(REPO / clean_path, dtype="float32")
    if file_sr != sr:
        raise ValueError(f"{clean_path}: {file_sr} Hz, config says {sr}")
    x = x.mean(axis=1) if x.ndim == 2 else x
    n, n_pre = int(cfg["chunk_s"] * sr), int(cfg["preroll_s"] * sr)
    song_dir = out_dir / split / sid
    song_dir.mkdir(parents=True, exist_ok=True)
    recs = []
    for c, start in enumerate(range(0, len(x) - n + 1, n)):
        clean = x[start : start + n]
        c_lufs = lufs(clean, sr)
        if not np.isfinite(c_lufs) or c_lufs < cfg["min_clean_lufs"]:
            continue
        seg = np.concatenate([np.zeros(max(n_pre - start, 0), np.float32),
                              x[max(start - n_pre, 0) : start + n]])  # fmt: skip
        for k in range(cfg["variants"][split]):
            for t in range(cfg["max_tries"]):
                rng = np.random.default_rng([cfg["seed"], song_key(sid), c, k, t])
                params = D.sample_params(rng, deg_cfg, split=split)
                try:
                    y = D.degrade(seg, sr, params)[n_pre:]
                except RuntimeError:  # alignment check failed; redraw
                    continue
                break
            else:
                print(f"skip {sid} chunk {c} k {k}: {cfg['max_tries']} failed draws")
                continue
            d_lufs = lufs(y, sr)
            if not np.isfinite(d_lufs):
                continue
            g = 10 ** ((cfg["target_lufs"] - d_lufs) / 20)
            peak = max(float(np.abs(y).max()), float(np.abs(clean).max())) * g
            if peak > cfg["peak_ceiling"]:
                g *= cfg["peak_ceiling"] / peak
            f = song_dir / f"{c:03d}_{k}.flac"
            sf.write(f, y * g, sr, format="FLAC", subtype=cfg["subtype"])
            recs.append({
                "split": split, "song_id": sid, "artist": row["artist"], "genre": row["genre"],
                "chunk": c, "k": k, "file": str(f.relative_to(out_dir)),
                "clean_path": str(clean_path), "start": start, "n": n, "gain": round(g, 6),
                "seed_key": [cfg["seed"], song_key(sid), c, k, t], "tries": t + 1,
                "degraded_lufs": round(d_lufs, 2), "clean_lufs": round(c_lufs, 2),
                "params": params,
            })  # fmt: skip
    with (song_dir / "done.jsonl").open("w") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
    return recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pairs_moisesdb2_deg1.yaml")
    ap.add_argument("--songs", type=int, default=None, help="first N songs per split (pilot)")
    ap.add_argument("--out", default=None, help="override out_dir (e.g. on the USB disk)")
    args = ap.parse_args()
    cfg = yaml.safe_load((REPO / args.config).read_text())
    deg_cfg = yaml.safe_load((REPO / cfg["degradation"]).read_text())
    out_dir = Path(args.out or REPO / cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    man = REPO / cfg["clean_manifest"]
    with open(man, newline="") as fh:
        # only the splits this config renders (e.g. a test-only set from a multi-split manifest)
        rows = [r for r in csv.DictReader(fh)
                if r["included"] == "True" and r["split"] in cfg["variants"]]  # fmt: skip
    for r in rows:
        r["clean_path"] = str((man.parent / r["path"]).relative_to(REPO))
    if args.songs:
        rows = [r for s in cfg["variants"]
                for r in [q for q in rows if q["split"] == s][: args.songs]]  # fmt: skip

    todo = [r for r in rows if not (out_dir / r["split"] / r["song_id"] / "done.jsonl").exists()]
    print(f"{len(rows)} songs, {len(rows) - len(todo)} already done, writing to {out_dir}")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=cfg["workers"]) as ex:
        futs = [ex.submit(render_song, r, cfg, deg_cfg, out_dir) for r in todo]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="songs"):
            fut.result()

    recs = []
    for r in rows:
        with (out_dir / r["split"] / r["song_id"] / "done.jsonl").open() as fh:
            recs += [json.loads(line) for line in fh]
    with open(out_dir / "index.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for r in recs:
            w.writerow(r | {"seed_key": "-".join(map(str, r["seed_key"]))})
    with open(out_dir / "params.jsonl", "w") as fh:
        for r in recs:
            fh.write(json.dumps({"file": r["file"], "params": r["params"]}) + "\n")

    def summ(split):
        rs = [r for r in recs if r["split"] == split]
        return {"songs": len({r["song_id"] for r in rs}), "pairs": len(rs),
                "degraded_hours": round(sum(r["n"] for r in rs) / cfg["sr"] / 3600, 2),
                "clean_hours": round(len({(r["song_id"], r["chunk"]) for r in rs})
                                     * cfg["chunk_s"] / 3600, 2)}  # fmt: skip

    info = {"name": cfg["name"], "built": datetime.datetime.now().isoformat(timespec="seconds"),
            "build_s": round(time.time() - t0), "pilot_songs_per_split": args.songs,
            "splits": {s: summ(s) for s in cfg["variants"]},
            "retried": sum(r["tries"] > 1 for r in recs),
            "config": cfg, "degradation_config": deg_cfg}  # fmt: skip
    (out_dir / "dataset.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info["splits"], indent=1), f"\nretried: {info['retried']}")


if __name__ == "__main__":
    main()
