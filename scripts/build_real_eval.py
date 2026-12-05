"""Cut the real iPhone recording sessions into 10 s reference-free eval clips, one folder per split.

Session → split comes from configs/splits.yaml (real_iphone); file → session from
data/labels/real_recordings.yaml. Audio is decoded with ffmpeg, downmixed to mono, resampled
to the config rate with torchaudio (Kaiser sinc), cut into non-overlapping chunks, and gained to
the same loudness as the degraded side of the synthetic pairs.

    uv run python scripts/build_real_eval.py [--config configs/real_iphone_v1.yaml]
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

REPO = Path(__file__).resolve().parents[1]


def lufs(x: np.ndarray, sr: int) -> float:
    """BS.1770 integrated loudness, same function as scripts/build_pairs.py."""
    import torch
    import torchaudio.functional as AF

    return float(AF.loudness(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None], sr))


def decode(path: Path, sr: int, mono: bool) -> np.ndarray:
    """Decode with ffmpeg at the file's own rate, then resample with torchaudio (Kaiser sinc)."""
    import torch
    import torchaudio.functional as AF

    file_sr = int(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate",
         "-of", "default=nw=1:nk=1", str(path)], capture_output=True, text=True, check=True,
    ).stdout.strip())  # fmt: skip
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1" if mono else "2",
           "-f", "f32le", "-"]  # fmt: skip
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    x = np.frombuffer(raw, dtype=np.float32).copy()
    if file_sr != sr:
        x = AF.resample(torch.from_numpy(x), file_sr, sr, lowpass_filter_width=64,
                        rolloff=0.9475937167399596, resampling_method="sinc_interp_kaiser",
                        beta=14.769656459379492).numpy()  # fmt: skip
    return x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/real_iphone_v1.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load((REPO / args.config).read_text())
    sr = cfg["sr"]
    out = REPO / cfg["out_dir"]

    source = cfg.get("splits_source", "real_iphone")
    alloc = yaml.safe_load((REPO / cfg["splits_config"]).read_text())["sources"][source]
    split_of_session = {
        s: split for split, sessions in alloc["allocation"].items() for s in sessions
    }
    labels = yaml.safe_load((REPO / cfg["labels"]).read_text())
    exts = cfg.get("extensions", [".mov"])
    files = sorted(p for p in (REPO / cfg["raw_dir"]).iterdir() if p.suffix.lower() in exts)

    n = int(cfg["chunk_s"] * sr)
    rows = []
    for f in files:
        session = (labels.get(f.stem) or {}).get("session")
        split = split_of_session.get(session)
        if split is None:
            continue
        x = decode(f, sr, cfg["mono"])
        (out / split).mkdir(parents=True, exist_ok=True)
        for c, start in enumerate(range(0, len(x) - n + 1, n)):
            y = x[start : start + n]
            ld = lufs(y, sr)
            if not np.isfinite(ld) or ld < cfg["min_lufs"]:
                continue
            g = 10 ** ((cfg["target_lufs"] - ld) / 20)
            if np.abs(y).max() * g > cfg["peak_ceiling"]:
                g = cfg["peak_ceiling"] / float(np.abs(y).max())
            rel = Path(split) / f"{f.stem}_{c:03d}.flac"
            sf.write(out / rel, y * g, sr, format="FLAC", subtype=cfg["subtype"])
            rows.append({"split": split, "session": session, "source": f.name, "chunk": c,
                         "start_s": round(start / sr, 2), "file": str(rel),
                         "input_lufs": round(ld, 2), "gain": round(g, 6)})  # fmt: skip

    with open(out / "index.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for r in rows:
        s = summary.setdefault(r["split"], {"sessions": set(), "clips": 0})
        s["sessions"].add(r["session"])
        s["clips"] += 1
    summary = {k: {"sessions": sorted(v["sessions"]), "clips": v["clips"],
                   "minutes": round(v["clips"] * cfg["chunk_s"] / 60, 1)}
               for k, v in summary.items()}  # fmt: skip
    info = {"name": cfg["name"], "built": datetime.datetime.now().isoformat(timespec="seconds"),
            "splits": summary, "config": cfg}  # fmt: skip
    (out / "dataset.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
