"""Build the RWC jazz clean set: mono 24-bit FLAC per piece plus a manifest with splits.

Splits come from configs/clean_rwcjazz_v1.yaml: test (jazz
synthetic test), kad_ref (studio reference set for KAD), train_dev, train.
The manifest has the columns scripts/build_pairs.py reads, so pairs can be built from it.

    uv run python scripts/build_rwc_jazz.py [--config configs/clean_rwcjazz_v1.yaml]
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

REPO = Path(__file__).resolve().parents[1]
COLS = ["song_id", "song", "artist", "group", "genre", "duration_s", "included", "split",
        "instruments", "singer", "sample_rate", "path"]  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/clean_rwcjazz_v1.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load((REPO / args.config).read_text())
    sr = cfg["sr"]
    out = REPO / cfg["out_dir"]
    (out / "audio").mkdir(parents=True, exist_ok=True)

    group_of = {a: g for g, names in cfg["groups"].items() for a in names}
    with open(REPO / cfg["metadata"], newline="") as fh:
        meta = [r for r in csv.DictReader(fh, delimiter=";") if r["GenreMain"] == cfg["genre"]]

    rows = []
    for m in meta:
        src = REPO / cfg["rwc_root"] / f"RWC-{m['CollID']}" / f"{m['RWCID']}.wav"
        x, file_sr = sf.read(src, dtype="float32", always_2d=True)
        if file_sr != sr and not cfg["audio"].get("resample"):
            raise ValueError(f"{src}: {file_sr} Hz, config says {sr}")
        if cfg["audio"]["trim_to_metadata"]:
            a, b = float(m["audio_start"]), float(m["audio_end"])
            x = x[int(a * file_sr) : int(np.ceil(b * file_sr))]
        if cfg["audio"]["mono"]:
            x = x.mean(axis=1)
        if file_sr != sr:  # v2 (48 kHz): same Kaiser sinc as build_real_eval.py
            import torch
            import torchaudio.functional as AF

            x = AF.resample(torch.from_numpy(np.ascontiguousarray(x.T)), file_sr, sr,
                            lowpass_filter_width=64, rolloff=0.9475937167399596,
                            resampling_method="sinc_interp_kaiser",
                            beta=14.769656459379492).numpy().T  # fmt: skip
        rel = Path("audio") / f"{m['RWCID']}.flac"
        sf.write(out / rel, x, sr, format="FLAC", subtype=cfg["audio"]["subtype"])
        group = group_of.get(m["Artist"], m["Artist"])
        rows.append({
            "song_id": m["RWCID"], "song": m["Title"], "artist": m["Artist"], "group": group,
            "genre": "jazz", "duration_s": round(len(x) / sr, 2), "included": "True",
            "split": cfg["split_of_group"].get(group, "train"),
            "instruments": m["LiveInstruments"], "singer": m["SingerInformation"],
            "sample_rate": sr, "path": str(rel),
        })  # fmt: skip

    with open(out / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)

    splits = {}
    for r in rows:
        s = splits.setdefault(r["split"], {"pieces": 0, "hours": 0.0, "groups": set()})
        s["pieces"] += 1
        s["hours"] += r["duration_s"] / 3600
        s["groups"].add(r["group"])
    # musician groups must not cross splits
    seen: dict[str, str] = {}
    for r in rows:
        assert seen.setdefault(r["group"], r["split"]) == r["split"], r["group"]
    summary = {k: {"pieces": v["pieces"], "hours": round(v["hours"], 2),
                   "groups": len(v["groups"])} for k, v in splits.items()}  # fmt: skip
    info = {"name": cfg["name"], "built": datetime.datetime.now().isoformat(timespec="seconds"),
            "splits": summary, "config": cfg}  # fmt: skip
    (out / "dataset.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
