"""Run a non-learned baseline over the eval test sets and write its outputs.

Systems: identity (unprocessed input), clean (reference ceiling; synthetic sets only),
dsp (configs/dsp_v1.yaml). Outputs: runs/baselines/<system>/<testset>/<file>.flac + index.csv.

    uv run python scripts/run_baseline.py --build-ltas            # once, for the dsp EQ target
    uv run python scripts/run_baseline.py --system dsp [--testsets synth_jazz48 real_dev]
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from tqdm import tqdm

from ume.data.pairs import load_pair, read_index
from ume.eval import baselines as B
from ume.utils.audio import resample

REPO = Path(__file__).resolve().parents[1]


def build_ltas(dsp_cfg: dict) -> None:
    """Mean power spectrum of the clean training mixes, each first set to the target loudness."""
    eq, sr = dsp_cfg["eq"], dsp_cfg["sr"]
    n_fft, hop = dsp_cfg["stft"]["n_fft"], dsp_cfg["stft"]["hop"]
    man = REPO / eq["target_manifest"]
    with open(man, newline="") as fh:
        rows = [r for r in csv.DictReader(fh)
                if r["included"] == "True" and r["split"] == eq["target_split"]]  # fmt: skip
    acc = np.zeros(n_fft // 2 + 1)
    for r in tqdm(rows, desc="ltas"):
        x, file_sr = sf.read(man.parent / r["path"], dtype="float32")
        if file_sr != sr:
            raise ValueError(f"{r['path']}: {file_sr} Hz, expected {sr}")
        x = B.to_lufs(x.mean(axis=1) if x.ndim == 2 else x, sr, dsp_cfg["target_lufs"], 1e9)
        acc += 10 ** (B.ltas_db(x, sr, n_fft, hop) / 10)
    out = REPO / eq["target_ltas"]
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, 10 * np.log10(acc / len(rows) + 1e-12))
    print(f"wrote {out.relative_to(REPO)} from {len(rows)} songs")


def items(ts: dict) -> list[dict]:
    d = REPO / ts["dir"]
    if ts["kind"] == "pairs":
        return [{"file": r["file"], "row": r} for r in read_index(d, ts["split"])]
    with open(d / "index.csv", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == ts["split"]]
    return [{"file": r["file"], "row": r} for r in rows]


def dsp_at(y: np.ndarray, sr: int, dsp_cfg: dict, ltas: np.ndarray) -> np.ndarray:
    """DSP chain at its own rate (dsp_v1: 44.1 kHz); other rates go sr -> dsp sr -> sr."""
    import torch

    d_sr = dsp_cfg["sr"]
    if sr == d_sr:
        return B.dsp_chain(y, sr, dsp_cfg, ltas)
    x = resample(torch.from_numpy(np.ascontiguousarray(y))[None], sr, d_sr)[0].numpy()
    out = B.dsp_chain(x, d_sr, dsp_cfg, ltas)
    out = np.ascontiguousarray(out, dtype=np.float32)
    out = resample(torch.from_numpy(out)[None], d_sr, sr)[0].numpy()
    return out[: len(y)] if len(out) >= len(y) else np.pad(out, (0, len(y) - len(out)))


def run_one(item: dict, ts: dict, system: str, sr: int, out_dir: str, dsp_cfg: dict | None,
            ltas: np.ndarray | None) -> dict:  # fmt: skip
    import os

    os.chdir(REPO)  # pair rows hold repo-relative clean paths
    d = REPO / ts["dir"]
    if ts["kind"] == "pairs":
        y, clean = load_pair(item["row"], d, sr)
    else:
        y, file_sr = sf.read(d / item["file"], dtype="float32")
        if file_sr != sr:
            raise ValueError(f"{item['file']}: {file_sr} Hz, expected {sr}")
        clean = None
    if system == "identity":
        out = B.identity(y, sr)
    elif system == "clean":
        out = clean
    elif system == "dsp":
        out = dsp_at(y, sr, dsp_cfg, ltas)
    else:
        raise ValueError(system)
    path = Path(out_dir) / item["file"]
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, out, sr, format="FLAC", subtype="PCM_24")
    return {"file": item["file"], "out": str(path.relative_to(REPO))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/testsets.yaml")
    ap.add_argument("--dsp-config", default="configs/dsp_v1.yaml")
    ap.add_argument("--system", choices=["identity", "clean", "dsp"])
    ap.add_argument("--testsets", nargs="*", default=None)
    ap.add_argument("--build-ltas", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    cfg = yaml.safe_load((REPO / args.config).read_text())
    dsp_cfg = yaml.safe_load((REPO / args.dsp_config).read_text())
    if args.build_ltas:
        build_ltas(dsp_cfg)
        return
    ltas = np.load(REPO / dsp_cfg["eq"]["target_ltas"]) if args.system == "dsp" else None

    for name in args.testsets or list(cfg["testsets"]):
        ts = cfg["testsets"][name]
        sr = ts.get("sr", cfg["sr"])
        if args.system == "clean" and ts["kind"] != "pairs":
            print(f"skip {name}: no clean reference for real clips")
            continue
        out_dir = REPO / cfg["out_root"] / args.system / name
        todo = items(ts)
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_one, it, ts, args.system, sr, str(out_dir), dsp_cfg, ltas)
                    for it in todo]  # fmt: skip
            recs = [f.result() for f in tqdm(futs, desc=f"{args.system}/{name}")]
        with open(out_dir / "index.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["file", "out"])
            w.writeheader()
            w.writerows(recs)
        info = {"system": args.system, "testset": name, "items": len(recs), "sr": sr,
                "built": datetime.datetime.now().isoformat(timespec="seconds"),
                "dsp_config": dsp_cfg if args.system == "dsp" else None}  # fmt: skip
        (out_dir / "run.json").write_text(json.dumps(info, indent=1))
        print(f"{args.system}/{name}: {len(recs)} files")


if __name__ == "__main__":
    main()
