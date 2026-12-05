"""Training step-time benchmark for the train_v1 generator (to pick an AWS instance type).

    uv run python scripts/bench_step.py --config configs/train_v1.yaml --device cuda \
        --batches 8 16 32 --precisions fp32 fp16 bf16 --out bench.json [--flac-dir DIR]

One case = fresh HiFi++ (model section of the config) + MR-STFT L1 + AdamW, random input of
[batch, 1, crop] at model_sr; times full steps (forward, loss, backward, optimizer) after warmup.
Step time does not depend on the audio content, so random input is enough. fp16 uses autocast +
GradScaler; the loss is always computed in fp32. --flac-dir: also time the data-loader work per
pair (decode two 44.1 kHz FLACs + resample both to model_sr), single-threaded like a worker.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import soundfile as sf
import torch
import yaml

from ume.losses.stft import MultiResSTFTL1
from ume.models.hifipp import HiFiPlusPlus
from ume.utils.audio import resample

REPO = Path(__file__).resolve().parents[1]
DTYPES = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}


def sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def bench_case(cfg: dict, dev: torch.device, batch: int, prec: str, steps: int, warm: int) -> dict:
    sr, crop = cfg["data"]["model_sr"], cfg["data"]["crop"]
    o = cfg["optim"]
    torch.manual_seed(0)
    model = HiFiPlusPlus(sr=sr, **cfg["model"]).to(dev)
    loss_fn = MultiResSTFTL1(cfg["loss"]["n_ffts"], cfg["loss"]["hop_divisor"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=o["lr"], betas=tuple(o["betas"]),
                            weight_decay=o["weight_decay"])  # fmt: skip
    amp = DTYPES[prec]
    scaler = torch.amp.GradScaler(dev.type, enabled=prec == "fp16")
    x = torch.randn(batch, 1, crop, device=dev) * 0.1
    y = torch.randn(batch, 1, crop, device=dev) * 0.1
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(warm + steps):
        sync(dev)
        t0 = time.perf_counter()
        with torch.autocast(dev.type, dtype=amp, enabled=amp is not None):
            out = model(x)
        loss = loss_fn(out.float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sync(dev)
        if i >= warm:
            times.append(time.perf_counter() - t0)
    times.sort()
    med = times[len(times) // 2]
    res = {"batch": batch, "precision": prec, "sec_per_step": round(med, 4),
           "sec_per_sample": round(med / batch, 5), "min": round(times[0], 4),
           "max": round(times[-1], 4), "loss": round(loss.item(), 5)}  # fmt: skip
    if dev.type == "cuda":
        res["peak_mem_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    return res


def bench_loading(flac_dir: Path, model_sr: int) -> dict:
    files = sorted(flac_dir.glob("*.flac"))
    torch.set_num_threads(1)  # as in train.py worker_init
    t = []
    for f in files:
        t0 = time.perf_counter()
        for _ in range(2):  # degraded + clean read per pair
            a, sr = sf.read(f, dtype="float32")
            resample(torch.from_numpy(a)[None], sr, model_sr)
        t.append(time.perf_counter() - t0)
    t.sort()
    return {"files": len(files), "ms_per_pair_one_thread": round(t[len(t) // 2] * 1000, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_v1.yaml")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batches", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--precisions", nargs="+", default=["fp32", "fp16", "bf16"])
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--crop", type=int, help="override data.crop")
    ap.add_argument("--flac-dir", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    cfg = yaml.safe_load((REPO / args.config).read_text())
    if args.crop:
        cfg["data"]["crop"] = args.crop
    dev = torch.device(args.device)
    info = {"torch": torch.__version__, "host": platform.node(), "device": args.device,
            "crop": cfg["data"]["crop"], "model_sr": cfg["data"]["model_sr"]}  # fmt: skip
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True  # fixed shapes
        info["gpu"] = torch.cuda.get_device_name(0)
        info["bf16_supported"] = torch.cuda.is_bf16_supported()
    print(json.dumps(info), flush=True)
    results = []
    for prec in args.precisions:
        if prec == "bf16" and dev.type == "cuda" and not torch.cuda.is_bf16_supported():
            continue
        for b in args.batches:
            try:
                r = bench_case(cfg, dev, b, prec, args.steps, args.warmup)
            except torch.OutOfMemoryError:
                r = {"batch": b, "precision": prec, "error": "OOM"}
            except Exception as e:  # noqa: BLE001 - record and keep going
                r = {"batch": b, "precision": prec, "error": f"{type(e).__name__}: {e}"[:300]}
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            print(json.dumps(r), flush=True)
            results.append(r)
    load = bench_loading(args.flac_dir, cfg["data"]["model_sr"]) if args.flac_dir else None
    if load:
        print(json.dumps(load), flush=True)
    if args.out:
        args.out.write_text(json.dumps({"info": info, "steps": results, "loading": load}, indent=1))


if __name__ == "__main__":
    main()
