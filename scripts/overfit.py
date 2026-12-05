"""Overfit the first generator on one pair or a small set (sanity check, not a real run).

    uv run python scripts/overfit.py --config configs/overfit_v1.yaml            # one clip
    uv run python scripts/overfit.py --config configs/overfit_v1.yaml --n-pairs 16

Writes runs/overfit/<run_name>/: config.yaml, pairs.csv, loss.csv, metrics.csv,
audio/<step>/<i>_{degraded,output,clean}.wav, spec/<step>.png. Same fixed crop every step.
"""

from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from ume.data.train_pairs import load_crop, pick_rows
from ume.eval.snapshots import lsd_at, spec_png
from ume.losses.mert import MERTFeatureLoss
from ume.losses.stft import MultiResSTFTL1
from ume.models.hifipp import HiFiPlusPlus, count_params
from ume.utils.audio import save

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/overfit_v1.yaml")
    ap.add_argument("--n-pairs", type=int, help="override data.n_pairs")
    ap.add_argument("--steps", type=int, help="override train.steps")
    ap.add_argument("--device", help="override train.device")
    ap.add_argument("--name", help="run name (default: overfit_n<N>_<timestamp>)")
    args = ap.parse_args()

    cfg = yaml.safe_load((REPO / args.config).read_text())
    d, tr, ev = cfg["data"], cfg["train"], cfg["eval"]
    if args.n_pairs:
        d["n_pairs"] = args.n_pairs
    if args.steps:
        tr["steps"] = args.steps
    if args.device:
        tr["device"] = args.device
    sr = d["model_sr"]
    name = args.name or f"overfit_n{d['n_pairs']}_{datetime.now():%Y%m%d_%H%M%S}"
    out = REPO / cfg["run_root"] / name
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    torch.manual_seed(tr["seed"])
    device = torch.device(tr["device"])
    pairs_dir = REPO / d["pairs_dir"]
    rows = pick_rows(pairs_dir, d["split"], d["n_pairs"], d["seed"], d["variant"])
    ys, xs = zip(
        *[load_crop(r, pairs_dir, d["pairs_sr"], sr, d["offset_s"], d["crop"]) for r in rows],
        strict=True,
    )
    degraded = torch.stack(ys).to(device)  # [N, 1, crop]
    clean = torch.stack(xs).to(device)
    with open(out / "pairs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    model = HiFiPlusPlus(sr=sr, **cfg["model"]).to(device)
    loss_fn = MultiResSTFTL1(cfg["loss"]["n_ffts"], cfg["loss"]["hop_divisor"]).to(device)
    mc = cfg["loss"].get("mert")  # optional MERT feature term, as in scripts/train.py (run B)
    mert_fn = MERTFeatureLoss(REPO / mc["dir"], in_sr=sr).to(device) if mc else None
    o = cfg["optim"]
    opt = torch.optim.AdamW(
        model.parameters(), lr=o["lr"], betas=tuple(o["betas"]), weight_decay=o["weight_decay"]
    )
    bs = min(o["batch_size"], d["n_pairs"])
    print(
        f"{name}: {d['n_pairs']} pair(s) at {sr} Hz, crop {d['crop']} ({d['crop'] / sr:.2f} s), "
        f"batch {bs}, {tr['steps']} steps on {device}; params {count_params(model)['total']:,}"
    )

    # Input-vs-clean LSD, the level the model has to beat
    deg_np, clean_np = degraded[:, 0].cpu().numpy(), clean[:, 0].cpu().numpy()
    lsd_in = [lsd_at(deg_np[i], clean_np[i], sr, ev) for i in range(len(rows))]
    lossf = open(out / "loss.csv", "w", newline="")
    lw = csv.writer(lossf)
    extra = ["loss_stft", "loss_mert"] if mc else []
    lw.writerow(["step", "loss", "grad_norm", "sec_per_step", *extra])
    metf = open(out / "metrics.csv", "w", newline="")
    mw = csv.writer(metf)
    mw.writerow(["step", "pair", "lsd_output", "lsd_input", "loss_full"])

    def evaluate(step: int) -> None:
        model.eval()
        with torch.no_grad():
            outs = torch.cat([model(degraded[i : i + bs]) for i in range(0, len(rows), bs)])
            full = [loss_fn(outs[i : i + 1], clean[i : i + 1]).item() for i in range(len(rows))]
        model.train()
        out_np = outs[:, 0].cpu().numpy()
        lsd_out = []
        for i in range(len(rows)):
            lsd_out.append(lsd_at(out_np[i], clean_np[i], sr, ev))
            mw.writerow([step, i, f"{lsd_out[-1]:.4f}", f"{lsd_in[i]:.4f}", f"{full[i]:.6f}"])
        metf.flush()
        for i in range(min(len(rows), tr["snapshot_pairs"])):  # audio + spectrograms, first pairs
            a = out / "audio" / f"{step:06d}"
            save(a / f"{i}_degraded.wav", degraded[i].cpu(), sr)
            save(a / f"{i}_output.wav", outs[i].cpu(), sr)
            save(a / f"{i}_clean.wav", clean[i].cpu(), sr)
            spec_png(
                out / "spec" / f"{step:06d}_p{i}.png",
                [("degraded", deg_np[i]), ("output", out_np[i]), ("clean", clean_np[i])],
                sr,
                f"step {step}, pair {i}: LSD out {lsd_out[i]:.3f} vs in {lsd_in[i]:.3f}",
            )
        print(
            f"  eval step {step}: LSD output {np.mean(lsd_out):.3f} vs input {np.mean(lsd_in):.3f}"
        )

    evaluate(0)
    g = torch.Generator().manual_seed(tr["seed"])
    t0 = time.time()
    for step in range(1, tr["steps"] + 1):
        idx = torch.randperm(len(rows), generator=g)[:bs].to(device)
        y_hat = model(degraded[idx])
        loss = loss_stft = loss_fn(y_hat, clean[idx])
        if mert_fn is not None:
            loss_mert = mert_fn(y_hat, clean[idx])
            loss = loss_stft + float(mc["weight"]) * loss_mert
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(
            model.parameters(), float("inf")
        )  # norm only, no clipping
        opt.step()
        if step % tr["log_every"] == 0:
            dt = (time.time() - t0) / tr["log_every"]
            t0 = time.time()
            terms = [f"{loss_stft.item():.6f}", f"{loss_mert.item():.6f}"] if mc else []
            lw.writerow([step, f"{loss.item():.6f}", f"{gn.item():.4f}", f"{dt:.3f}"] + terms)
            lossf.flush()
            if step % (tr["log_every"] * 10) == 0:
                print(f"step {step}: loss {loss.item():.5f}, grad {gn.item():.3f}, {dt:.2f} s/step")
        if step % tr["eval_every"] == 0 or step == tr["steps"]:
            evaluate(step)
    torch.save(model.state_dict(), out / "model.pt")
    lossf.close()
    metf.close()
    print(f"done: {out}")


if __name__ == "__main__":
    main()
