"""Train the first generator (stage 1): HiFi++ without WavLM, 16 kHz, MR-STFT L1.

    uv run python scripts/train.py --config configs/train_v1.yaml --max-hours 5.5
    uv run python scripts/train.py --resume <run_name> [--max-hours H]   # from ckpt/last.pt
    uv run python scripts/serve_runs.py --config configs/train_v1.yaml     # live monitor

Data: random `crop`-sample windows of every chunk and variant of the train songs (a song_fraction
subset for the learning curve), resampled pairs_sr → model_sr in DataLoader workers.
Eval every `eval_every` steps on train-dev (full 10 s clips: loss, LSD vs the degraded input's LSD)
plus output audio for a few real dev clips.

Writes runs/train/<run_name>/: config.yaml, loss.csv, metrics.csv (per clip), eval.csv (means),
pairs.csv (eval clips), audio/<step>/, spec/<step>_p<i>.png, ckpt/{last,step_<step>}.pt, and
model.pt when it reaches `steps` (the run monitor reads that as "done"). A --max-hours stop or
Ctrl-C saves ckpt/last.pt and exits without model.pt. The budget counts this process only.
SIGTERM (spot interruption, sent by scripts/aws/train_spot.sh) saves ckpt/last.pt right away and
exits without the stop-time eval, to fit the 2-minute spot notice.
`train.amp: bf16` runs the generator forward under autocast (loss in fp32, no GradScaler).
Optional `loss.mert` {dir, weight, grad_checkpoint} adds weight·MSE of frozen MERT-v1-95M conv
features (ume.losses.mert) to the training loss and writes loss_terms.csv
(stft, mert per logged step) and eval_mert.csv; eval loss_full stays MR-STFT L1 only, so it
is comparable across runs with and without the MERT term.

Optional features for the v2 ablations (all OFF when the key is absent or null, so older configs
reproduce the old behaviour):
- `loss.{w_lin, w_log, w_sc, w_mel}` (1, 0, 0, 0) and `loss.mel` {n_fft, hop, n_mels, f_min,
  f_max}: extra spectral terms (ume.losses.stft). With any extra term (or MERT) on, loss_terms.csv
  gets one row per logged step: loss_stft (= linear MR-STFT L1, unweighted, the eval loss),
  loss_log / loss_sc / loss_mel (unweighted), loss_mert, weight (MERT λ), loss_total.
  eval loss_full stays the linear MR-STFT L1.
- `optim.ema_decay` (null): weight EMA after each optimizer step (ume.opt.ema). Each eval also
  scores the EMA weights: eval_ema.csv / metrics_ema.csv (same columns), audio *_output_ema.wav;
  ckpt/step_N_ema.pt next to step_N.pt, model_ema.pt next to model.pt, "ema" in last.pt.
- `optim.grad_clip` (null): clip_grad_norm_ max norm (loss.csv grad_norm stays the pre-clip norm).
- `optim.schedule` ("step"): "step" = StepLR(lr_decay_every, lr_decay) as before; "cosine" =
  linear warmup over `optim.warmup_steps` (0) then cosine to `optim.min_lr_ratio` (0.05) × lr at
  train.steps (ume.opt.schedule.warmup_cosine). With "step", warmup_steps > 0 (round 4) = linear
  warmup times the same step decay (LambdaLR); 0 keeps the plain StepLR. "range" = lr range
  test: lr ramps exponentially from optim.range_min to optim.range_max over train.steps
  (Smith 1506.01186).
- `data.variants_max` (null): keep only degraded renderings k < N of each chunk (variant arm).
- `train.init_from` {model, ema?, strict? (true)}: start from another run's weights (fresh
  optimizer, step 0). strict false: the round-4 modules (model.sm_temporal, model.mert_cond;
  zero-initialised) may be missing from the checkpoint; any other missing/unexpected key fails.
- `model.sm_temporal` (null) / `model.mert_cond` (null): round-4 generator options
  (ume.models.hifipp). With mert_cond, each eval appends the softmax MERT layer weights (raw and
  EMA) to mert_cond_layers.json and prints them.
- `data.aug` (null): {gain_db: [lo, hi], flip_p} paired gain / polarity per training example.
- `eval.train_n_clips` (null): also score N evenly spaced full train clips (variant k=0) with the
  same protocol each eval → eval_train.csv (+ eval_train_ema.csv), for the train/train-dev gap.
- Always: ckpt/best.pt (state dict) = lowest train-dev mean lsd_output so far (EMA weights when
  EMA is on), with best.json {step, lsd_output, weights}.
- `gan` (absent = stage 1): stage 2 (FINALLY Sec. 4.2 / App. D.3; docs/finally_reference.md).
  {disc: msstft, n_ffts, hops? (n_fft/4), filters (32), lambda_adv, lambda_fm, lambda_reg,
  reduce ("mean" over discriminators | "sum"), fm_relative (false), d_lr, d_betas,
  d_weight_decay (optim.weight_decay), d_lr_decay, d_lr_decay_every (optim.lr_decay_every),
  d_steps_per_g (1), d_only_steps (0), seed (train.seed + 1)}. MS-STFT discriminators
  (ume.models.msstftd, EnCodec port) + LS-GAN + feature matching (ume.losses.gan). Per step:
  generator update with L_G = lambda_reg·L_reg + lambda_adv·adv + lambda_fm·FM (L_reg = the stage-1
  loss above, MERT term included), then d_steps_per_g discriminator updates on the same batch
  (real = clean crop, fake = this step's generator output, detached; same micro_batches split).
  The first d_only_steps steps update only D (generator, its schedule and EMA untouched).
  loss.csv `loss` stays L_reg (comparable with stage-1 runs); gan_terms.csv per logged step:
  reg, adv_g, fm, loss_g, d_real, d_fake, d_grad_norm, d_lr, g_update. D, its optimizer and
  schedule are in ckpt/last.pt (restored on --resume); step_N.pt / model.pt / best.pt stay
  generator-only, so evaluate / enhance tools are unchanged. Eval is generator-only as before.
Width: the HiFi++ widths are already config lists (model.su_widths, wu_widths, sm_widths,
up_init_ch); a wider model = editing those lists (up_init_ch must stay divisible by
2**len(up_rates)).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from ume.data.pairs import load_pair, read_index
from ume.data.train_pairs import RandomCrops, song_subset
from ume.eval.snapshots import lsd_at, spec_png
from ume.losses.gan import feature_matching, lsgan_d, lsgan_g
from ume.losses.mert import MERTFeatureLoss
from ume.losses.stft import MultiResSTFTL1
from ume.models.hifipp import HiFiPlusPlus, count_params
from ume.models.msstftd import MultiScaleSTFTDiscriminator
from ume.opt.ema import EMA
from ume.opt.schedule import warmup_cosine
from ume.utils.audio import load, resample, save

REPO = Path(__file__).resolve().parents[1]


def evenly(items: list, n: int | None) -> list:
    """n evenly spaced items (all if n is None or >= len)."""
    if n is None or n >= len(items):
        return list(items)
    return [items[i] for i in np.linspace(0, len(items) - 1, n).round().astype(int)]


def worker_init(_: int) -> None:
    torch.set_num_threads(1)  # resampling in N workers; avoid N × all-cores oversubscription


def pad_tail(w: torch.Tensor, n: int, mode: str = "reflect") -> torch.Tensor:
    """[1, T] → [1, n] for eval. "reflect" (default since 2026-11-21): zero-padding 10 s clips to
    the model's length multiple (768 samples of digital silence, never seen in training) distorted
    the last ~2-3 s of every eval output, more so later in training (runs/diag/diagnose_v1 task 6;
    A@30k last-second loss 0.435 zero-pad vs 0.206 reflect vs 0.198 unpadded). "zero" = old eval."""
    k = n - w.shape[-1]
    if k <= 0 or mode == "zero":
        return F.pad(w, (0, max(k, 0)))
    while k > 0:  # reflect needs pad < length; repeat for very short clips
        step = min(k, w.shape[-1] - 1)
        w = F.pad(w[None], (0, step), mode="reflect")[0]
        k -= step
    return w


def save_ckpt(path: Path, **state) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)  # atomic: a crash mid-write never leaves a broken last.pt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_v1.yaml")
    ap.add_argument("--resume", help="run name under run_root; continues from its ckpt/last.pt")
    ap.add_argument("--name", help="run name (default: train_<timestamp>)")
    ap.add_argument("--max-hours", type=float, help="override train.max_hours")
    ap.add_argument("--steps", type=int, help="override train.steps")
    ap.add_argument("--song-fraction", type=float, help="override data.song_fraction")
    ap.add_argument("--eval-every", type=int, help="override train.eval_every")
    ap.add_argument("--n-eval", type=int, help="override eval.n_clips")
    ap.add_argument("--device", help="override train.device")
    args = ap.parse_args()

    if args.resume:
        cfg = yaml.safe_load((REPO / args.config).read_text())
        out = REPO / cfg["run_root"] / args.resume
        cfg = yaml.safe_load((out / "config.yaml").read_text())  # the run's own config wins
    else:
        cfg = yaml.safe_load((REPO / args.config).read_text())
    d, o, tr, ev = cfg["data"], cfg["optim"], cfg["train"], cfg["eval"]
    for val, sect, key in [
        (args.max_hours, tr, "max_hours"), (args.steps, tr, "steps"),
        (args.song_fraction, d, "song_fraction"), (args.eval_every, tr, "eval_every"),
        (args.n_eval, ev, "n_clips"), (args.device, tr, "device"),
    ]:  # fmt: skip
        if val is not None:
            sect[key] = val
    if not args.resume:
        out = REPO / cfg["run_root"] / (args.name or f"train_{datetime.now():%Y%m%d_%H%M%S}")
        out.mkdir(parents=True, exist_ok=False)
    (out / "ckpt").mkdir(exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    if cfg.get("stage3"):  # stage 3 (48 kHz head): separate trainer, same CLI / outputs
        import train_s3

        return train_s3.run(cfg, args, out)

    sr, device = d["model_sr"], torch.device(tr["device"])
    torch.manual_seed(tr["seed"])
    amp = {None: None, "bf16": torch.bfloat16}[tr.get("amp")]
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True  # fixed crop shape; as in bench_step.py
    pairs_dir = REPO / d["pairs_dir"]

    model = HiFiPlusPlus(sr=sr, **cfg["model"]).to(device)
    mult = model.crop_multiple
    if d["crop"] % mult:
        raise ValueError(f"crop {d['crop']} is not a multiple of {mult}")
    lc = cfg["loss"]
    # eval_loss_fn: the plain linear MR-STFT L1, so loss_full is comparable across runs
    eval_loss_fn = MultiResSTFTL1(lc["n_ffts"], lc["hop_divisor"]).to(device)
    weights = {k: float(lc.get(f"w_{k}", 1.0 if k == "lin" else 0.0))
               for k in ("lin", "log", "sc", "mel")}  # fmt: skip
    extra_terms = any(weights[k] for k in ("log", "sc", "mel")) or weights["lin"] != 1.0
    loss_fn = eval_loss_fn
    if extra_terms:
        w_kw = {f"w_{k}": v for k, v in weights.items()}
        loss_fn = MultiResSTFTL1(lc["n_ffts"], lc["hop_divisor"], **w_kw, sr=sr,
                                 mel=lc.get("mel")).to(device)  # fmt: skip
    mc = lc.get("mert")
    mert_fn = None
    if mc:
        mert_fn = MERTFeatureLoss(
            REPO / mc["dir"], in_sr=sr, grad_checkpoint=bool(mc.get("grad_checkpoint", False))
        ).to(device)
        mert_w = float(mc["weight"])
    opt = torch.optim.AdamW(
        model.parameters(), lr=o["lr"], betas=tuple(o["betas"]), weight_decay=o["weight_decay"]
    )
    schedule = o.get("schedule") or "step"
    warmup = int(o.get("warmup_steps") or 0)
    if schedule == "step" and warmup > 0:  # round 4 (warm starts with a fresh optimizer):
        # linear warmup over `warmup` steps times the same StepLR decay (lr0 · γ^(s // every))
        g, every = float(o["lr_decay"]), int(o["lr_decay_every"])
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warmup) * g ** (s // every)
        )
    elif schedule == "step":
        # FINALLY stage 1 (App. D.3): lr × 0.996 every 200 iterations; stepped once per iteration
        sched = torch.optim.lr_scheduler.StepLR(
            opt, step_size=o["lr_decay_every"], gamma=o["lr_decay"]
        )
    elif schedule == "range":  # lr range test (Smith 1506.01186 §3.3): exp ramp over train.steps
        lo, hi, n = float(o["range_min"]), float(o["range_max"]), int(tr["steps"])
        for pg in opt.param_groups:
            pg["lr"] = lo
            pg["initial_lr"] = lo
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (hi / lo) ** (min(s, n) / n))
    elif schedule == "cosine":  # not FINALLY; total = train.steps (changing --steps moves it)
        sched = warmup_cosine(opt, warmup, tr["steps"],
                              floor=float(o.get("min_lr_ratio", 0.05)))  # fmt: skip
    else:
        raise ValueError(f"optim.schedule {schedule!r}: expected 'step', 'range' or 'cosine'")
    grad_clip = o.get("grad_clip")
    grad_clip = float("inf") if grad_clip is None else float(grad_clip)
    ema = None if o.get("ema_decay") is None else EMA(model, float(o["ema_decay"]))
    gc = cfg.get("gan")  # stage 2; absent / null = stage 1 (nothing below runs)
    disc = None
    if gc:
        if gc.get("disc", "msstft") != "msstft":
            raise ValueError(f"gan.disc {gc['disc']!r}: only 'msstft' is implemented")
        with torch.random.fork_rng(devices=[]):  # D init leaves the generator/data RNG untouched
            torch.manual_seed(int(gc.get("seed", tr["seed"] + 1)))
            disc = MultiScaleSTFTDiscriminator(int(gc.get("filters", 32)), list(gc["n_ffts"]),
                                               gc.get("hops")).to(device)  # fmt: skip
        d_opt = torch.optim.AdamW(disc.parameters(), lr=float(gc["d_lr"]),
                                  betas=tuple(gc["d_betas"]),
                                  weight_decay=float(gc.get("d_weight_decay",
                                                            o["weight_decay"])))  # fmt: skip
        d_sched = torch.optim.lr_scheduler.StepLR(
            d_opt, step_size=int(gc.get("d_lr_decay_every", o["lr_decay_every"])),
            gamma=float(gc["d_lr_decay"]))  # fmt: skip
        lam_adv, lam_fm = float(gc["lambda_adv"]), float(gc["lambda_fm"])
        lam_reg = float(gc["lambda_reg"])
        d_steps, d_only = int(gc.get("d_steps_per_g", 1)), int(gc.get("d_only_steps", 0))
        g_reduce, fm_rel = gc.get("reduce", "mean"), bool(gc.get("fm_relative", False))
    step = 0
    best = {"step": None, "lsd_output": float("inf"), "weights": None}
    init = tr.get("init_from")  # {model, ema?, strict?}: local path / s3:// URI of step_N[_ema].pt
    if init and not args.resume:  # fine-tune / anneal from another run: weights only, fresh optim
        strict = bool(init.get("strict", True))

        def load_init(net: torch.nn.Module, sd: dict, what: str) -> None:
            """strict: exact keys. strict false (round 4): only the optional new modules'
            (zero-initialised) keys may be missing; nothing may be unexpected."""
            if strict:
                net.load_state_dict(sd)
                return
            r = net.load_state_dict(sd, strict=False)
            allowed = net.optional_state_keys()
            bad = [k for k in r.missing_keys if k not in allowed] + list(r.unexpected_keys)
            print(f"init_from ({what}, strict false): {len(r.missing_keys)} missing (new "
                  f"modules, kept at init): {r.missing_keys}; unexpected: {r.unexpected_keys}",
                  flush=True)  # fmt: skip
            if bad:
                raise RuntimeError(f"init_from {what}: keys outside the new modules missing or "
                                   f"unexpected: {bad}")  # fmt: skip

        def fetch(uri: str) -> Path:
            if not uri.startswith("s3://"):
                return REPO / uri
            local = out / "init" / Path(uri).name
            local.parent.mkdir(exist_ok=True)
            subprocess.run(["aws", "s3", "cp", uri, str(local), "--only-show-errors"], check=True)
            return local
        load_init(model, torch.load(fetch(init["model"]), map_location=device), "model")
        if ema is not None:
            src = init.get("ema") or init["model"]
            load_init(ema.model, torch.load(fetch(src), map_location=device), "ema")
        print(f"init_from: {init}", flush=True)
    if args.resume:
        ck = torch.load(out / "ckpt" / "last.pt", map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step = ck["step"]
        if disc is not None:
            if "disc" not in ck:
                raise RuntimeError("gan is on but last.pt has no discriminator state")
            disc.load_state_dict(ck["disc"])
            d_opt.load_state_dict(ck["d_opt"])
            d_sched.load_state_dict(ck["d_sched"])
        if ema is not None:
            if "ema" in ck:
                ema.model.load_state_dict(ck["ema"])
            else:
                print("WARN: last.pt has no EMA state; EMA restarts from the current weights")
                ema.model.load_state_dict(model.state_dict())
        if (out / "best.json").exists():
            best = json.loads((out / "best.json").read_text())
        if step < tr["steps"] and (out / "model.pt").exists():  # extending a finished run
            os.replace(out / "model.pt", out / "ckpt" / f"final_{step:06d}.pt")
            if (out / "model_ema.pt").exists():
                os.replace(out / "model_ema.pt", out / "ckpt" / f"final_{step:06d}_ema.pt")

    # ---- data
    train_rows = song_subset(read_index(pairs_dir, d["split"]), d["song_fraction"], d["song_seed"])
    if d.get("variants_max") is not None:  # keep degraded renderings k < variants_max
        train_rows = [r for r in train_rows if int(r["k"]) < int(d["variants_max"])]
    n_songs = len({r["song_id"] for r in train_rows})
    ds = RandomCrops(train_rows, pairs_dir, d["pairs_sr"], sr, d["crop"], aug=d.get("aug"),
                     match_rms=bool(d.get("match_target_rms", False)))  # fmt: skip
    remaining = tr["steps"] - step
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=o["batch_size"],
        sampler=torch.utils.data.RandomSampler(
            ds, replacement=True, num_samples=max(1, remaining) * o["batch_size"],
            generator=torch.Generator().manual_seed(tr["seed"] + step),
        ),
        num_workers=d["num_workers"],
        worker_init_fn=worker_init,
        persistent_workers=d["num_workers"] > 0,
        drop_last=True,
    )  # fmt: skip

    # ---- eval sets (held in memory, padded to the model's length multiple, trimmed after)
    def load_set(rows: list[dict]) -> dict:
        """Full clips of `rows` at sr: degraded y, clean x ([1, T]), numpy copies, LSD in."""
        ys, xs = [], []
        for r in rows:
            y, x = load_pair(r, pairs_dir, d["pairs_sr"])
            ys.append(resample(torch.from_numpy(y)[None], d["pairs_sr"], sr))
            xs.append(resample(torch.from_numpy(x)[None], d["pairs_sr"], sr))
        clean, deg = [x[0].numpy() for x in xs], [y[0].numpy() for y in ys]
        lsd = [lsd_at(deg[i], clean[i], sr, ev) for i in range(len(rows))]
        return {"y": ys, "x": xs, "clean": clean, "deg": deg, "lsd_in": lsd}

    def write_rows(name: str, rows: list[dict]) -> None:
        if not (out / name).exists():
            with open(out / name, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)

    ev_rows = evenly(read_index(pairs_dir, ev["split"]), ev["n_clips"])
    dev = load_set(ev_rows)
    ev_y, ev_x, clean_np, deg_np = dev["y"], dev["x"], dev["clean"], dev["deg"]
    real_root = REPO / ev["real_dir"]
    real_rows = evenly(read_index(real_root, ev["real_split"]), ev["real_snapshots"])
    real_y = [load(real_root / r["file"], sr=sr)[0][:1] for r in real_rows]  # [1, T] at sr
    write_rows("pairs.csv", ev_rows)
    write_rows("real_clips.csv", real_rows)
    trs = None
    if ev.get("train_n_clips"):  # fixed train clips (variant k=0, spread over the index/songs)
        tr_rows = evenly([r for r in train_rows if int(r["k"]) == 0], int(ev["train_n_clips"]))
        trs = load_set(tr_rows)
        write_rows("train_clips.csv", tr_rows)

    def run_model(wavs: list[torch.Tensor], net: torch.nn.Module = model) -> list[torch.Tensor]:
        """`net` output per [1, T] clip (CPU), in batches; pads T up to `mult` and trims back."""
        outs = []
        net.eval()
        with torch.no_grad():
            for i in range(0, len(wavs), ev["batch_size"]):
                chunk = wavs[i : i + ev["batch_size"]]
                n = max(w.shape[-1] for w in chunk)
                n_pad = n + (-n) % mult
                b = torch.stack([pad_tail(w, n_pad, ev.get("pad_mode", "reflect"))
                                 for w in chunk]).to(device)  # fmt: skip
                yb = net(b).cpu()
                outs += [yb[j, :, : w.shape[-1]] for j, w in enumerate(chunk)]
        if net is model:
            model.train()
        return outs

    def csv_writer(name: str, header: list[str]):
        new = not (out / name).exists()
        fh = open(out / name, "a", newline="")
        w = csv.writer(fh)
        if new:
            w.writerow(header)
        return fh, w

    files = []

    def writer(name: str, header: list[str]):
        fh, w = csv_writer(name, header)
        files.append(fh)
        return fh, w

    eval_cols = ["step", "loss_full", "lsd_output", "lsd_input", "win_rate", "n_clips"]
    met_cols = ["step", "pair", "lsd_output", "lsd_input", "loss_full"]
    lossf, lw = writer("loss.csv", ["step", "loss", "grad_norm", "sec_per_step", "lr"])
    metf, mw = writer("metrics.csv", met_cols)
    evf, ew = writer("eval.csv", eval_cols)
    if ema is not None:
        metef, mew = writer("metrics_ema.csv", met_cols)
        evef, eew = writer("eval_ema.csv", eval_cols)
    if trs is not None:
        evtf, etw = writer("eval_train.csv", eval_cols)
        if ema is not None:
            evtef, etew = writer("eval_train_ema.csv", eval_cols)
    if extra_terms:
        term_cols = ["step", "loss_stft", "loss_log", "loss_sc", "loss_mel", "loss_mert",
                     "weight", "loss_total"]  # fmt: skip
        termf, tw = writer("loss_terms.csv", term_cols)
    elif mert_fn is not None:  # the original MERT-run format (resumable runs keep their header)
        termf, tw = writer("loss_terms.csv", ["step", "loss_stft", "loss_mert", "weight"])
    if mert_fn is not None:
        emf, emw = writer("eval_mert.csv", ["step", "mert_mse"])
    if disc is not None:
        gan_cols = ["step", "reg", "adv_g", "fm", "loss_g", "d_real", "d_fake", "d_grad_norm",
                    "d_lr", "g_update"]  # fmt: skip
        ganf, gw = writer("gan_terms.csv", gan_cols)

    def score(net: torch.nn.Module, s: dict) -> dict:
        """Eval protocol on one clip set: outputs, MR-STFT L1 and LSD per clip, win rate."""
        outs = run_model(s["y"], net)
        full = [eval_loss_fn(outs[i][None].to(device), s["x"][i][None].to(device)).item()
                for i in range(len(outs))]  # fmt: skip
        out_np = [y[0].numpy() for y in outs]
        lsd_out = [lsd_at(out_np[i], s["clean"][i], sr, ev) for i in range(len(outs))]
        win = float(np.mean(np.array(lsd_out) < np.array(s["lsd_in"])))
        return {"outs": outs, "out_np": out_np, "full": full, "lsd_out": lsd_out, "win": win}

    def write_eval(fh, w, step: int, r: dict, s: dict, mfh=None, mwr=None) -> None:
        if mwr is not None:
            for i in range(len(r["outs"])):
                mwr.writerow([step, i, f"{r['lsd_out'][i]:.4f}", f"{s['lsd_in'][i]:.4f}",
                              f"{r['full'][i]:.6f}"])  # fmt: skip
            mfh.flush()
        w.writerow([step, f"{np.mean(r['full']):.6f}", f"{np.mean(r['lsd_out']):.4f}",
                    f"{np.mean(s['lsd_in']):.4f}", f"{r['win']:.3f}", len(r["outs"])])  # fmt: skip
        fh.flush()

    def evaluate(step: int) -> None:
        nonlocal best
        t = time.time()
        r = score(model, dev)
        outs, out_np, lsd_out, full = r["outs"], r["out_np"], r["lsd_out"], r["full"]
        if mert_fn is not None:
            with torch.no_grad():
                mm = [mert_fn(outs[i][None].to(device), ev_x[i][None].to(device)).item()
                      for i in range(len(outs))]  # fmt: skip
            emw.writerow([step, f"{np.mean(mm):.6f}"])
            emf.flush()
        write_eval(evf, ew, step, r, dev, metf, mw)
        a = out / "audio" / f"{step:06d}"
        for i in range(min(len(outs), ev["snapshot_pairs"])):
            save(a / f"{i}_degraded.wav", ev_y[i], sr)
            save(a / f"{i}_output.wav", outs[i], sr)
            save(a / f"{i}_clean.wav", ev_x[i], sr)
            spec_png(
                out / "spec" / f"{step:06d}_p{i}.png",
                [("degraded", deg_np[i]), ("output", out_np[i]), ("clean", clean_np[i])],
                sr,
                f"step {step}, train-dev clip {i}: LSD out {lsd_out[i]:.3f} vs in "
                f"{dev['lsd_in'][i]:.3f}",
            )
        for i, y in enumerate(run_model(real_y)):
            save(a / f"real{i}_degraded.wav", real_y[i], sr)
            save(a / f"real{i}_output.wav", y, sr)
        msg = (
            f"  eval step {step} ({len(outs)} train-dev clips, {time.time() - t:.0f} s): "
            f"LSD out {np.mean(lsd_out):.3f} vs in {np.mean(dev['lsd_in']):.3f}, "
            f"win {r['win']:.0%}, loss {np.mean(full):.4f}"
        )
        sel, sel_state, sel_name = float(np.mean(lsd_out)), model.state_dict, "raw"
        if ema is not None:
            re_ = score(ema.model, dev)
            write_eval(evef, eew, step, re_, dev, metef, mew)
            for i in range(min(len(outs), ev["snapshot_pairs"])):
                save(a / f"{i}_output_ema.wav", re_["outs"][i], sr)
            for i, y in enumerate(run_model(real_y, ema.model)):
                save(a / f"real{i}_output_ema.wav", y, sr)
            sel, sel_state, sel_name = float(np.mean(re_["lsd_out"])), ema.state_dict, "ema"
            msg += f"; EMA LSD {sel:.3f}, loss {np.mean(re_['full']):.4f}"
        if trs is not None:
            rt = score(model, trs)
            write_eval(evtf, etw, step, rt, trs)
            msg += f"; train clips LSD {np.mean(rt['lsd_out']):.3f}, loss {np.mean(rt['full']):.4f}"
            if ema is not None:
                rte = score(ema.model, trs)
                write_eval(evtef, etew, step, rte, trs)
                msg += f" (EMA {np.mean(rte['lsd_out']):.3f})"
        if sel < best["lsd_output"]:
            best = {"step": step, "lsd_output": round(sel, 6), "weights": sel_name}
            save_ckpt(out / "ckpt" / "best.pt", **sel_state())
            (out / "best.json").write_text(json.dumps(best) + "\n")
        if ema is not None or trs is not None:
            msg += f" ({time.time() - t:.0f} s total)"
        print(msg, flush=True)
        if model.mert_cond is not None:  # round 4: which MERT layers the conditioning uses
            rec = {"step": step, "layers": model.mert_cond.layers,
                   "raw": [round(v, 5) for v in model.mert_cond.layer_weights()]}  # fmt: skip
            if ema is not None:
                rec["ema"] = [round(v, 5) for v in ema.model.mert_cond.layer_weights()]
            hist = []
            if (out / "mert_cond_layers.json").exists():
                hist = json.loads((out / "mert_cond_layers.json").read_text())
            hist = [h for h in hist if h["step"] != step] + [rec]
            (out / "mert_cond_layers.json").write_text(json.dumps(hist) + "\n")
            print(f"  mert_cond layer weights (softmax, {'EMA' if ema else 'raw'}): "
                  + " ".join(f"{v:.3f}" for v in rec.get("ema", rec["raw"])), flush=True)

    def save_step_weights(step: int) -> None:
        torch.save(model.state_dict(), out / "ckpt" / f"step_{step:06d}.pt")
        if ema is not None:
            torch.save(ema.state_dict(), out / "ckpt" / f"step_{step:06d}_ema.pt")

    def checkpoint(step: int) -> None:
        extra = {} if ema is None else {"ema": ema.state_dict()}
        if disc is not None:
            extra.update(disc=disc.state_dict(), d_opt=d_opt.state_dict(),
                         d_sched=d_sched.state_dict())  # fmt: skip
        save_ckpt(out / "ckpt" / "last.pt", model=model.state_dict(), opt=opt.state_dict(),
                  sched=sched.state_dict(), step=step, **extra)  # fmt: skip

    print(
        f"{out.name}: {len(train_rows)} train pairs from {n_songs} songs at {sr} Hz, "
        f"crop {d['crop']} ({d['crop'] / sr:.2f} s), batch {o['batch_size']}, "
        f"steps {step + 1}..{tr['steps']} on {device}, max {tr['max_hours']} h; "
        f"params {count_params(model)['total']:,}; eval {len(ev_rows)} train-dev clips "
        f"+ {len(real_rows)} real dev",
        flush=True,
    )
    if disc is not None:
        n_d = sum(p.numel() for p in disc.parameters())
        print(f"gan: {n_d:,} discriminator params, n_ffts {gc['n_ffts']}, "
              f"lambda adv/fm/reg {lam_adv:g}/{lam_fm:g}/{lam_reg:g}, {d_steps} D step(s) per G "
              f"step, D-only steps {d_only}", flush=True)  # fmt: skip
    if step == 0:
        evaluate(0)

    fake_oom = [int(os.environ.get("UME_FAKE_OOM_STEP", 0))]  # test hook for the OOM fallback
    fakes: list[torch.Tensor] = []  # gan: this step's detached generator outputs, per micro-batch

    def forward_backward(y: torch.Tensor, x: torch.Tensor, step: int):
        """Generator forward, loss (fp32), backward. Returns (loss, unweighted terms).

        terms: "lin" (linear MR-STFT L1) always; "log" / "sc" / "mel" / "mert" when on.
        """
        nmb = int(o.get("micro_batches", 1))
        fakes.clear()
        if nmb > 1:  # same effective batch, nmb forward/backward passes (memory; HiFi++ has no
            # batch-dependent layers, so this equals one big batch except SC's batch-level norm)
            opt.zero_grad(set_to_none=True)
            tot, acc = 0.0, {}
            for yc, xc in zip(y.chunk(nmb), x.chunk(nmb), strict=True):
                lc, tc = forward_backward_one(yc, xc, step, zero=False, scale=1.0 / nmb)
                tot = tot + lc.detach() / nmb
                for k, v in tc.items():
                    acc[k] = acc.get(k, 0.0) + v.detach() / nmb
            return tot, acc
        return forward_backward_one(y, x, step)

    def reg_loss(y_hat: torch.Tensor, x: torch.Tensor, step: int):
        """Stage-1 regression loss (MR-STFT terms + optional MERT) → (loss, unweighted terms)."""
        if extra_terms:
            terms = loss_fn.terms(y_hat.float(), x)
            loss = loss_fn.combine(terms)
        else:
            loss = loss_fn(y_hat.float(), x)
            terms = {"lin": loss}
        if mert_fn is not None:
            if step == fake_oom[0]:
                fake_oom[0] = 0
                raise torch.OutOfMemoryError("fake OOM (UME_FAKE_OOM_STEP)")
            terms["mert"] = mert_fn(y_hat.float(), x)
            loss = loss + mert_w * terms["mert"]
        return loss, terms

    def forward_backward_one(y, x, step: int, zero: bool = True, scale: float = 1.0):
        with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
            y_hat = model(y)
        loss, terms = reg_loss(y_hat, x, step)
        total = loss
        if disc is not None:  # stage 2 generator loss (FINALLY Sec. 4.2): + LS-GAN + FM
            disc.requires_grad_(False)  # gradients flow through D to y_hat only
            with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
                logits_f, fmap_f = disc(y_hat)
                with torch.no_grad():
                    _, fmap_r = disc(x)
            disc.requires_grad_(True)
            terms["adv_g"] = lsgan_g(logits_f, g_reduce)
            terms["fm"] = feature_matching(fmap_r, fmap_f, g_reduce, fm_rel)
            total = lam_reg * loss + lam_adv * terms["adv_g"] + lam_fm * terms["fm"]
            terms["loss_g"] = total
            fakes.append(y_hat.detach().float())
        if zero:
            opt.zero_grad(set_to_none=True)
        (total * scale).backward()
        return loss, terms

    def d_update(x: torch.Tensor) -> dict:
        """d_steps_per_g discriminator updates on (clean x, detached `fakes`), split like the
        generator's micro-batches. LS-GAN: reduce_k mean((D_k(y)-1)²) + mean(D_k(ŷ)²)."""
        nmb = len(fakes)
        for _ in range(d_steps):
            d_opt.zero_grad(set_to_none=True)
            r_acc = f_acc = 0.0
            for xc, fc in zip(x.chunk(nmb), fakes, strict=True):
                with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
                    logits_r, _ = disc(xc)
                    logits_f, _ = disc(fc)
                r, f = lsgan_d(logits_r, logits_f, g_reduce)
                ((r + f) / nmb).backward()
                r_acc, f_acc = r_acc + r.detach() / nmb, f_acc + f.detach() / nmb
            dgn = torch.nn.utils.clip_grad_norm_(disc.parameters(), float("inf"))
            d_opt.step()
        d_sched.step()
        return {"d_real": r_acc, "d_fake": f_acc, "d_grad_norm": dgn}

    def d_only_forward(y: torch.Tensor, x: torch.Tensor, step: int):
        """gan.d_only_steps: generator outputs without gradients (no generator update)."""
        fakes.clear()
        nmb = int(o.get("micro_batches", 1))
        tot, acc = 0.0, {}
        with torch.no_grad():
            for yc, xc in zip(y.chunk(nmb), x.chunk(nmb), strict=True):
                with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
                    y_hat = model(yc)
                lc, tc = reg_loss(y_hat, xc, step)
                fakes.append(y_hat.float())
                tot = tot + lc / nmb
                for k, v in tc.items():
                    acc[k] = acc.get(k, 0.0) + v / nmb
        return tot, acc

    stop_signal: list[int] = []
    signal.signal(signal.SIGTERM, lambda signum, _frame: stop_signal.append(signum))

    budget_s = None if tr["max_hours"] is None else tr["max_hours"] * 3600
    t_start = t0 = time.time()
    reason = "steps"
    try:
        for y, x in loader:
            step += 1
            y, x = y.to(device), x.to(device)
            g_update = disc is None or step > d_only
            try:
                if g_update:
                    loss, terms = forward_backward(y, x, step)
                else:
                    loss, terms = d_only_forward(y, x, step)
                oom = False
            except torch.OutOfMemoryError:
                if mert_fn is None or mert_fn.encoder.grad_checkpoint:
                    raise
                oom = True  # handled outside the except block, so the failed graph is freed
            if oom:  # decision 5: never a smaller batch; checkpoint the MERT encoder instead
                opt.zero_grad(set_to_none=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                mert_fn.encoder.grad_checkpoint = True
                cfg["loss"]["mert"]["grad_checkpoint"] = True
                (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
                print(f"step {step}: OOM → MERT encoder gradient checkpointing on, retrying",
                      flush=True)  # fmt: skip
                fb = forward_backward if g_update else d_only_forward
                loss, terms = fb(y, x, step)
            if g_update:
                # returns the pre-clip total norm; max_norm inf (grad_clip null) = norm only
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()
                sched.step()
                if ema is not None:
                    ema.update(model)
            else:
                gn = torch.zeros(())
            if disc is not None:
                dterms = d_update(x)
            if step % tr["log_every"] == 0:
                dt = (time.time() - t0) / tr["log_every"]
                t0 = time.time()
                lw.writerow([step, f"{loss.item():.6f}", f"{gn.item():.4f}", f"{dt:.3f}",
                             f"{sched.get_last_lr()[0]:.3e}"])  # fmt: skip
                lossf.flush()
                if extra_terms:
                    v = {k: f"{t.item():.6f}" for k, t in terms.items()}
                    tw.writerow([step, v["lin"], v.get("log", ""), v.get("sc", ""),
                                 v.get("mel", ""), v.get("mert", ""),
                                 f"{mert_w:g}" if mert_fn is not None else "",
                                 f"{loss.item():.6f}"])  # fmt: skip
                    termf.flush()
                elif mert_fn is not None:
                    tw.writerow([step, f"{terms['lin'].item():.6f}",
                                 f"{terms['mert'].item():.6f}", f"{mert_w:g}"])  # fmt: skip
                    termf.flush()
                if disc is not None:
                    gv = {k: f"{float(terms[k]):.6f}" if k in terms else ""
                          for k in ("adv_g", "fm", "loss_g")}  # fmt: skip
                    gw.writerow([step, f"{loss.item():.6f}", gv["adv_g"], gv["fm"], gv["loss_g"],
                                 *(f"{float(dterms[k]):.6f}" for k in
                                   ("d_real", "d_fake", "d_grad_norm")),
                                 f"{d_sched.get_last_lr()[0]:.3e}", int(g_update)])  # fmt: skip
                    ganf.flush()
                if step % (tr["log_every"] * 10) == 0:
                    print(f"step {step}: loss {loss.item():.5f}, grad {gn.item():.3f}, "
                          f"{dt:.2f} s/step", flush=True)  # fmt: skip
            if step % tr["ckpt_every"] == 0:
                checkpoint(step)
            if step % tr["eval_every"] == 0 or step == tr["steps"]:
                evaluate(step)
                save_step_weights(step)
            if step >= tr["steps"]:
                break
            if budget_s is not None and time.time() - t_start > budget_s:
                reason = "max_hours"
                break
            if stop_signal:
                reason = "sigterm"
                break
    except KeyboardInterrupt:
        reason = "interrupted"
    if reason not in ("steps", "sigterm") and step % tr["eval_every"] != 0:
        evaluate(step)  # so the last state is always scored
        save_step_weights(step)
    checkpoint(step)
    if reason == "steps":
        if ema is not None:
            torch.save(ema.state_dict(), out / "model_ema.pt")  # before model.pt ("done" marker)
        torch.save(model.state_dict(), out / "model.pt")
    for fh in files:
        fh.close()
    hrs = (time.time() - t_start) / 3600
    print(f"stopped ({reason}) at step {step} after {hrs:.2f} h: {out}", flush=True)


if __name__ == "__main__":
    main()
