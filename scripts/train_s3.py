"""Stage-3 trainer (stage 3, option A): 16 kHz HiFi++ body (S2 weights) + upsampling head
(ume.models.stage3) trained adversarially at 48 kHz. Called by scripts/train.py when the config
has a `stage3:` block (so train_spot.sh / guarded_launch.py / --resume work unchanged):

    uv run python scripts/train.py --config configs/train_v4_s3_jazz.yaml --name s3_jazz_v1

FINALLY stage 3 (App. D.3 / Sec. 4.2, docs/finally_reference.md, VERIFIED): attach the upsampler,
train at 48 kHz on studio data (DAPS there; clean_jazzyt_v1 pairs here), discriminators
re-initialised, MS-STFT n_fft = win [4096, 2048, 1024, 512, 256], hop = n_fft / 4, "same settings"
as stage 2. Loss weights: FINALLY's (λ_GAN 5, λ_FM 15, λ_LMOS 0.5 + HF loss) are NOT used; the
config keeps r8_g3's critic-balanced 4 / 40 / 1 and re-checks the balance at step 0
(balance.json). Which parameters train (body + head, or head only): `stage3.freeze_body`.

Per step: batch of (x16, x48, y48) crops; generator y48_hat = body→sinc_up + head residual;
L_G = λ_reg·MR-STFT(lin+log+SC at 48 kHz) + λ_adv·LS-GAN + λ_fm·FM; then d_steps_per_g D updates.
The first gan.d_only_steps steps train only D. EMA of the whole generator.

Eval every train.eval_every on the full train-dev clips (and train.n_clips train clips) at 48 kHz:
LSD@48k (`lsd_output`, so the run monitor plots it), HF-LSD above eval.hf_min_hz at 48k, LSD@16k of
the 48 kHz output resampled to 16 kHz, LSD@16k of the body's own 16 kHz output; same for the
input. Raw weights on train-dev only; EMA on train-dev + train clips. Real-dev renders at 48 kHz.
"""

from __future__ import annotations

import csv
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from train import evenly, pad_tail, save_ckpt, worker_init

from ume.data.pairs import load_pair, read_index
from ume.eval.metrics import lsd, match_loudness
from ume.eval.snapshots import spec_png
from ume.losses.gan import feature_matching, lsgan_d, lsgan_g
from ume.losses.stft import MultiResSTFTL1
from ume.models.msstftd import MultiScaleSTFTDiscriminator
from ume.models.stage3 import Stage3Generator
from ume.opt.augment import match_target_rms
from ume.opt.ema import EMA
from ume.utils.audio import load, resample, save

REPO = Path(__file__).resolve().parents[1]


class S3Crops(torch.utils.data.Dataset):
    """(x16, x48, y48) random crops: degraded at sr_in and sr_out, clean at sr_out.

    The whole 10 s degraded chunk is resampled sr_out → sr_in, then one crop start s16 is drawn
    and the sr_out crops start at factor·s16, so the three signals stay aligned. match_rms: the
    clean crop is rescaled to the degraded sr_out crop's RMS (at 48 kHz)."""

    def __init__(
        self, rows, pairs_dir, pairs_sr: int, sr_in: int, crop48: int, match_rms: bool = True
    ):
        if pairs_sr % sr_in or crop48 % (pairs_sr // sr_in):
            raise ValueError(f"pairs_sr {pairs_sr}, sr_in {sr_in}, crop {crop48} not aligned")
        self.rows, self.pairs_dir, self.sr, self.sr_in = rows, str(pairs_dir), pairs_sr, sr_in
        self.f = pairs_sr // sr_in
        self.crop48, self.crop16, self.match_rms = crop48, crop48 // self.f, match_rms

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        y, x = load_pair(self.rows[i], self.pairs_dir, self.sr)  # degraded, clean at pairs_sr
        y48, x48 = torch.from_numpy(y)[None], torch.from_numpy(x)[None]
        y16 = resample(y48, self.sr, self.sr_in)
        n16 = min(y16.shape[-1], y48.shape[-1] // self.f)
        s = int(torch.randint(0, n16 - self.crop16 + 1, ()).item())
        d16 = y16[:, s : s + self.crop16]
        d48 = y48[:, self.f * s : self.f * s + self.crop48]
        c48 = x48[:, self.f * s : self.f * s + self.crop48]
        if self.match_rms:
            c48 = match_target_rms(d48, c48)
        return d16, d48, c48


def lsd_m(y: np.ndarray, ref: np.ndarray, sr: int, ev: dict, f_min: float | None = None) -> float:
    """LSD (loudness-matched, eval n_fft/hop/eps) at `sr`; f_min = HF-LSD, fixed cutoff."""
    if ev["match_loudness"]:
        y = match_loudness(y, ref, sr)
    return lsd(y, ref, sr, ev["n_fft"], ev["hop"], ev["eps"], f_min=f_min)


def run(cfg: dict, args, out: Path) -> None:
    d, o, tr, ev, s3 = cfg["data"], cfg["optim"], cfg["train"], cfg["eval"], cfg["stage3"]
    sr_in, sr_out = int(d["sr_in"]), int(d["pairs_sr"])
    device = torch.device(tr["device"])
    torch.manual_seed(tr["seed"])
    amp = {None: None, "bf16": torch.bfloat16}[tr.get("amp")]
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    pairs_dir = REPO / d["pairs_dir"]

    model = Stage3Generator(cfg["model"], cfg.get("head"), sr_in, sr_out).to(device)
    mult = model.crop_multiple
    if (d["crop"] // model.factor) % mult or d["crop"] % model.factor:
        raise ValueError(f"crop {d['crop']}: sr_in length must be a multiple of {mult}")
    lc = cfg["loss"]
    eval_loss_fn = MultiResSTFTL1(lc["n_ffts"], lc["hop_divisor"]).to(device)
    loss_fn = MultiResSTFTL1(
        lc["n_ffts"],
        lc["hop_divisor"],
        w_lin=lc.get("w_lin", 1.0),
        w_log=lc.get("w_log", 0.0),
        w_sc=lc.get("w_sc", 0.0),
    ).to(device)
    freeze_body = bool(s3.get("freeze_body", False))
    if freeze_body:
        model.body.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        params, lr=o["lr"], betas=tuple(o["betas"]), weight_decay=o["weight_decay"]
    )
    warmup, g_, every = (
        int(o.get("warmup_steps") or 0),
        float(o["lr_decay"]),
        int(o["lr_decay_every"]),
    )
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(warmup, 1)) * g_ ** (s // every)
    )
    ema = None if o.get("ema_decay") is None else EMA(model, float(o["ema_decay"]))

    gc = cfg["gan"]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(gc.get("seed", tr["seed"] + 1)))
        disc = MultiScaleSTFTDiscriminator(
            int(gc.get("filters", 32)), list(gc["n_ffts"]), gc.get("hops")
        ).to(device)
    d_opt = torch.optim.AdamW(
        disc.parameters(),
        lr=float(gc["d_lr"]),
        betas=tuple(gc["d_betas"]),
        weight_decay=float(gc.get("d_weight_decay", o["weight_decay"])),
    )
    d_sched = torch.optim.lr_scheduler.StepLR(
        d_opt, step_size=int(gc.get("d_lr_decay_every", every)), gamma=float(gc["d_lr_decay"])
    )
    lam_adv, lam_fm, lam_reg = (float(gc[k]) for k in ("lambda_adv", "lambda_fm", "lambda_reg"))
    d_steps, d_only = int(gc.get("d_steps_per_g", 1)), int(gc.get("d_only_steps", 0))
    g_reduce, fm_rel = gc.get("reduce", "mean"), bool(gc.get("fm_relative", False))

    def fetch(uri: str) -> Path:
        if not uri.startswith("s3://"):
            return REPO / uri
        local = out / "init" / Path(uri).name
        local.parent.mkdir(exist_ok=True)
        if not local.exists():
            subprocess.run(["aws", "s3", "cp", uri, str(local), "--only-show-errors"], check=True)
        return local

    step = 0
    best = {"step": None, "lsd_output": float("inf"), "weights": None}
    init = tr.get("init_from")  # S2 body weights (generator-only step_N[_ema].pt)
    if init and not args.resume:
        model.body.load_state_dict(torch.load(fetch(init["model"]), map_location=device))
        if ema is not None:
            ema.model.body.load_state_dict(
                torch.load(fetch(init.get("ema") or init["model"]), map_location=device)
            )
        print(f"init_from (body): {init}", flush=True)
    if args.resume:
        ck = torch.load(out / "ckpt" / "last.pt", map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        disc.load_state_dict(ck["disc"])
        d_opt.load_state_dict(ck["d_opt"])
        d_sched.load_state_dict(ck["d_sched"])
        if ema is not None:
            ema.model.load_state_dict(ck["ema"])
        step = ck["step"]
        if (out / "best.json").exists():
            best = json.loads((out / "best.json").read_text())
        if step < tr["steps"] and (out / "model.pt").exists():
            os.replace(out / "model.pt", out / "ckpt" / f"final_{step:06d}.pt")
            if (out / "model_ema.pt").exists():
                os.replace(out / "model_ema.pt", out / "ckpt" / f"final_{step:06d}_ema.pt")

    # ---- data
    train_rows = read_index(pairs_dir, d["split"])
    if d.get(
        "subset_n"
    ):  # overfit check: N evenly spaced k=0 pairs (train_n_clips = N scores them)
        train_rows = evenly([r for r in train_rows if int(r["k"]) == 0], int(d["subset_n"]))
    ds = S3Crops(
        train_rows, pairs_dir, sr_out, sr_in, d["crop"], bool(d.get("match_target_rms", True))
    )
    remaining = tr["steps"] - step
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=o["batch_size"],
        sampler=torch.utils.data.RandomSampler(
            ds,
            replacement=True,
            num_samples=max(1, remaining) * o["batch_size"],
            generator=torch.Generator().manual_seed(tr["seed"] + step),
        ),
        num_workers=d["num_workers"],
        worker_init_fn=worker_init,
        persistent_workers=d["num_workers"] > 0,
        drop_last=True,
    )

    def load_set(rows: list[dict]) -> dict:
        x48s, x16s, c48, c16 = [], [], [], []
        for r in rows:
            y, x = load_pair(r, pairs_dir, sr_out)
            x48s.append(torch.from_numpy(y)[None])
            x16s.append(resample(x48s[-1], sr_out, sr_in))
            c48.append(x)
            c16.append(resample(torch.from_numpy(x)[None], sr_out, sr_in)[0].numpy())
        deg48 = [t[0].numpy() for t in x48s]
        deg16 = [t[0].numpy() for t in x16s]
        n = len(rows)
        return {
            "x48": x48s,
            "x16": x16s,
            "c48": c48,
            "c16": c16,
            "deg48": deg48,
            "lsd_in": [lsd_m(deg48[i], c48[i], sr_out, ev) for i in range(n)],
            "hf_in": [lsd_m(deg48[i], c48[i], sr_out, ev, ev["hf_min_hz"]) for i in range(n)],
            "lsd16_in": [lsd_m(deg16[i], c16[i], sr_in, ev) for i in range(n)],
        }

    def write_rows(name: str, rows: list[dict]) -> None:
        if not (out / name).exists():
            with open(out / name, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)

    ev_rows = evenly(read_index(pairs_dir, ev["split"]), ev["n_clips"])
    dev = load_set(ev_rows)
    real_root = REPO / ev["real_dir"]
    real_rows = evenly(read_index(real_root, ev["real_split"]), ev["real_snapshots"])
    real48 = [load(real_root / r["file"], sr=sr_out)[0][:1] for r in real_rows]
    real16 = [resample(w, sr_out, sr_in) for w in real48]
    write_rows("pairs.csv", ev_rows)
    write_rows("real_clips.csv", real_rows)
    trs = None
    if ev.get("train_n_clips"):
        tr_rows = evenly([r for r in train_rows if int(r["k"]) == 0], int(ev["train_n_clips"]))
        trs = load_set(tr_rows)
        write_rows("train_clips.csv", tr_rows)

    def run_model(x16s, x48s, net) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """(y48, y16) per [1, T] clip on CPU; pads the sr_in length to `mult` (reflect)."""
        o48, o16 = [], []
        was_training = net.training
        net.eval()
        with torch.no_grad():
            for i in range(0, len(x16s), ev["batch_size"]):
                a, b = x16s[i : i + ev["batch_size"]], x48s[i : i + ev["batch_size"]]
                n = max(w.shape[-1] for w in a)
                n_pad = n + (-n) % mult
                pm = ev.get("pad_mode", "reflect")
                ba = torch.stack([pad_tail(w, n_pad, pm) for w in a]).to(device)
                bb = torch.stack([pad_tail(w, model.factor * n_pad, pm) for w in b]).to(device)
                y48, y16 = net(ba, bb)
                y48, y16 = y48.cpu(), y16.cpu()
                o48 += [y48[j, :, : w.shape[-1]] for j, w in enumerate(b)]
                o16 += [y16[j, :, : w.shape[-1]] for j, w in enumerate(a)]
        if was_training:
            net.train()
        return o48, o16

    def csv_writer(name: str, header: list[str]):
        new = not (out / name).exists()
        fh = open(out / name, "a", newline="")
        w = csv.writer(fh)
        if new:
            w.writerow(header)
        files.append(fh)
        return fh, w

    files: list = []
    eval_cols = [
        "step",
        "loss_full",
        "lsd_output",
        "lsd_input",
        "win_rate",
        "n_clips",
        "hf_lsd_output",
        "hf_lsd_input",
        "lsd16_output",
        "lsd16_input",
        "lsd16_body",
    ]
    met_cols = [
        "step",
        "pair",
        "lsd_output",
        "lsd_input",
        "loss_full",
        "hf_lsd_output",
        "hf_lsd_input",
        "lsd16_output",
        "lsd16_input",
        "lsd16_body",
    ]
    lossf, lw = csv_writer("loss.csv", ["step", "loss", "grad_norm", "sec_per_step", "lr"])
    termf, tw = csv_writer(
        "loss_terms.csv",
        [
            "step",
            "loss_stft",
            "loss_log",
            "loss_sc",
            "loss_mel",
            "loss_mert",
            "weight",
            "loss_total",
        ],
    )
    ganf, gw = csv_writer(
        "gan_terms.csv",
        [
            "step",
            "reg",
            "adv_g",
            "fm",
            "loss_g",
            "d_real",
            "d_fake",
            "d_grad_norm",
            "d_lr",
            "g_update",
        ],
    )
    evf, ew = csv_writer("eval.csv", eval_cols)
    metf, mw = csv_writer("metrics.csv", met_cols)
    if ema is not None:
        evef, eew = csv_writer("eval_ema.csv", eval_cols)
        metef, mew = csv_writer("metrics_ema.csv", met_cols)
        if trs is not None:
            evtef, etew = csv_writer("eval_train_ema.csv", eval_cols)
    raw_train = trs is not None and bool(ev.get("raw_train", False))  # overfit check: raw on train
    if raw_train:
        evtf, etw = csv_writer("eval_train.csv", eval_cols)

    def score(net, s: dict) -> dict:
        o48, o16 = run_model(s["x16"], s["x48"], net)
        n = len(o48)
        full = [
            eval_loss_fn(
                o48[i][None].to(device), torch.from_numpy(s["c48"][i])[None, None].to(device)
            ).item()
            for i in range(n)
        ]
        y48 = [t[0].numpy() for t in o48]
        y16 = [resample(t, sr_out, sr_in)[0].numpy() for t in o48]
        b16 = [t[0].numpy() for t in o16]
        r = {
            "o48": o48,
            "full": full,
            "lsd": [lsd_m(y48[i], s["c48"][i], sr_out, ev) for i in range(n)],
            "hf": [lsd_m(y48[i], s["c48"][i], sr_out, ev, ev["hf_min_hz"]) for i in range(n)],
            "lsd16": [lsd_m(y16[i], s["c16"][i], sr_in, ev) for i in range(n)],
            "lsd16_body": [lsd_m(b16[i], s["c16"][i], sr_in, ev) for i in range(n)],
        }
        r["win"] = float(np.mean(np.array(r["lsd"]) < np.array(s["lsd_in"])))
        return r

    def write_eval(fh, w, step: int, r: dict, s: dict, mfh=None, mwr=None) -> None:
        if mwr is not None:
            for i in range(len(r["o48"])):
                mwr.writerow(
                    [
                        step,
                        i,
                        f"{r['lsd'][i]:.4f}",
                        f"{s['lsd_in'][i]:.4f}",
                        f"{r['full'][i]:.6f}",
                        f"{r['hf'][i]:.4f}",
                        f"{s['hf_in'][i]:.4f}",
                        f"{r['lsd16'][i]:.4f}",
                        f"{s['lsd16_in'][i]:.4f}",
                        f"{r['lsd16_body'][i]:.4f}",
                    ]
                )
            mfh.flush()
        m = lambda k, src=r: f"{np.nanmean(src[k]):.4f}"  # noqa: E731
        w.writerow(
            [
                step,
                f"{np.mean(r['full']):.6f}",
                m("lsd"),
                m("lsd_in", s),
                f"{r['win']:.3f}",
                len(r["o48"]),
                m("hf"),
                m("hf_in", s),
                m("lsd16"),
                m("lsd16_in", s),
                m("lsd16_body"),
            ]
        )
        fh.flush()

    def evaluate(step: int) -> None:
        nonlocal best
        t = time.time()
        r = score(model, dev)
        write_eval(evf, ew, step, r, dev, metf, mw)
        a = out / "audio" / f"{step:06d}"
        msg = (
            f"  eval step {step} ({len(r['o48'])} train-dev clips): LSD48 {np.mean(r['lsd']):.4f}"
            f" (in {np.mean(dev['lsd_in']):.4f}), HF {np.nanmean(r['hf']):.4f}, "
            f"LSD16 {np.mean(r['lsd16']):.4f}, win {r['win']:.0%}"
        )
        sel, sel_state, sel_name, rs = float(np.mean(r["lsd"])), model.state_dict, "raw", r
        nets = [("", model)]
        if raw_train:
            rt = score(model, trs)
            write_eval(evtf, etw, step, rt, trs)
            msg += f"; train clips raw LSD48 {np.mean(rt['lsd']):.4f}"
        if ema is not None:
            re_ = score(ema.model, dev)
            write_eval(evef, eew, step, re_, dev, metef, mew)
            sel, sel_state, sel_name, rs = float(np.mean(re_["lsd"])), ema.state_dict, "ema", re_
            msg += (
                f"; EMA LSD48 {sel:.4f}, HF {np.nanmean(re_['hf']):.4f}, "
                f"LSD16 {np.mean(re_['lsd16']):.4f}"
            )
            nets.append(("_ema", ema.model))
            if trs is not None:
                rte = score(ema.model, trs)
                write_eval(evtef, etew, step, rte, trs)
                msg += f"; train clips EMA LSD48 {np.mean(rte['lsd']):.4f}"
        for i in range(min(len(ev_rows), ev["snapshot_pairs"])):
            save(a / f"{i}_degraded.wav", dev["x48"][i], sr_out)
            save(a / f"{i}_output.wav", r["o48"][i], sr_out)
            save(a / f"{i}_clean.wav", torch.from_numpy(dev["c48"][i])[None], sr_out)
            if ema is not None:
                save(a / f"{i}_output_ema.wav", rs["o48"][i], sr_out)
            spec_png(
                out / "spec" / f"{step:06d}_p{i}.png",
                [
                    ("degraded", dev["deg48"][i]),
                    ("output", rs["o48"][i][0].numpy()),
                    ("clean", dev["c48"][i]),
                ],
                sr_out,
                f"step {step}, train-dev clip {i} ({sel_name}): LSD48 {rs['lsd'][i]:.3f} "
                f"vs in {dev['lsd_in'][i]:.3f}",
            )
        for suf, net in nets:
            o48, _ = run_model(real16, real48, net)
            for i, y in enumerate(o48):
                save(a / f"real{i}_degraded.wav", real48[i], sr_out)
                save(a / f"real{i}_output{suf}.wav", y, sr_out)
        if sel < best["lsd_output"]:
            best = {"step": step, "lsd_output": round(sel, 6), "weights": sel_name}
            save_ckpt(out / "ckpt" / "best.pt", **sel_state())
            (out / "best.json").write_text(json.dumps(best) + "\n")
        print(msg + f" ({time.time() - t:.0f} s)", flush=True)

    def save_step_weights(step: int) -> None:
        torch.save(model.state_dict(), out / "ckpt" / f"step_{step:06d}.pt")
        if ema is not None:
            torch.save(ema.state_dict(), out / "ckpt" / f"step_{step:06d}_ema.pt")

    def checkpoint(step: int) -> None:
        extra = {} if ema is None else {"ema": ema.state_dict()}
        save_ckpt(
            out / "ckpt" / "last.pt",
            model=model.state_dict(),
            opt=opt.state_dict(),
            sched=sched.state_dict(),
            step=step,
            disc=disc.state_dict(),
            d_opt=d_opt.state_dict(),
            d_sched=d_sched.state_dict(),
            **extra,
        )

    n_head = sum(p.numel() for p in model.head.parameters())
    n_body = sum(p.numel() for p in model.body.parameters())
    print(
        f"{out.name}: stage 3, {len(train_rows)} train pairs at {sr_out} Hz, crop {d['crop']} "
        f"({d['crop'] / sr_out:.2f} s), batch {o['batch_size']} × {o.get('micro_batches', 1)} "
        f"micro, steps {step + 1}..{tr['steps']} on {device}; params body {n_body:,} "
        f"({'frozen' if freeze_body else 'trained'}) + head {n_head:,}; D "
        f"{sum(p.numel() for p in disc.parameters()):,} n_ffts {gc['n_ffts']}; eval "
        f"{len(ev_rows)} train-dev + {len(real_rows)} real dev",
        flush=True,
    )
    if step == 0:
        evaluate(0)

    mb = [int(o.get("micro_batches", 1))]  # list: grown in place on OOM (same effective batch)

    def grow_micro_batches(where: str) -> None:
        """OOM fallback: double the micro-batch count (never a smaller effective batch)."""
        opt.zero_grad(set_to_none=True)
        d_opt.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if mb[0] * 2 > int(o["batch_size"]):
            raise torch.OutOfMemoryError(f"OOM in {where} at micro_batches {mb[0]} (max)")
        mb[0] *= 2
        cfg["optim"]["micro_batches"] = mb[0]
        (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        print(f"OOM in {where} → micro_batches {mb[0]}, retrying", flush=True)

    def retry_oom(fn, *a):
        while True:
            try:
                return fn(*a)
            except torch.OutOfMemoryError:
                failed = True  # handled outside the except block so the failed graph is freed
            if failed:
                grow_micro_batches(fn.__name__)
    fakes: list[torch.Tensor] = []

    def gen_terms(x16, x48, c48) -> dict:
        with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
            y48, _ = model(x16, x48)
        t = loss_fn.terms(y48.float(), c48)
        t["reg"] = loss_fn.combine(t)
        disc.requires_grad_(False)
        with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
            lf, ff = disc(y48)
            with torch.no_grad():
                _, fr = disc(c48)
        disc.requires_grad_(True)
        t["adv_g"] = lsgan_g(lf, g_reduce)
        t["fm"] = feature_matching(fr, ff, g_reduce, fm_rel)
        t["y48"] = y48
        return t

    def balance_check(x16, x48, c48, step: int) -> None:
        """Gradient norm of each weighted generator term over the trained params, once."""
        k = max(1, x16.shape[0] // mb[0])
        t = gen_terms(x16[:k], x48[:k], c48[:k])
        norms = {}
        for name, lam in (("reg", lam_reg), ("adv_g", lam_adv), ("fm", lam_fm)):
            g = torch.autograd.grad(lam * t[name], params, retain_graph=True, allow_unused=True)
            norms[name] = float(torch.sqrt(sum((x.float() ** 2).sum() for x in g if x is not None)))
        rec = {
            "step": step,
            "examples": k,
            "lambda": {"reg": lam_reg, "adv": lam_adv, "fm": lam_fm},
            "grad_norm": norms,
            "adv_over_reg": norms["adv_g"] / norms["reg"],
            "fm_over_reg": norms["fm"] / norms["reg"],
            "terms": {n: float(t[n]) for n in ("reg", "adv_g", "fm")},
        }
        (out / "balance.json").write_text(json.dumps(rec, indent=1) + "\n")
        print(
            f"balance check (step {step}): grad norm reg {norms['reg']:.4g}, adv "
            f"{norms['adv_g']:.4g} ({rec['adv_over_reg']:.1%}), fm {norms['fm']:.4g} "
            f"({rec['fm_over_reg']:.1%})",
            flush=True,
        )
        del t
        opt.zero_grad(set_to_none=True)

    fake_oom = [os.environ.get("UME_FAKE_OOM_ONCE") == "1"]  # test hook for the OOM fallback

    def g_step(x16, x48, c48):
        opt.zero_grad(set_to_none=True)
        if fake_oom[0]:
            fake_oom[0] = False
            raise torch.OutOfMemoryError("fake OOM (UME_FAKE_OOM_ONCE)")
        fakes.clear()
        acc: dict = {}
        for a, b, c in zip(x16.chunk(mb[0]), x48.chunk(mb[0]), c48.chunk(mb[0]), strict=True):
            t = gen_terms(a, b, c)
            total = lam_reg * t["reg"] + lam_adv * t["adv_g"] + lam_fm * t["fm"]
            (total / mb[0]).backward()
            fakes.append(t.pop("y48").detach().float())
            t["loss_g"] = total
            for kk, v in t.items():
                acc[kk] = acc.get(kk, 0.0) + v.detach() / mb[0]
        return acc

    def d_only_forward(x16, x48, c48):
        fakes.clear()
        acc: dict = {}
        with torch.no_grad():
            for a, b, c in zip(x16.chunk(mb[0]), x48.chunk(mb[0]), c48.chunk(mb[0]), strict=True):
                with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
                    y48, _ = model(a, b)
                fakes.append(y48.float())
                t = loss_fn.terms(y48.float(), c)
                t["reg"] = loss_fn.combine(t)
                for kk, v in t.items():
                    acc[kk] = acc.get(kk, 0.0) + v / mb[0]
        return acc

    def d_update(c48):
        n = mb[0]
        fk = torch.cat(fakes).chunk(n)  # re-chunked: mb may have grown since the G pass
        for _ in range(d_steps):
            d_opt.zero_grad(set_to_none=True)
            r_acc = f_acc = 0.0
            for xc, fc in zip(c48.chunk(n), fk, strict=True):
                with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
                    lr_, _ = disc(xc)
                    lf_, _ = disc(fc)
                r, f = lsgan_d(lr_, lf_, g_reduce)
                ((r + f) / n).backward()
                r_acc, f_acc = r_acc + r.detach() / n, f_acc + f.detach() / n
            dgn = torch.nn.utils.clip_grad_norm_(disc.parameters(), float("inf"))
            d_opt.step()
        d_sched.step()
        return {"d_real": r_acc, "d_fake": f_acc, "d_grad_norm": dgn}

    stop_signal: list[int] = []
    signal.signal(signal.SIGTERM, lambda signum, _f: stop_signal.append(signum))
    budget_s = None if tr["max_hours"] is None else tr["max_hours"] * 3600
    t_start = t0 = time.time()
    reason = "steps"
    balanced = (out / "balance.json").exists()
    try:
        for x16, x48, c48 in loader:
            step += 1
            x16, x48, c48 = x16.to(device), x48.to(device), c48.to(device)
            g_update = step > d_only
            if g_update and not balanced and s3.get("balance_check", True):
                retry_oom(balance_check, x16, x48, c48, step)
                balanced = True
            if g_update:
                terms = retry_oom(g_step, x16, x48, c48)
                gn = torch.nn.utils.clip_grad_norm_(params, float(o.get("grad_clip") or "inf"))
                opt.step()
                sched.step()
                if ema is not None:
                    ema.update(model)
            else:
                terms = retry_oom(d_only_forward, x16, x48, c48)
                gn = torch.zeros(())
            dterms = retry_oom(d_update, c48)
            if not torch.isfinite(terms["reg"]):
                raise FloatingPointError(f"step {step}: non-finite reg loss {terms['reg']}")
            if step % tr["log_every"] == 0:
                dt = (time.time() - t0) / tr["log_every"]
                t0 = time.time()
                lw.writerow(
                    [
                        step,
                        f"{float(terms['reg']):.6f}",
                        f"{gn.item():.4f}",
                        f"{dt:.3f}",
                        f"{sched.get_last_lr()[0]:.3e}",
                    ]
                )
                lossf.flush()
                v = {k: f"{float(x):.6f}" for k, x in terms.items()}
                tw.writerow(
                    [step, v["lin"], v.get("log", ""), v.get("sc", ""), "", "", "", v["reg"]]
                )
                termf.flush()
                gw.writerow(
                    [
                        step,
                        v["reg"],
                        v.get("adv_g", ""),
                        v.get("fm", ""),
                        v.get("loss_g", ""),
                        *(f"{float(dterms[k]):.6f}" for k in ("d_real", "d_fake", "d_grad_norm")),
                        f"{d_sched.get_last_lr()[0]:.3e}",
                        int(g_update),
                    ]
                )
                ganf.flush()
                if step % (tr["log_every"] * 10) == 0:
                    print(
                        f"step {step}: reg {float(terms['reg']):.5f}, grad {gn.item():.3f}, "
                        f"{dt:.2f} s/step",
                        flush=True,
                    )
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
        evaluate(step)
        save_step_weights(step)
    checkpoint(step)
    if reason == "steps":
        if ema is not None:
            torch.save(ema.state_dict(), out / "model_ema.pt")
        torch.save(model.state_dict(), out / "model.pt")
    for fh in files:
        fh.close()
    print(
        f"stopped ({reason}) at step {step} after {(time.time() - t_start) / 3600:.2f} h: {out}",
        flush=True,
    )
