"""Diagnose stage-1 training runs from their saved checkpoints (CPU).

    uv run python scripts/diagnose_ckpts.py --config configs/diagnose_v1.yaml --list-train-files
    uv run python scripts/diagnose_ckpts.py --config configs/diagnose_v1.yaml           # all jobs
    uv run python scripts/diagnose_ckpts.py --config configs/diagnose_v1.yaml --summary-only

Tasks (config keys task1 / task2 / extras / task5 / task6):
1. Matched train vs train-dev gap: a fixed train subset the size of train-dev, scored with the
   train.py eval protocol at several checkpoints.
2. Checkpoint averaging (EMA/SWA proxy): uniform average of 1k checkpoints, on train-dev.
3. Error breakdown (train-dev, two checkpoints): per song, per degradation condition (params.jsonl),
   per frequency band LSD.
4. Level: MR-STFT loss before/after the L1-optimal and least-squares scalar output gain; RMS ratios.
5. Windows (task5): loss/LSD on crop-length windows, model run on the full clip vs the window alone.
6. No-pad eval (task6): clips cut to a multiple of crop_multiple instead of zero-padded.

Eval protocol = scripts/train.py evaluate(): pairs at pairs_sr → resample to model_sr, full clip,
batches of eval.batch_size zero-padded to model.crop_multiple and trimmed after, loss_full =
MultiResSTFTL1(output, clean), LSD = lsd_at(output, clean, sr, eval cfg) (loudness-matched),
win = LSD out < LSD in. Model in fp32 (train.py also evals without autocast).

Writes <out_dir>/: cache/<set>.pt (resampled set), clips/<job>.csv (per clip; a job whose CSV exists
is skipped, so reruns resume), task1.csv, task2.csv, task3_*.csv, task4.csv, summary.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from ume.data.pairs import load_pair, read_index
from ume.eval.metrics import match_loudness, power_spec
from ume.eval.snapshots import lsd_at
from ume.losses.stft import MultiResSTFTL1
from ume.models.hifipp import HiFiPlusPlus
from ume.utils.audio import resample

REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- sets
def train_subset(rows: list[dict], n: int, k: int) -> list[dict]:
    """n (song, chunk) pairs spread evenly over all songs, variant k; deterministic."""
    by_song: dict[str, dict[int, dict]] = defaultdict(dict)
    for r in rows:
        if int(r["k"]) == k:
            by_song[r["song_id"]][int(r["chunk"])] = r
    songs = sorted(by_song)
    base, extra = divmod(n, len(songs))
    extra_songs = (
        {songs[i] for i in np.linspace(0, len(songs) - 1, extra).round().astype(int)}
        if extra
        else set()
    )
    out = []
    for s in songs:
        chunks = sorted(by_song[s])
        m = min(len(chunks), base + (s in extra_songs))
        idx = np.linspace(0, len(chunks) - 1, m + 2)[1:-1].round().astype(int) if m else []
        out += [by_song[s][chunks[i]] for i in idx]
    return out


def set_rows(pairs_dir: Path, name: str, n_train: int) -> list[dict]:
    if name == "train_dev":
        return read_index(pairs_dir, "train_dev")  # = train.py evenly(rows, None)
    if name.startswith("train_k"):
        return train_subset(read_index(pairs_dir, "train"), n_train, int(name[len("train_k") :]))
    raise ValueError(name)


def build_cache(
    path: Path,
    rows: list[dict],
    pairs_dir: Path,
    pairs_sr: int,
    sr: int,
    ev: dict,
    loss_fn: MultiResSTFTL1,
) -> None:
    ys, xs, lsd_in, loss_in = [], [], [], []
    for r in rows:
        y, x = load_pair(r, pairs_dir, pairs_sr)
        y = resample(torch.from_numpy(y)[None], pairs_sr, sr)
        x = resample(torch.from_numpy(x)[None], pairs_sr, sr)
        ys.append(y)
        xs.append(x)
        lsd_in.append(lsd_at(y[0].numpy(), x[0].numpy(), sr, ev))
        loss_in.append(loss_fn(y[None], x[None]).item())
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"rows": rows, "y": ys, "x": xs, "lsd_in": lsd_in, "loss_in": loss_in, "sr": sr}, path
    )


# ---------------------------------------------------------------- per-clip extras
def band_lsd(y: np.ndarray, ref: np.ndarray, sr: int, ev: dict, bands) -> list[float]:
    """lsd_at restricted to frequency bands [lo, hi) (same loudness match, n_fft, hop, eps)."""
    if ev["match_loudness"]:
        y = match_loudness(y, ref, sr)
    f, py = power_spec(y, sr, ev["n_fft"], ev["hop"])
    _, pr = power_spec(ref, sr, ev["n_fft"], ev["hop"])
    d2 = (np.log10(pr + ev["eps"]) - np.log10(py + ev["eps"])) ** 2
    out = []
    for lo, hi in bands:
        m = (f >= lo) & (f < hi) if hi < sr / 2 else (f >= lo)
        out.append(float(np.mean(np.sqrt(np.mean(d2[m], axis=0)))))
    return out


def mags(w: torch.Tensor, loss_fn: MultiResSTFTL1) -> list[torch.Tensor]:
    """|STFT| at each MultiResSTFTL1 resolution (same window/hop/center as its forward)."""
    w = w.reshape(1, -1)
    return [
        torch.stft(w, n, hop, window=getattr(loss_fn, f"win_{n}"), return_complex=True).abs()
        for n, hop in loss_fn.res
    ]


def gain_stats(y: torch.Tensor, x: torch.Tensor, loss_fn, search_db) -> dict:
    """MR-STFT L1 of g·y vs x at g = 1, least-squares g, and L1-optimal g (golden section in dB)."""
    a, b = mags(y, loss_fn), mags(x, loss_fn)

    def loss(g: float) -> float:
        return float(sum((g * ai - bi).abs().mean() for ai, bi in zip(a, b, strict=True)) / len(a))

    num = sum((ai * bi).mean() for ai, bi in zip(a, b, strict=True))
    den = sum((ai * ai).mean() for ai in a)
    g_ls = float(num / den) if den > 0 else 1.0
    lo, hi = search_db
    phi = (math.sqrt(5) - 1) / 2
    c, d = hi - phi * (hi - lo), lo + phi * (hi - lo)
    fc, fd = loss(10 ** (c / 20)), loss(10 ** (d / 20))
    for _ in range(40):  # convex in g ⇒ unimodal in dB
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = loss(10 ** (c / 20))
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = loss(10 ** (d / 20))
    g_db = (lo + hi) / 2
    return {
        "loss_g1": loss(1.0),
        "g_ls_db": 20 * math.log10(max(g_ls, 1e-12)),
        "loss_gls": loss(g_ls),
        "g_l1_db": g_db,
        "loss_gl1": loss(10 ** (g_db / 20)),
    }


def rms_db(w: np.ndarray) -> float:
    return 10 * math.log10(float(np.mean(w.astype(np.float64) ** 2)) + 1e-20)


# ---------------------------------------------------------------- jobs
def load_state(run_dir: Path, steps: list[int]) -> dict:
    sds = [torch.load(run_dir / "ckpt" / f"step_{s:06d}.pt", map_location="cpu") for s in steps]
    if len(sds) == 1:
        return sds[0]
    return {k: torch.stack([sd[k].float() for sd in sds]).mean(0) for k in sds[0]}


_CACHE: dict[str, dict] = {}


def run_job(job: dict) -> tuple[str, float]:
    torch.set_num_threads(1)
    t0 = time.time()
    cfg = yaml.safe_load((REPO / job["run_dir"] / "config.yaml").read_text())
    ev, sr = cfg["eval"], cfg["data"]["model_sr"]
    if job["set"] not in _CACHE:
        _CACHE.clear()  # one set in memory per worker
        _CACHE[job["set"]] = torch.load(job["cache"], weights_only=False)
    S = _CACHE[job["set"]]
    model = HiFiPlusPlus(sr=sr, **cfg["model"]).eval()
    model.load_state_dict(load_state(REPO / job["run_dir"], job["steps"]))
    loss_fn = MultiResSTFTL1(cfg["loss"]["n_ffts"], cfg["loss"]["hop_divisor"])
    mult, bs = model.crop_multiple, ev["batch_size"]
    if job.get("trunc"):  # task 6: no zero padding; cut each clip to a multiple of crop_multiple
        n = [w.shape[-1] - w.shape[-1] % mult for w in S["y"]]
        ys = [w[..., :k] for w, k in zip(S["y"], n, strict=True)]
        xs = [w[..., :k] for w, k in zip(S["x"], n, strict=True)]
        S = {
            "rows": S["rows"],
            "y": ys,
            "x": xs,
            "lsd_in": [
                lsd_at(a[0].numpy(), b[0].numpy(), sr, ev) for a, b in zip(ys, xs, strict=True)
            ],
            "loss_in": [loss_fn(a[None], b[None]).item() for a, b in zip(ys, xs, strict=True)],
        }
    if job.get("windows"):
        rows = window_rows(model, S, loss_fn, sr, ev, job["windows"], cfg["data"]["crop"])
        write_csv(Path(job["csv"]), rows)
        return job["name"], time.time() - t0
    outs = []
    with torch.no_grad():
        for i in range(0, len(S["y"]), bs):  # as train.py run_model
            chunk = S["y"][i : i + bs]
            n = max(w.shape[-1] for w in chunk)
            n_pad = n + (-n) % mult
            b = torch.stack([F.pad(w, (0, n_pad - w.shape[-1])) for w in chunk])
            yb = model(b)
            outs += [yb[j, :, : w.shape[-1]] for j, w in enumerate(chunk)]
        rows = []
        for i, o in enumerate(outs):
            x = S["x"][i]
            o_np, x_np, y_np = o[0].numpy(), x[0].numpy(), S["y"][i][0].numpy()
            r = S["rows"][i]
            row = {
                "i": i,
                "file": r["file"],
                "song_id": r["song_id"],
                "artist": r["artist"],
                "chunk": r["chunk"],
                "k": r["k"],
                "loss_full": loss_fn(o[None], x[None]).item(),
                "lsd_output": lsd_at(o_np, x_np, sr, ev),
                "lsd_input": S["lsd_in"][i],
                "loss_input": S["loss_in"][i],
            }
            if job["extras"]:
                ex = job["extras"]
                for (lo, hi), v_o, v_i in zip(
                    ex["bands_hz"],
                    band_lsd(o_np, x_np, sr, ev, ex["bands_hz"]),
                    band_lsd(y_np, x_np, sr, ev, ex["bands_hz"]),
                    strict=True,
                ):
                    row[f"lsd_out_{lo}_{hi}"], row[f"lsd_in_{lo}_{hi}"] = v_o, v_i
                for pre, w in (("out", o), ("in", S["y"][i])):
                    for key, v in gain_stats(w, x, loss_fn, ex["gain_search_db"]).items():
                        row[f"{pre}_{key}"] = v
                row["rms_in_minus_clean_db"] = rms_db(y_np) - rms_db(x_np)
                row["rms_out_minus_clean_db"] = rms_db(o_np) - rms_db(x_np)
            rows.append(row)
    path = Path(job["csv"])
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)
    return job["name"], time.time() - t0


@torch.no_grad()
def window_rows(model, S: dict, loss_fn, sr: int, ev: dict, wcfg: dict, crop: int) -> list[dict]:
    """Task 5: loss/LSD/level on crop-length windows (start, middle, end of the clip) when the model
    runs on the full clip (eval protocol) vs on that window alone (training protocol: a `crop`
    input with no padding). Every `every`-th clip of the set."""
    rows = []
    for i in range(0, len(S["y"]), wcfg["every"]):
        y, x = S["y"][i], S["x"][i]
        n = y.shape[-1]
        o = model(F.pad(y, (0, (-n) % model.crop_multiple))[None])[..., :n]
        wins = {
            "start": (0, crop),
            "middle": ((n - crop) // 2, (n - crop) // 2 + crop),
            "end": (n - crop, n),
        }
        for wname, (a, b) in wins.items():
            oc = model(y[None, :, a:b])
            xw = x[None, :, a:b]
            row = {
                "i": i,
                "song_id": S["rows"][i]["song_id"],
                "window": wname,
                "start": a,
                "loss_fullrun": loss_fn(o[..., a:b], xw).item(),
                "loss_croprun": loss_fn(oc, xw).item(),
                "loss_input": loss_fn(y[None, :, a:b], xw).item(),
            }
            for tag, w in (("fullrun", o[0, 0, a:b]), ("croprun", oc[0, 0])):
                row[f"lsd_{tag}"] = lsd_at(w.numpy(), xw[0, 0].numpy(), sr, ev)
                row[f"rms_{tag}_minus_clean_db"] = rms_db(w.numpy()) - rms_db(xw[0, 0].numpy())
            row["lsd_input"] = lsd_at(y[0, a:b].numpy(), xw[0, 0].numpy(), sr, ev)
            rows.append(row)
    return rows


def make_jobs(cfg: dict, out: Path) -> list[dict]:
    jobs, ex = [], cfg["extras"]

    def add(run: str, steps: list[int], set_name: str, name: str) -> None:
        jobs.append(
            {
                "name": f"{name}__{set_name}",
                "run": run,
                "run_dir": cfg["runs"][run],
                "steps": steps,
                "set": set_name,
                "cache": str(out / "cache" / f"{set_name}.pt"),
                "csv": str(out / "clips" / f"{name}__{set_name}.csv"),
                "extras": ex if set_name == "train_dev" else None,
            }
        )

    for e in cfg["task1"]:
        for s in e["steps"]:
            for st in e["sets"]:
                add(e["run"], [s], st, f"{e['run']}_{s}")
    for e in cfg["task2"]:
        steps = list(range(e["lo"], e["hi"] + 1, 1000))
        add(e["run"], steps, "train_dev", f"{e['run']}_avg{e['lo'] // 1000}-{e['hi'] // 1000}k")
    for run, step in cfg.get("task6", {}).get("models", []):
        for st in cfg["task6"]["sets"]:
            jobs.append(
                {
                    "name": f"{run}_{step}_trunc__{st}",
                    "run": run,
                    "run_dir": cfg["runs"][run],
                    "steps": [step],
                    "set": st,
                    "cache": str(out / "cache" / f"{st}.pt"),
                    "csv": str(out / "clips" / f"{run}_{step}_trunc__{st}.csv"),
                    "extras": None,
                    "trunc": True,
                }
            )
    w = cfg.get("task5")
    if w:
        (out / "windows").mkdir(parents=True, exist_ok=True)
        for run, step in w["models"]:
            for st in w["sets"]:
                jobs.append(
                    {
                        "name": f"win_{run}_{step}__{st}",
                        "run": run,
                        "run_dir": cfg["runs"][run],
                        "steps": [step],
                        "set": st,
                        "cache": str(out / "cache" / f"{st}.pt"),
                        "csv": str(out / "windows" / f"{run}_{step}__{st}.csv"),
                        "extras": None,
                        "windows": w,
                    }
                )

    # priority: A train_k0 + the train_dev pipeline check first, then averages, then the rest
    def prio(j):
        if j["name"] in ("A_8000__train_dev", "A_30000__train_dev"):
            return 0
        if j["name"] in ("A_7000__train_dev", "A_27000__train_dev", "A_28000__train_dev"):
            return 5
        if j["run"] == "A" and j["set"] == "train_k0":
            return 1
        if "avg" in j["name"] and j["run"] == "A":
            return 2
        if j["set"] == "train_dev":
            return 3
        return 4

    return sorted(jobs, key=prio)


# ---------------------------------------------------------------- summary
def read_clips(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return [
            {k: (float(v) if k not in ("file", "song_id", "artist") else v) for k, v in r.items()}
            for r in csv.DictReader(fh)
        ]


def agg(rows: list[dict]) -> dict:
    lo = np.array([r["loss_full"] for r in rows])
    so = np.array([r["lsd_output"] for r in rows])
    si = np.array([r["lsd_input"] for r in rows])
    return {
        "n": len(rows),
        "loss_full": lo.mean(),
        "loss_se": lo.std(ddof=1) / math.sqrt(len(lo)),
        "lsd_output": so.mean(),
        "lsd_input": si.mean(),
        "win_rate": float(np.mean(so < si)),
        "loss_input": np.mean([r["loss_input"] for r in rows]),
    }


def eval_csv(run_dir: Path) -> dict[int, dict]:
    with open(REPO / run_dir / "eval.csv", newline="") as fh:
        return {int(r["step"]): {k: float(v) for k, v in r.items()} for r in csv.DictReader(fh)}


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def md_table(rows: list[dict], cols: list[str], fmt: dict | None = None) -> str:
    fmt = fmt or {}
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            cells.append(fmt.get(c, "{:.4f}").format(v) if isinstance(v, float) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def degradation_factors(p: dict) -> dict:
    room, mic, dyn, dsp, codec = p["room"], p["mic"], p["dyn"], p["dsp"], p["codec"]
    rt = room["rt60_mid"] if room else None
    kb = codec.get("kbps")
    return {
        "room": "off"
        if room is None
        else ("rt60<0.5" if rt < 0.5 else "rt60 0.5-0.75" if rt < 0.75 else "rt60>=0.75"),
        "mic": "phone_ir" if mic.get("phone") else "parametric",
        "mic_clip": "on" if mic.get("clip") else "off",
        "mic_lowpass": "on" if mic.get("lowpass_hz") else "off",
        "dyn(comp/limiter)": "on" if dyn else "off",
        "dsp(gate/denoise)": "on" if dsp else "off",
        "codec": codec["kind"]
        if kb is None
        else f"{codec['kind']} {'<64' if kb < 64 else '64-127' if kb < 128 else '>=128'} kbps",
        "codec_reshare": "on" if codec.get("reshare_kbps") else "off",
    }


def summarize(cfg: dict, out: Path) -> None:
    clips = {p.stem: read_clips(p) for p in sorted((out / "clips").glob("*.csv"))}
    md = [
        "# diagnose_v1 summary",
        "",
        "Tasks 1-4 use the train.py eval protocol, which zero-pads each clip by 768 samples; "
        "task 5/6 show that pad distorts the last ~3 s of output, so tasks 1-4 include that "
        "artifact. Per-clip CSVs in clips/. loss = MR-STFT L1 (eval loss_full); "
        "LSD loudness-matched; "
        "win = LSD out < LSD in. ± = standard error over clips (not over checkpoints).",
        "",
    ]
    evc = {k: eval_csv(Path(v)) for k, v in cfg["runs"].items()}

    # pipeline check: recomputed train_dev vs eval.csv
    chk = []
    for name, rows in clips.items():
        run, rest = name.split("_", 1)
        step_s, set_name = rest.split("__")
        if set_name == "train_dev" and step_s.isdigit():
            a, e = agg(rows), evc[run].get(int(step_s))
            if e:
                chk.append(
                    {
                        "run": run,
                        "step": int(step_s),
                        "loss recomputed": a["loss_full"],
                        "loss eval.csv": e["loss_full"],
                        "LSD recomputed": a["lsd_output"],
                        "LSD eval.csv": e["lsd_output"],
                        "win recomputed": a["win_rate"],
                        "win eval.csv": e["win_rate"],
                    }
                )
    if chk:
        md += [
            "## Pipeline check (train_dev recomputed on CPU fp32 vs eval.csv from the GPU run)",
            "",
            md_table(chk, list(chk[0])),
            "",
        ]

    # task 1
    t1 = []
    for e in cfg["task1"]:
        run = e["run"]
        for s in e["steps"]:
            row = {"run": run, "step": s}
            for st in ("train_k0", "train_k1"):
                key = f"{run}_{s}__{st}"
                if key in clips:
                    a = agg(clips[key])
                    row |= {
                        f"{st} loss": a["loss_full"],
                        f"{st} loss±": a["loss_se"],
                        f"{st} LSD out": a["lsd_output"],
                        f"{st} LSD in": a["lsd_input"],
                        f"{st} win": a["win_rate"],
                        f"{st} loss_in": a["loss_input"],
                    }
            ev = evc[run].get(s)
            if ev:
                row |= {
                    "train_dev loss (eval.csv)": ev["loss_full"],
                    "train_dev LSD out (eval.csv)": ev["lsd_output"],
                    "train_dev LSD in": ev["lsd_input"],
                    "train_dev win": ev["win_rate"],
                }
            if not any(r["run"] == run and r["step"] == s for r in t1):
                t1.append(row)
            else:
                next(r for r in t1 if r["run"] == run and r["step"] == s).update(row)
    t1 = [r for r in t1 if "train_k0 loss" in r or "train_k1 loss" in r]
    for r in t1:
        if "train_k0 loss" in r and "train_dev loss (eval.csv)" in r:
            r["gap loss (dev−train)"] = r["train_dev loss (eval.csv)"] - r["train_k0 loss"]
            r["gap LSD (dev−train)"] = r["train_dev LSD out (eval.csv)"] - r["train_k0 LSD out"]
    if t1:
        write_csv(out / "task1.csv", t1)
        cols = [
            "run",
            "step",
            "train_k0 loss",
            "train_k0 LSD out",
            "train_k0 LSD in",
            "train_k0 win",
            "train_dev loss (eval.csv)",
            "train_dev LSD out (eval.csv)",
            "train_dev LSD in",
            "train_dev win",
            "gap loss (dev−train)",
            "gap LSD (dev−train)",
        ]
        md += [
            "## Task 1: matched train subset vs train-dev",
            "",
            f"train_k0 = {cfg['sets']['train_subset_n']} train chunks evenly over all train "
            "songs, variant k=0. train_k0 loss_in (input vs clean) = "
            f"{t1[0].get('train_k0 loss_in', float('nan')):.4f}; train_dev loss_in in "
            "task 4.",
            "",
            md_table(t1, cols),
            "",
        ]
        k1 = [r for r in t1 if "train_k1 loss" in r]
        if k1:
            md += [
                "Second degradation variant (k=1, same chunks):",
                "",
                md_table(
                    k1,
                    [
                        "run",
                        "step",
                        "train_k0 loss",
                        "train_k1 loss",
                        "train_k0 LSD out",
                        "train_k1 LSD out",
                        "train_k1 LSD in",
                    ],
                ),
                "",
            ]

    # task 2
    t2 = []
    for e in cfg["task2"]:
        key = f"{e['run']}_avg{e['lo'] // 1000}-{e['hi'] // 1000}k__train_dev"
        if key not in clips:
            continue
        a = agg(clips[key])
        ev = evc[e["run"]]
        win = [ev[s] for s in range(e["lo"], e["hi"] + 1, 1000) if s in ev]
        best_all = min((v for s, v in ev.items() if s > 0), key=lambda v: v["loss_full"])
        t2.append(
            {
                "run": e["run"],
                "window": f"{e['lo']}-{e['hi']}",
                "n_ckpt": len(win),
                "avg loss": a["loss_full"],
                "avg LSD": a["lsd_output"],
                "avg win": a["win_rate"],
                "window mean loss": float(np.mean([v["loss_full"] for v in win])),
                "window best loss": min(v["loss_full"] for v in win),
                "window mean LSD": float(np.mean([v["lsd_output"] for v in win])),
                "window best LSD": min(v["lsd_output"] for v in win),
                "run best loss (step)": f"{best_all['loss_full']:.4f} ({int(best_all['step'])})",
            }
        )
    if t2:
        write_csv(out / "task2.csv", t2)
        md += [
            "## Task 2: checkpoint weight averages on train_dev",
            "",
            "Single-checkpoint numbers from eval.csv.",
            "",
            md_table(t2, list(t2[0])),
            "",
        ]

    # task 3 + 4
    (r1, s1), (r2, s2) = cfg["extras"]["compare"]
    k1, k2 = f"{r1}_{s1}__train_dev", f"{r2}_{s2}__train_dev"
    if k1 in clips and k2 in clips:
        a_rows, b_rows = clips[k1], clips[k2]
        params = {}
        with open(REPO / cfg["pairs_dir"] / "params.jsonl") as fh:
            for line in fh:
                d = json.loads(line)
                if d["file"].startswith("train_dev/"):
                    params[d["file"]] = degradation_factors(d["params"])
        diff = []
        for a, b in zip(a_rows, b_rows, strict=True):
            assert a["file"] == b["file"]
            diff.append(
                {
                    "file": a["file"],
                    "song_id": a["song_id"],
                    "artist": a["artist"],
                    "d_loss": b["loss_full"] - a["loss_full"],
                    "d_lsd": b["lsd_output"] - a["lsd_output"],
                    "loss_a": a["loss_full"],
                    "lsd_a": a["lsd_output"],
                    "lsd_in": a["lsd_input"],
                    **params[a["file"]],
                }
            )
        write_csv(out / "task3_clips.csv", diff)
        lab = f"{r2}@{s2 // 1000}k − {r1}@{s1 // 1000}k"
        md += [
            f"## Task 3: what changes from {r1}@{s1 // 1000}k to {r2}@{s2 // 1000}k (train_dev)",
            "",
            f"Δ = {lab}; positive = worse late. frac_worse = share of clips with Δ > 0.",
            "",
        ]

        def group(key: str) -> list[dict]:
            g = defaultdict(list)
            for d in diff:
                g[d[key]].append(d)
            res = []
            for v, ds in sorted(g.items()):
                dl = np.array([d["d_loss"] for d in ds])
                ds_ = np.array([d["d_lsd"] for d in ds])
                res.append(
                    {
                        key: v,
                        "n": len(ds),
                        "Δloss": dl.mean(),
                        "Δloss±": dl.std(ddof=1) / math.sqrt(len(dl)) if len(dl) > 1 else 0.0,
                        "ΔLSD": ds_.mean(),
                        "frac_worse(LSD)": float(np.mean(ds_ > 0)),
                        f"LSD@{s1 // 1000}k": np.mean([d["lsd_a"] for d in ds]),
                        "LSD in": np.mean([d["lsd_in"] for d in ds]),
                    }
                )
            return res

        songs = group("song_id")
        for r in songs:
            r["artist"] = next(d["artist"] for d in diff if d["song_id"] == r["song_id"])
            r["song_id"] = r["song_id"][:8]
        write_csv(out / "task3_songs.csv", songs)
        md += [
            "### Per song",
            "",
            md_table(
                sorted(songs, key=lambda r: -r["ΔLSD"]),
                [
                    "song_id",
                    "artist",
                    "n",
                    "Δloss",
                    "ΔLSD",
                    "frac_worse(LSD)",
                    f"LSD@{s1 // 1000}k",
                    "LSD in",
                ],
            ),
            "",
        ]
        conds = []
        for key in [
            "room",
            "mic",
            "mic_clip",
            "mic_lowpass",
            "dyn(comp/limiter)",
            "dsp(gate/denoise)",
            "codec",
            "codec_reshare",
        ]:
            for r in group(key):
                conds.append({"factor": key, "level": r.pop(key), **r})
        write_csv(out / "task3_conditions.csv", conds)
        md += ["### Per degradation condition", "", md_table(conds, list(conds[0])), ""]
        bands = cfg["extras"]["bands_hz"]
        brow = []
        for lo, hi in bands:
            brow.append(
                {
                    "band Hz": f"{lo}-{hi}",
                    "LSD in": np.mean([r[f"lsd_in_{lo}_{hi}"] for r in a_rows]),
                    f"LSD out {r1}@{s1 // 1000}k": np.mean(
                        [r[f"lsd_out_{lo}_{hi}"] for r in a_rows]
                    ),
                    f"LSD out {r2}@{s2 // 1000}k": np.mean(
                        [r[f"lsd_out_{lo}_{hi}"] for r in b_rows]
                    ),
                }
            )
        write_csv(out / "task3_bands.csv", brow)
        md += [
            "### Per-band LSD (loudness-matched, bins in [lo, hi))",
            "",
            md_table(brow, list(brow[0])),
            "",
        ]

    # task 4 (every train_dev job with extras)
    t4 = []
    for name, rows in clips.items():
        if not name.endswith("__train_dev") or "out_loss_g1" not in rows[0]:
            continue

        def m(k, rows=rows):  # noqa: E306
            return float(np.mean([r[k] for r in rows]))

        rm = np.array([r["rms_out_minus_clean_db"] for r in rows])
        t4.append(
            {
                "model": name.split("__")[0],
                "loss": m("out_loss_g1"),
                "loss @LS gain": m("out_loss_gls"),
                "loss @L1 gain": m("out_loss_gl1"),
                "frac removed (L1 gain)": 1 - m("out_loss_gl1") / m("out_loss_g1"),
                "L1 gain dB median": float(np.median([r["out_g_l1_db"] for r in rows])),
                "|L1 gain| dB mean": m_abs(rows, "out_g_l1_db"),
                "out−clean RMS dB median": float(np.median(rm)),
                "out−clean RMS dB p10/p90": "{:.1f}/{:.1f}".format(*np.percentile(rm, [10, 90])),
            }
        )
    if t4:
        rows = (
            clips[k1]
            if k1 in clips
            else next(v for k, v in clips.items() if k.endswith("__train_dev"))
        )
        ri = np.array([r["rms_in_minus_clean_db"] for r in rows])
        gi = np.array([r["in_g_l1_db"] for r in rows])
        inp = {
            "model": "input (degraded)",
            "loss": float(np.mean([r["in_loss_g1"] for r in rows])),
            "loss @LS gain": float(np.mean([r["in_loss_gls"] for r in rows])),
            "loss @L1 gain": float(np.mean([r["in_loss_gl1"] for r in rows])),
            "L1 gain dB median": float(np.median(gi)),
            "|L1 gain| dB mean": float(np.mean(np.abs(gi))),
            "out−clean RMS dB median": float(np.median(ri)),
            "out−clean RMS dB p10/p90": f"{np.percentile(ri, 10):.1f}/{np.percentile(ri, 90):.1f}",
        }
        inp["frac removed (L1 gain)"] = 1 - inp["loss @L1 gain"] / inp["loss"]
        t4.insert(0, inp)
        write_csv(out / "task4.csv", t4)
        hist = np.histogram(ri, bins=[-30, -12, -6, -3, -1, 1, 3, 6, 12, 30])
        md += [
            "## Task 4: level (train_dev)",
            "",
            "loss = MR-STFT L1 of g·output vs clean; LS gain = least squares on the MR-STFT "
            "magnitudes; L1 gain = golden-section minimum of the loss itself. RMS columns: "
            "output (or input row: degraded) RMS minus clean RMS.",
            "",
            md_table(t4, list(t4[0])),
            "",
            "Input − clean RMS (dB) histogram: "
            + ", ".join(
                f"[{hist[1][i]:g},{hist[1][i + 1]:g}): {hist[0][i]}" for i in range(len(hist[0]))
            ),
            "",
        ]
    # task 5
    t5 = []
    for p in sorted((out / "windows").glob("*.csv")) if (out / "windows").exists() else []:
        model, set_name = p.stem.split("__")
        with open(p, newline="") as fh:
            wr = list(csv.DictReader(fh))
        for wname in ("start", "middle", "end"):
            rs = [r for r in wr if r["window"] == wname]

            def mean(k, rs=rs):
                return float(np.mean([float(r[k]) for r in rs]))

            def med(k, rs=rs):
                return float(np.median([float(r[k]) for r in rs]))

            t5.append(
                {
                    "model": model,
                    "set": set_name,
                    "window": f"{wname} @{rs[0]['start']}",
                    "n": len(rs),
                    "loss full-run": mean("loss_fullrun"),
                    "loss crop-run": mean("loss_croprun"),
                    "LSD full-run": mean("lsd_fullrun"),
                    "LSD crop-run": mean("lsd_croprun"),
                    "LSD input": mean("lsd_input"),
                    "out−clean RMS dB full-run (median)": med("rms_fullrun_minus_clean_db"),
                    "out−clean RMS dB crop-run (median)": med("rms_croprun_minus_clean_db"),
                }
            )
    if t5:
        write_csv(out / "task5.csv", t5)
        crop = yaml.safe_load((REPO / cfg["runs"]["A"] / "config.yaml").read_text())["data"]["crop"]
        md += [
            "## Task 5: crop-length windows, full-clip inference vs crop inference",
            "",
            f"Window = {crop} samples (the training crop) at the clip's start / middle / end. "
            "full-run = model run on the whole 10 s clip (eval protocol), window cut from its "
            "output; crop-run = model run on the window alone (training protocol).",
            "",
            md_table(
                t5,
                list(t5[0]),
                {
                    "out−clean RMS dB full-run (median)": "{:+.2f}",
                    "out−clean RMS dB crop-run (median)": "{:+.2f}",
                },
            ),
            "",
        ]
    # task 6
    t6 = []
    for run, step in cfg.get("task6", {}).get("models", []):
        for st in cfg["task6"]["sets"]:
            kp, kt = f"{run}_{step}__{st}", f"{run}_{step}_trunc__{st}"
            if kp in clips and kt in clips:
                a, b = agg(clips[kp]), agg(clips[kt])
                t6.append(
                    {
                        "model": f"{run}@{step // 1000}k",
                        "set": st,
                        "loss zero-pad (eval)": a["loss_full"],
                        "loss no-pad": b["loss_full"],
                        "LSD zero-pad (eval)": a["lsd_output"],
                        "LSD no-pad": b["lsd_output"],
                        "LSD in no-pad": b["lsd_input"],
                        "win zero-pad": a["win_rate"],
                        "win no-pad": b["win_rate"],
                    }
                )
    if t6:
        write_csv(out / "task6.csv", t6)
        md += [
            "## Task 6: eval without the 768-sample zero pad",
            "",
            "no-pad = clip cut to 159744 samples (multiple of crop_multiple) instead of "
            "zero-padded to 160768; all 305 clips.",
            "",
            md_table(t6, list(t6[0])),
            "",
        ]
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


def m_abs(rows: list[dict], k: str) -> float:
    return float(np.mean([abs(r[k]) for r in rows]))


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/diagnose_v1.yaml")
    ap.add_argument(
        "--list-train-files",
        action="store_true",
        help="print the pair files the train subsets need (relative to pairs_dir)",
    )
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--only", help="comma-separated job names to run (default: all)")
    args = ap.parse_args()
    cfg = yaml.safe_load((REPO / args.config).read_text())
    out = REPO / cfg["out_dir"]
    run_cfg = yaml.safe_load((REPO / cfg["runs"]["A"] / "config.yaml").read_text())
    d, ev = run_cfg["data"], run_cfg["eval"]
    for r in cfg["runs"].values():  # all runs must share data + eval settings for the cache
        c = yaml.safe_load((REPO / r / "config.yaml").read_text())
        assert (
            c["data"]["pairs_dir"] == d["pairs_dir"]
            and c["eval"] == ev
            and c["data"]["model_sr"] == d["model_sr"]
            and c["loss"]["n_ffts"] == run_cfg["loss"]["n_ffts"]
        )
    cfg["pairs_dir"] = d["pairs_dir"]
    pairs_dir = REPO / d["pairs_dir"]
    set_names = sorted({s for e in cfg["task1"] for s in e["sets"]} | {"train_dev"})
    if args.list_train_files:
        for s in set_names:
            if s != "train_dev":
                for r in set_rows(pairs_dir, s, cfg["sets"]["train_subset_n"]):
                    print(r["file"])
        return
    (out / "clips").mkdir(parents=True, exist_ok=True)
    if not args.summary_only:
        loss_fn = MultiResSTFTL1(run_cfg["loss"]["n_ffts"], run_cfg["loss"]["hop_divisor"])
        for s in set_names:
            p = out / "cache" / f"{s}.pt"
            if not p.exists():
                t = time.time()
                rows = set_rows(pairs_dir, s, cfg["sets"]["train_subset_n"])
                build_cache(p, rows, pairs_dir, d["pairs_sr"], d["model_sr"], ev, loss_fn)
                print(
                    f"cache {s}: {len(rows)} clips, "
                    f"{len({r['song_id'] for r in rows})} songs, {time.time() - t:.0f} s",
                    flush=True,
                )
        jobs = [j for j in make_jobs(cfg, out) if not Path(j["csv"]).exists()]
        if args.only:
            keep = set(args.only.split(","))
            jobs = [j for j in jobs if j["name"] in keep]
        print(f"{len(jobs)} jobs on {cfg['workers']} workers", flush=True)
        t0 = time.time()
        ctx = mp.get_context("spawn")
        with ctx.Pool(cfg["workers"], maxtasksperchild=4) as pool:
            for name, dt in pool.imap_unordered(run_job, jobs, chunksize=1):
                print(f"  {name}: {dt:.0f} s (elapsed {time.time() - t0:.0f} s)", flush=True)
    summarize(cfg, out)


if __name__ == "__main__":
    main()
