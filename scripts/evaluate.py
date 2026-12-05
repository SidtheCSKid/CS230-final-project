"""Score system outputs on the eval test sets (settings in configs/eval_v1.yaml).

Per clip: full-reference LSD, HF-LSD, SI-SDR (synthetic sets) and reference-free bandwidth (all
sets). Per system: mean, Δ vs the input system with a bootstrap CI, and win-rate (share of clips
where the system beats the input), overall and split by degradation tag (synthetic sets).
Model-based metrics (ViSQOL, Audiobox PQ, KAD, Beat F) are not in this script yet.

    uv run python scripts/evaluate.py [--systems identity dsp clean] [--testsets synth_jazz48]

Writes runs/eval/<system>/<testset>/per_clip.csv and runs/eval/summary.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml
from tqdm import tqdm

from ume.data.pairs import load_pair, read_index
from ume.eval import metrics as M

REPO = Path(__file__).resolve().parents[1]
# metric -> +1 if higher is better, -1 if lower is better
DIRECTION = {"lsd": -1, "hf_lsd": -1, "si_sdr": 1, "bandwidth_hz": 1, "eff_bandwidth_hz": 1}


def tags(p: dict) -> dict:
    """Degradation tags for one synthetic pair, from its deg_v1 params."""
    room, mic, dsp, codec = p.get("room"), p.get("mic") or {}, p.get("dsp") or {}, p.get("codec")
    rt = room["rt60_mid"] if room else None
    kind = (codec or {}).get("kind") or "lossless"
    kbps = (codec or {}).get("kbps")
    return {
        "room": "none" if rt is None else ("rt60<0.5" if rt < 0.5 else
                                           "rt60 0.5-0.8" if rt < 0.8 else "rt60>=0.8"),
        "codec": kind if kind != "aac" else ("aac<64k" if kbps < 64 else
                                             "aac 64-127k" if kbps < 128 else "aac>=128k"),
        "bandlimit": "yes" if mic.get("lowpass_hz") else "no",
        "mic_clip": "yes" if mic.get("clip") else "no",
        "phone_ns": "yes" if dsp.get("denoise_db") else "no",
        "limiter": "yes" if p.get("dyn") else "no",
    }  # fmt: skip


def score(item: dict, ts: dict, system: str, cfg: dict) -> dict:
    os.chdir(REPO)
    sr, nf, hop = ts.get("sr", cfg["sr"]), cfg["stft"]["n_fft"], cfg["stft"]["hop"]
    y, file_sr = sf.read(REPO / cfg["runs_root"] / system / item["testset"] / item["file"],
                         dtype="float32")  # fmt: skip
    if file_sr != sr:
        raise ValueError(f"{item['file']}: {file_sr} Hz, expected {sr}")
    row = {"file": item["file"], **item.get("tags", {})}
    row["bandwidth_hz"] = M.bandwidth_hz(y, sr, nf, hop, cfg["bandwidth"]["energy_fraction"])
    eb = cfg["effective_bandwidth"]
    row["eff_bandwidth_hz"] = M.effective_bandwidth_hz(y, sr, nf, hop, eb["drop_db"],
                                                       tuple(eb["ref_band_hz"]),
                                                       eb["smooth_octaves"])  # fmt: skip
    if ts["kind"] == "pairs":
        x, ref = load_pair(item["row"], REPO / ts["dir"], sr)
        if cfg["match_loudness"]:
            y = M.match_loudness(y, ref, sr)
        row["lsd"] = M.lsd(y, ref, sr, nf, hop, cfg["lsd"]["eps"])
        row["hf_lsd"], row["cutoff_hz"] = M.hf_lsd(
            y, ref, x, sr, nf, hop, cfg["hf_lsd"], cfg["lsd"]["eps"],
            known_lowpass_hz=item.get("lowpass_hz"))
        row["si_sdr"] = M.si_sdr(y, ref)
    return row


def items_for(name: str, ts: dict) -> list[dict]:
    d = REPO / ts["dir"]
    if ts["kind"] == "pairs":
        params = {}
        with open(d / "params.jsonl") as fh:
            for line in fh:
                r = json.loads(line)
                params[r["file"]] = r["params"]
        return [{"file": r["file"], "row": r, "testset": name, "tags": tags(params[r["file"]]),
                 "lowpass_hz": (params[r["file"]].get("mic") or {}).get("lowpass_hz")}
                for r in read_index(d, ts["split"])]  # fmt: skip
    with open(d / "index.csv", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == ts["split"]]
    return [{"file": r["file"], "testset": name} for r in rows]


def bootstrap_ci(d: np.ndarray, n: int, seed: int, ci: float) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(d, size=(n, len(d)), replace=True).mean(axis=1)
    a = (1 - ci) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def summarize(per: dict, base: str, cfg: dict) -> list[dict]:
    out = []
    bs = cfg["bootstrap"]
    for (system, ts), rows in per.items():
        ref = {r["file"]: r for r in per.get((base, ts), [])}
        tag_keys = [k for k in ("room", "codec", "bandlimit", "mic_clip", "phone_ns", "limiter")
                    if rows and k in rows[0]]  # fmt: skip
        groups = [("all", "all")] + [(k, v) for k in tag_keys
                                     for v in sorted({r[k] for r in rows})]  # fmt: skip
        for metric, sign in DIRECTION.items():
            for gk, gv in groups:
                sel = [r for r in rows if (gk == "all" or r[gk] == gv)
                       and np.isfinite(float(r.get(metric, np.nan)))]  # fmt: skip
                if not sel:
                    continue
                vals = np.array([float(r[metric]) for r in sel])
                rec = {"system": system, "testset": ts, "metric": metric, "group": gk,
                       "value": gv, "n": len(sel), "mean": float(vals.mean()),
                       "median": float(np.median(vals))}  # fmt: skip
                pairs = [(float(r[metric]), float(ref[r["file"]][metric])) for r in sel
                         if r["file"] in ref and np.isfinite(float(ref[r["file"]][metric]))]
                if system != base and pairs:
                    d = sign * np.array([a - b for a, b in pairs])  # positive = better than input
                    lo, hi = bootstrap_ci(d, bs["n"], bs["seed"], bs["ci"])
                    rec |= {"delta_mean": float(d.mean()), "delta_ci_lo": lo, "delta_ci_hi": hi,
                            "win_rate": float(np.mean(d > 0))}  # fmt: skip
                out.append(rec)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/eval_v1.yaml")
    ap.add_argument("--systems", nargs="*", default=None)
    ap.add_argument("--testsets", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    cfg = yaml.safe_load((REPO / args.config).read_text())
    tcfg = yaml.safe_load((REPO / cfg["testsets_config"]).read_text())
    runs = REPO / cfg["runs_root"]
    systems = args.systems or sorted(p.name for p in runs.iterdir() if p.is_dir())
    base = cfg["input_system"]
    if base not in systems:
        systems.insert(0, base)

    per: dict[tuple[str, str], list[dict]] = {}
    for name in args.testsets or list(tcfg["testsets"]):
        ts = tcfg["testsets"][name]
        items = items_for(name, ts)
        for system in systems:
            if not (runs / system / name).exists():
                continue
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(score, it, ts, system, cfg) for it in items]
                rows = [f.result() for f in tqdm(futs, desc=f"{system}/{name}")]
            per[(system, name)] = rows
            out = REPO / cfg["out_root"] / system / name
            out.mkdir(parents=True, exist_ok=True)
            with open(out / "per_clip.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)

    summary = summarize(per, base, cfg)
    cols = ["system", "testset", "metric", "group", "value", "n", "mean", "median",
            "delta_mean", "delta_ci_lo", "delta_ci_hi", "win_rate"]  # fmt: skip
    with open(REPO / cfg["out_root"] / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(summary)
    for r in summary:
        if r["group"] == "all":
            extra = ""
            if "delta_mean" in r:
                ci = f"[{r['delta_ci_lo']:+.3f}, {r['delta_ci_hi']:+.3f}]"
                extra = f"  Δ {r['delta_mean']:+.3f} {ci}  win {r['win_rate']:.0%}"
            print(f"{r['system']:9s} {r['testset']:15s} {r['metric']:13s} n={r['n']:4d} "
                  f"mean {r['mean']:9.3f}{extra}")


if __name__ == "__main__":
    main()
