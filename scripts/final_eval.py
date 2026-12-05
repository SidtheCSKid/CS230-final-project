"""Final eval: input, DSP, S1, S2, S2 resampled, S3 on the frozen test sets.

Config: configs/final_eval_s29.yaml. Run once, after the stage-3 checkpoint is chosen. Numbers only
(per_clip.csv, summary.csv).

    uv run python scripts/final_eval.py [--config configs/final_eval_s29.yaml] [--s3-ckpt PATH]
        [--only-renders] [--limit N]

Signal path per clip (pairs sets): x48 = resample(degraded, set rate → 48 kHz),
x16 = resample(x48 → 16 kHz) (the stage-3 loader's path). S1 and S2 see x16; S3 sees (x16, x48).
"S2 resampled" = S3's own sinc_up of the S2 output (bit-identical to stage-3 step 0). Clean
references: resampled to 16 kHz for LSD@16k, kept at 48 kHz (synth_jazz48 is natively 48 kHz)
for LSD/HF-LSD@48k. Outputs are cut to the input length; the model input is reflect-padded to the
model's length multiple (as in training eval).
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import pad_tail  # noqa: E402

from ume.data.pairs import load_pair, read_index  # noqa: E402
from ume.eval import baselines as B  # noqa: E402
from ume.eval.metrics import lsd, match_loudness  # noqa: E402
from ume.models.hifipp import HiFiPlusPlus  # noqa: E402
from ume.models.stage3 import Stage3Generator  # noqa: E402
from ume.utils.audio import resample  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
S48, S16, S44 = 48000, 16000, 44100


def fetch(uri: str, cache: Path) -> Path:
    if not uri.startswith("s3://"):
        return REPO / uri
    local = cache / uri.split("/runs/")[-1].replace("/", "__")
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["aws", "s3", "cp", uri, str(local), "--only-show-errors"], check=True)
    return local


def lsd_m(y, ref, sr, c, f_min=None) -> float:
    n = min(len(y), len(ref))  # resampling round trips can differ by a sample
    y, ref = y[:n], ref[:n]
    if c["match_loudness"]:
        y = match_loudness(y, ref, sr)
    return lsd(y, ref, sr, c["n_fft"], c["hop"], c["eps"], f_min=f_min)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/final_eval_s29.yaml")
    ap.add_argument("--s3-ckpt", help="override systems.s3.ckpt")
    ap.add_argument("--only-renders", action="store_true")
    ap.add_argument("--limit", type=int, help="first N clips per set (smoke test)")
    ap.add_argument("--s3-only", action="store_true",
                    help="score input + the s3* systems only (skip s1, s2, s2r, dsp)")
    a = ap.parse_args()
    c = yaml.safe_load((REPO / a.config).read_text())
    if a.s3_ckpt:
        c["systems"]["s3"]["ckpt"] = a.s3_ckpt
    dev = torch.device(c["device"])
    cache = REPO / "runs/eval_s29/_ckpt"
    body_cfg = yaml.safe_load((REPO / c["body_model_config"]).read_text())["model"]

    nets = {}
    for k in () if a.s3_only else ("s1", "s2"):
        m = HiFiPlusPlus(sr=S16, **body_cfg)
        m.load_state_dict(torch.load(fetch(c["systems"][k]["ckpt"], cache), map_location="cpu"))
        nets[k] = m.to(dev).eval()
    s3_keys = [k for k in c["systems"] if k.startswith("s3")]  # s3 (+ optional extra checkpoints)
    s3nets = {}
    for k in s3_keys:
        s3c = yaml.safe_load((REPO / c["systems"][k]["config"]).read_text())
        m = Stage3Generator(s3c["model"], s3c.get("head"), S16, S48)
        m.load_state_dict(torch.load(fetch(c["systems"][k]["ckpt"], cache), map_location="cpu"))
        s3nets[k] = m.to(dev).eval()
    s3 = s3nets["s3"]
    mult16 = s3.crop_multiple
    dsp_cfg = yaml.safe_load((REPO / c["dsp"]).read_text())
    ltas = np.load(REPO / dsp_cfg["eq"]["target_ltas"])

    @torch.no_grad()
    def outputs(x48: torch.Tensor) -> dict[str, tuple[np.ndarray, int]]:
        """x48 [1, T48] → {system: (mono output, rate)} for the model systems."""
        x16 = resample(x48, S48, S16)
        n16 = x16.shape[-1]
        n_pad = n16 + (-n16) % mult16
        a16 = pad_tail(x16, n_pad, c["pad_mode"])[None].to(dev)
        a48 = pad_tail(x48, 3 * n_pad, c["pad_mode"])[None].to(dev)
        out = {k: (nets[k](a16)[0, 0, :n16].cpu().numpy(), S16) for k in nets}
        if "s2" in nets:
            s2_16 = nets["s2"](a16)
            out["s2r"] = (s3.sinc_up(s2_16)[0, 0, : x48.shape[-1]].cpu().numpy(), S48)
        for k, net in s3nets.items():
            y48, _ = net(a16, a48)
            out[k] = (y48[0, 0, : x48.shape[-1]].cpu().numpy(), S48)
        return out

    def dsp48(x: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
        x44 = x if sr == S44 else resample(torch.from_numpy(x)[None], sr, S44)[0].numpy()
        return B.dsp_chain(x44, S44, dsp_cfg, ltas), S44

    def r(x: np.ndarray, sr: int, to: int) -> np.ndarray:
        return (
            x
            if sr == to
            else resample(torch.from_numpy(np.ascontiguousarray(x))[None], sr, to)[0].numpy()
        )

    out_root = REPO / c["out_dir"]
    summary = []
    if not a.only_renders:
        for name, ts in c["testsets"].items():
            if ts["kind"] != "pairs":
                continue
            rows = read_index(REPO / ts["dir"], ts["split"])[: a.limit]
            t0, recs = time.time(), []
            for i, row in enumerate(rows):
                deg, clean = load_pair(row, REPO / ts["dir"], ts["sr"])
                x48 = resample(torch.from_numpy(deg)[None], ts["sr"], S48)
                sysout = {"input": (deg, ts["sr"])}
                if not a.s3_only:
                    sysout["dsp"] = dsp48(deg, ts["sr"])
                sysout.update(outputs(x48))
                c16 = r(clean, ts["sr"], S16)
                c48 = clean if ts["sr"] == S48 else None
                for k, (y, sr) in sysout.items():
                    rec = {
                        "clip": i,
                        "song_id": row["song_id"],
                        "file": row["file"],
                        "system": k,
                        "lsd16": lsd_m(r(y, sr, S16), c16, S16, c),
                    }
                    if c48 is not None and (k in ("input", "dsp", "s2r") or k in s3nets):
                        y48 = r(y, sr, S48)
                        rec["lsd48"] = lsd_m(y48, c48, S48, c)
                        rec["hf48"] = lsd_m(y48, c48, S48, c, c["hf_min_hz"])
                    recs.append(rec)
                if i % 25 == 0:
                    print(f"{name}: {i + 1}/{len(rows)} ({time.time() - t0:.0f} s)", flush=True)
            d = out_root / name
            d.mkdir(parents=True, exist_ok=True)
            cols = ["clip", "song_id", "file", "system", "lsd16", "lsd48", "hf48"]
            with open(d / "per_clip.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=cols)
                w.writeheader()
                w.writerows(recs)
            for metric in ("lsd16", "lsd48", "hf48"):
                base = {
                    q["clip"]: q[metric] for q in recs if q["system"] == "input" and metric in q
                }
                for k in dict.fromkeys(q["system"] for q in recs):
                    v = [
                        (q[metric], base[q["clip"]])
                        for q in recs
                        if q["system"] == k and metric in q and q["clip"] in base
                    ]
                    if not v:
                        continue
                    y_, b_ = np.array(v).T
                    ok = np.isfinite(y_) & np.isfinite(b_)
                    summary.append(
                        {
                            "testset": name,
                            "system": k,
                            "metric": metric,
                            "n": int(ok.sum()),
                            "mean": round(float(y_[ok].mean()), 4),
                            "delta_vs_input": round(float((y_ - b_)[ok].mean()), 4),
                            "win_rate": round(float((y_ < b_)[ok].mean()), 3),
                        }
                    )
            print(f"{name}: {len(rows)} clips done in {time.time() - t0:.0f} s", flush=True)
        with open(out_root / "summary.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(summary[0]))
            w.writeheader()
            w.writerows(summary)
        (out_root / "summary.json").write_text(json.dumps({"config": c, "rows": summary}, indent=1))

    rd = REPO / c["render_dir"]
    for name, ts in c["renders"].items():
        rows = read_index(REPO / ts["dir"], ts["split"])[: a.limit]
        t0 = time.time()
        for row in rows:
            x, sr = sf.read(REPO / ts["dir"] / row["file"], dtype="float32")
            x48 = resample(torch.from_numpy(x)[None], sr, S48)
            o = {"input": (x48[0].numpy(), S48), **outputs(x48)}
            stem = Path(row["file"]).stem
            for k in ("input", "s1", "s2", *s3nets):
                y, ysr = o[k]
                f = rd / name / k / f"{stem}.flac"
                f.parent.mkdir(parents=True, exist_ok=True)
                sf.write(f, np.clip(y, -1, 1), ysr, subtype="PCM_24")
        print(f"renders {name}: {len(rows)} clips in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
