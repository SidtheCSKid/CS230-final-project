"""Render every listening-test system on the picked chunks, then cut the 6 s stimuli.

Config: configs/listening_test_v1.yaml (hand-picked chunks; render + stimuli
blocks). Signal path for the model systems is the final eval's (scripts/final_eval.py):
x48 = the 48 kHz input chunk, x16 = resample(x48 → 16 kHz); S1 and S2 see x16; S3 sees (x16, x48).
S2r = S3's sinc_up of S2; S1 is brought to 48 kHz the same way. DSP = dsp_v1 at 44.1 kHz.
External systems (BandLab, SonicMaster) are read from runs/baselines/<system>/<testset>/<file>.

Steps:
  1. full10/<system>/<stem>.flac   whole 10 s chunk per system, 48 kHz
  2. stimuli/<system>/<id>.wav     the 6 s window, loudness-normalized, faded; stimuli/manifest.json

    uv run python scripts/render_listening_test.py [--config configs/listening_test_v1.yaml]
        [--skip-models]   (only cut stimuli from what is already rendered / available)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from final_eval import fetch  # noqa: E402
from train import pad_tail  # noqa: E402

from ume.eval import baselines as B  # noqa: E402
from ume.eval.metrics import lufs  # noqa: E402
from ume.models.hifipp import HiFiPlusPlus  # noqa: E402
from ume.models.stage3 import Stage3Generator  # noqa: E402
from ume.utils.audio import resample  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
S48, S16, S44 = 48000, 16000, 44100
MODEL_SYSTEMS = ("input", "s1", "s2r", "s3", "dsp")


def pick_id(p: dict) -> str:
    return f"{Path(p['file']).stem}_o{int(round(p['offset_s'] * 10)):03d}"


def render_models(c: dict, picks: list[dict], sets: dict, full: Path) -> None:
    r = c["render"]
    dev = torch.device(r["device"])
    cache = REPO / "runs/eval_s29/_ckpt"
    body_cfg = yaml.safe_load((REPO / r["body_model_config"]).read_text())["model"]
    nets = {}
    for k in ("s1", "s2"):
        m = HiFiPlusPlus(sr=S16, **body_cfg)
        m.load_state_dict(torch.load(fetch(r["ckpts"][k], cache), map_location="cpu"))
        nets[k] = m.to(dev).eval()
    s3c = yaml.safe_load((REPO / r["s3_config"]).read_text())
    s3 = Stage3Generator(s3c["model"], s3c.get("head"), S16, S48)
    s3.load_state_dict(torch.load(fetch(r["ckpts"]["s3"], cache), map_location="cpu"))
    s3 = s3.to(dev).eval()
    dsp_cfg = yaml.safe_load((REPO / r["dsp"]).read_text())
    ltas = np.load(REPO / dsp_cfg["eq"]["target_ltas"])

    for p in picks:
        x, sr = sf.read(REPO / sets[p["testset"]]["dir"] / p["file"], dtype="float32")
        assert sr == S48, (p, sr)
        x48 = torch.from_numpy(x)[None]
        with torch.no_grad():
            x16 = resample(x48, S48, S16)
            n16 = x16.shape[-1]
            n_pad = n16 + (-n16) % s3.crop_multiple
            a16 = pad_tail(x16, n_pad, r["pad_mode"])[None].to(dev)
            a48 = pad_tail(x48, 3 * n_pad, r["pad_mode"])[None].to(dev)
            n48 = x48.shape[-1]
            out = {"input": x}
            out["s1"] = s3.sinc_up(nets["s1"](a16))[0, 0, :n48].cpu().numpy()
            out["s2r"] = s3.sinc_up(nets["s2"](a16))[0, 0, :n48].cpu().numpy()
            out["s3"] = s3(a16, a48)[0][0, 0, :n48].cpu().numpy()
        x44 = resample(x48, S48, S44)[0].numpy()
        d44 = B.dsp_chain(x44, S44, dsp_cfg, ltas)
        out["dsp"] = resample(torch.from_numpy(np.ascontiguousarray(d44, dtype=np.float32))[None],
                              S44, S48)[0, :n48].numpy()  # fmt: skip
        stem = Path(p["file"]).stem
        for k, y in out.items():
            f = full / k / f"{stem}.flac"
            f.parent.mkdir(parents=True, exist_ok=True)
            sf.write(f, np.clip(y, -1, 1), S48, subtype="PCM_24")
        print(f"rendered {stem}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/listening_test_v1.yaml")
    ap.add_argument("--skip-models", action="store_true")
    a = ap.parse_args()
    c = yaml.safe_load((REPO / a.config).read_text())
    sets = yaml.safe_load((REPO / "configs/testsets.yaml").read_text())["testsets"]
    picks = c["picks"]
    root = REPO / c["render"]["out_dir"]
    full = root / "full10"
    if not a.skip_models:
        render_models(c, picks, sets, full)
    # external systems: copy their 10 s chunk into full10/ so every system has the same layout
    for name, base in c["render"]["external"].items():
        for p in picks:
            src = REPO / base / p["testset"] / p["file"]
            if not src.exists():
                print(f"missing {name}: {src.relative_to(REPO)}")
                continue
            y, sr = sf.read(src, dtype="float32")
            assert sr == S48, (src, sr)
            dst = full / name / f"{Path(p['file']).stem}.flac"
            dst.parent.mkdir(parents=True, exist_ok=True)
            sf.write(dst, y, S48, subtype="PCM_24")

    st = c["stimuli"]
    assert st["sr"] == S48
    n = int(round(c["clip_s"] * S48))
    nf = int(st["fade_ms"] * S48 / 1000)
    fade = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, nf))
    systems = sorted(d.name for d in full.iterdir() if d.is_dir())
    manifest = {"clip_s": c["clip_s"], "sr": S48, "target_lufs": st["target_lufs"],
                "systems": systems, "stimuli": []}  # fmt: skip
    for p in picks:
        stem, pid = Path(p["file"]).stem, pick_id(p)
        s0 = int(round(p["offset_s"] * S48))
        entry = {"id": pid, "role": p["role"], "source": p["source"], "testset": p["testset"],
                 "file": p["file"], "offset_s": p["offset_s"], "files": {}, "peak": {}}  # fmt: skip
        for k in systems:
            f = full / k / f"{stem}.flac"
            if not f.exists():
                continue
            y, sr = sf.read(f, dtype="float32")
            assert sr == S48
            y = y[s0 : s0 + n].copy()
            assert len(y) == n, (f, len(y))
            y *= 10 ** ((st["target_lufs"] - lufs(y, S48)) / 20)
            y[:nf] *= fade
            y[-nf:] *= fade[::-1]
            peak = float(np.abs(y).max())
            out = root / "stimuli" / k / f"{pid}.wav"
            out.parent.mkdir(parents=True, exist_ok=True)
            sf.write(out, y, S48, subtype=st["subtype"])
            entry["files"][k] = str(out.relative_to(root))
            entry["peak"][k] = round(peak, 3)
        manifest["stimuli"].append(entry)
    (root / "stimuli" / "manifest.json").write_text(json.dumps(manifest, indent=1))
    clipped = [(e["id"], k, v) for e in manifest["stimuli"] for k, v in e["peak"].items() if v > 1]
    print(f"{len(picks)} stimuli × systems {systems}; peaks > 1.0: {clipped or 'none'}")


if __name__ == "__main__":
    main()
