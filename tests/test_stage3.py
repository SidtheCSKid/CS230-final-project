"""Stage-3 generator (option A): step 0 = body output resampled to 48 kHz, exactly."""

import torch

from ume.models.stage3 import Stage3Generator
from ume.utils.audio import resample

SMALL = dict(
    su_widths=[4, 8],
    su_depth=1,
    up_init_ch=32,
    wu_widths=[4, 8],
    wu_depth=1,
    sm_widths=[4, 8],
    sm_depth=1,
)
HEAD = dict(widths=[8, 8, 16], depth=1, out_feat=16)


def _model():
    torch.manual_seed(0)
    return Stage3Generator(SMALL, HEAD).eval()


def test_step0_equals_resampled_body():
    m = _model()
    t = m.crop_multiple
    x48 = torch.randn(2, 1, 3 * t) * 0.1
    x16 = resample(x48, 48000, 16000)
    with torch.no_grad():
        y48, y16 = m(x16, x48)
        ref = m.sinc_up(m.body(x16))  # the "S2 resampled" baseline is defined by this path
    assert y48.shape == (2, 1, 3 * t)
    assert torch.equal(y48, ref)
    assert (ref - resample(m.body(x16), 16000, 48000)).abs().max() < 1e-5
    assert torch.equal(y16, m.body(x16))


def test_head_and_x48_paths_get_gradient_after_one_step():
    m = _model().train()
    t = m.crop_multiple
    x48 = torch.randn(2, 1, 3 * t) * 0.1
    x16 = resample(x48, 48000, 16000)
    opt = torch.optim.SGD(m.parameters(), lr=1e-2)
    for _ in range(2):
        opt.zero_grad()
        y48, _ = m(x16, x48)
        (y48 - x48).pow(2).mean().backward()
        opt.step()
    assert m.head.out.weight.abs().sum() > 0
    assert m.head.x48_add.weight.grad.abs().sum() > 0
    assert m.head.x48_poly.weight.grad.abs().sum() > 0


def test_body_loads_s2_style_state_dict():
    m = _model()
    from ume.models.hifipp import HiFiPlusPlus

    torch.manual_seed(1)
    other = HiFiPlusPlus(sr=16000, **SMALL)
    m.body.load_state_dict(other.state_dict())
    assert torch.equal(
        m.body.post.parametrizations.weight.original1, other.post.parametrizations.weight.original1
    )


def test_train_s3_end_to_end(tmp_path):
    """scripts/train.py → train_s3 on tiny synthetic 48 kHz pairs (CPU): step-0 eval of the
    trained-from-init generator equals the init body resampled; D-only, balance check, EMA,
    --max-hours stop + --resume to the end."""
    import csv
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    import numpy as np
    import soundfile as sf
    import yaml

    from ume.models.hifipp import HiFiPlusPlus

    repo = Path(__file__).resolve().parents[1]
    sr = 48000
    rng = np.random.default_rng(0)
    pairs, real = tmp_path / "pairs", tmp_path / "real"
    rows = []
    for split, n in (("train", 2), ("train_dev", 2)):
        for s in range(n):
            clean = (0.1 * rng.standard_normal(sr)).astype(np.float32)
            cp = tmp_path / f"clean_{split}_{s}.flac"
            sf.write(cp, clean, sr, subtype="PCM_24")
            f = f"{split}/song{s}/000_0.flac"
            (pairs / f).parent.mkdir(parents=True, exist_ok=True)
            sf.write(
                pairs / f,
                clean + 0.02 * rng.standard_normal(sr).astype(np.float32),
                sr,
                subtype="PCM_16",
            )
            rows.append(
                {
                    "split": split,
                    "song_id": f"{split}{s}",
                    "k": 0,
                    "file": f,
                    "clean_path": str(cp),
                    "start": 0,
                    "n": sr,
                    "gain": 1.0,
                }
            )
    with open(pairs / "index.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (real / "dev").mkdir(parents=True)
    sf.write(real / "dev/r0.flac", (0.1 * rng.standard_normal(sr)).astype(np.float32), sr)
    (real / "index.csv").write_text("split,file\ndev,dev/r0.flac\n")

    torch.manual_seed(3)
    body = HiFiPlusPlus(sr=16000, **SMALL)
    torch.save(body.state_dict(), tmp_path / "body.pt")
    cfg = yaml.safe_load((repo / "configs/train_v4_s3_jazz.yaml").read_text())
    cfg["run_root"] = str(tmp_path / "runs")
    cfg["data"].update(pairs_dir=str(pairs), crop=3 * 8192, num_workers=0)
    cfg["model"] = dict(SMALL)
    cfg["head"] = dict(HEAD)
    cfg["loss"]["n_ffts"] = [512, 1024]
    cfg["gan"].update(n_ffts=[1024, 512], hops=[256, 128], filters=4, d_only_steps=2)
    cfg["optim"].update(batch_size=4, micro_batches=2, ema_decay=0.5, warmup_steps=2)
    cfg["train"].update(
        steps=6,
        log_every=1,
        eval_every=3,
        ckpt_every=3,
        device="cpu",
        amp=None,
        init_from={"model": str(tmp_path / "body.pt")},
    )
    cfg["eval"].update(
        raw_train=True,
        batch_size=2,
        snapshot_pairs=1,
        real_dir=str(real),
        real_snapshots=1,
        train_n_clips=1,
    )
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    env = dict(os.environ, PYTHONPATH=str(repo / "src"), OMP_NUM_THREADS="2")

    def train(*a, extra_env=None):
        r = subprocess.run(
            [sys.executable, str(repo / "scripts/train.py"), *a],
            cwd=repo,
            env=dict(env, **(extra_env or {})),
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert r.returncode == 0, r.stdout + r.stderr
        return r.stdout

    train("--config", str(p), "--name", "s3t", "--steps", "4", extra_env={"UME_FAKE_OOM_ONCE": "1"})
    out = tmp_path / "runs/s3t"
    assert yaml.safe_load((out / "config.yaml").read_text())["optim"]["micro_batches"] == 4
    ev = list(csv.DictReader(open(out / "eval_ema.csv")))
    assert [r["step"] for r in ev] == ["0", "3", "4"]
    bal = json.loads((out / "balance.json").read_text())
    assert bal["step"] == 3 and bal["grad_norm"]["adv_g"] > 0
    gt = list(csv.DictReader(open(out / "gan_terms.csv")))
    assert [r["g_update"] for r in gt[:3]] == ["0", "0", "1"]
    # step 0: EMA (init = same body) output equals body → sinc_up, so raw and EMA scores agree
    raw0 = list(csv.DictReader(open(out / "eval.csv")))[0]
    assert raw0["lsd_output"] == ev[0]["lsd_output"]
    assert float(ev[0]["hf_lsd_output"]) > 0
    # resume to 6
    train("--config", str(p), "--resume", "s3t", "--steps", "6")
    ev = list(csv.DictReader(open(out / "eval_ema.csv")))
    assert [r["step"] for r in ev][-1] == "6"
    assert (out / "model.pt").exists() and (out / "ckpt/step_000006_ema.pt").exists()
    assert (out / "audio/000006/real0_output_ema.wav").exists()
    assert [r["step"] for r in csv.DictReader(open(out / "eval_train.csv"))][-1] == "6"
