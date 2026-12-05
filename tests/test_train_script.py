"""End-to-end check of scripts/train.py on a tiny synthetic pair set (CPU, ~1-2 min).

All v2 options ON: extra loss terms, EMA, grad clip, cosine schedule, paired aug, train-subset
eval, best checkpoint; then a --max-hours 0 stop and a --resume to the end. A second run with
the options absent checks that none of the v2 files appear.
"""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
SR = 44100


def _make_data(root: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(0)
    pairs, real = root / "pairs", root / "real"
    rows = []
    for split, n_songs in (("train", 3), ("train_dev", 2)):
        for s in range(n_songs):
            clean = (0.1 * rng.standard_normal(SR)).astype(np.float32)  # 1 s clips
            cp = root / f"clean_{split}_{s}.flac"
            sf.write(cp, clean, SR, subtype="PCM_24")
            for k in range(2 if split == "train" else 1):
                f = f"{split}/song{s}/000_{k}.flac"
                (pairs / f).parent.mkdir(parents=True, exist_ok=True)
                deg = clean + 0.02 * rng.standard_normal(clean.shape).astype(np.float32)
                sf.write(pairs / f, deg, SR, subtype="PCM_16")
                rows.append({"split": split, "song_id": f"{split}{s}", "k": k, "file": f,
                             "clean_path": str(cp), "start": 0, "n": SR, "gain": 1.0})  # fmt: skip
    with open(pairs / "index.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (real / "dev").mkdir(parents=True)
    sf.write(real / "dev/r0.flac", (0.1 * rng.standard_normal(SR)).astype(np.float32), SR)
    with open(real / "index.csv", "w", newline="") as fh:
        fh.write("split,file\ndev,dev/r0.flac\n")
    return pairs, real


def _config(root: Path, pairs: Path, real: Path, v2: bool) -> Path:
    cfg = yaml.safe_load((REPO / "configs/train_v1.yaml").read_text())
    cfg["run_root"] = str(root / "runs")
    cfg["data"].update(pairs_dir=str(pairs), crop=8192, num_workers=0)
    cfg["model"].update(su_widths=[4, 8], su_depth=1, up_init_ch=16, wu_widths=[4, 8],
                        wu_depth=1, sm_widths=[4, 8], sm_depth=1)  # fmt: skip
    cfg["optim"].update(batch_size=2)
    cfg["train"].update(steps=6, max_hours=None, log_every=1, eval_every=3, ckpt_every=3,
                        device="cpu", amp=None)  # fmt: skip
    cfg["eval"].update(n_clips=None, batch_size=2, snapshot_pairs=1, real_dir=str(real),
                       real_snapshots=1)  # fmt: skip
    if v2:
        cfg["data"]["aug"] = {"gain_db": [-3.0, 3.0], "flip_p": 0.5}
        cfg["loss"].update(w_lin=1.0, w_log=0.5, w_sc=0.5, w_mel=0.1)
        cfg["optim"].update(schedule="cosine", warmup_steps=2, min_lr_ratio=0.1, grad_clip=0.5,
                            ema_decay=0.5)  # fmt: skip
        cfg["eval"]["train_n_clips"] = 2
    p = root / f"cfg_{int(v2)}.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def _train(*args: str) -> str:
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"), OMP_NUM_THREADS="2")
    r = subprocess.run([sys.executable, str(REPO / "scripts/train.py"), *args], cwd=REPO,
                       env=env, capture_output=True, text=True, timeout=600)  # fmt: skip
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def _csv(p: Path) -> list[dict]:
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def test_train_v2_options_and_resume(tmp_path):
    pairs, real = _make_data(tmp_path)
    cfg = _config(tmp_path, pairs, real, v2=True)
    _train("--config", str(cfg), "--name", "on", "--max-hours", "0")  # stops after step 1
    run = tmp_path / "runs/on"
    assert torch.load(run / "ckpt/last.pt")["step"] == 1
    _train("--config", str(cfg), "--resume", "on", "--max-hours", "1")
    ck = torch.load(run / "ckpt/last.pt")
    assert ck["step"] == 6 and "ema" in ck
    assert (run / "model.pt").exists() and (run / "model_ema.pt").exists()
    for f in ("eval", "eval_ema", "eval_train", "eval_train_ema"):
        rows = _csv(run / f"{f}.csv")
        assert [int(r["step"]) for r in rows] == [0, 1, 3, 6], f
        assert list(rows[0]) == ["step", "loss_full", "lsd_output", "lsd_input", "win_rate",
                                 "n_clips"]  # fmt: skip
    assert int(_csv(run / "eval_train.csv")[0]["n_clips"]) == 2
    for s in (1, 3, 6):
        assert (run / f"ckpt/step_{s:06d}.pt").exists()
        assert (run / f"ckpt/step_{s:06d}_ema.pt").exists()
    terms = _csv(run / "loss_terms.csv")
    assert len(terms) == 6 and terms[0]["loss_mert"] == ""
    t = terms[-1]
    total = float(t["loss_stft"]) + 0.5 * float(t["loss_log"]) + 0.5 * float(t["loss_sc"]) \
        + 0.1 * float(t["loss_mel"])  # fmt: skip
    assert abs(total - float(t["loss_total"])) < 1e-5
    best = json.loads((run / "best.json").read_text())
    ema_lsd = {int(r["step"]): float(r["lsd_output"]) for r in _csv(run / "eval_ema.csv")}
    assert best["weights"] == "ema" and best["step"] in ema_lsd  # csv has 4 decimals
    assert abs(ema_lsd[best["step"]] - best["lsd_output"]) < 6e-5
    assert ema_lsd[best["step"]] <= min(ema_lsd.values()) + 1e-4
    sd = torch.load(run / "ckpt/best.pt")
    if best["step"] == 6:
        assert all(torch.equal(sd[k], v) for k, v in ck["ema"].items())
    lrs = [float(r["lr"]) for r in _csv(run / "loss.csv")]
    assert abs(lrs[0] - 2e-4) < 1e-9 and abs(lrs[-1] - 2e-5) < 1e-9  # warmup 2, floor 0.1


def test_train_v1_config_writes_no_v2_files(tmp_path):
    pairs, real = _make_data(tmp_path)
    cfg = _config(tmp_path, pairs, real, v2=False)
    _train("--config", str(cfg), "--name", "off")
    run = tmp_path / "runs/off"
    for f in ("eval_ema.csv", "eval_train.csv", "loss_terms.csv", "metrics_ema.csv",
              "model_ema.pt", "ckpt/step_000003_ema.pt", "gan_terms.csv"):  # fmt: skip
        assert not (run / f).exists(), f
    assert not {"ema", "disc", "d_opt", "d_sched"} & set(torch.load(run / "ckpt/last.pt"))
    assert (run / "best.json").exists() and (run / "model.pt").exists()
    lrs = [float(r["lr"]) for r in _csv(run / "loss.csv")]
    assert all(abs(lr - 2e-4) < 1e-12 for lr in lrs)  # StepLR: no decay before step 200


def test_micro_batches_match_full_batch(tmp_path):
    """optim.micro_batches 2 = same update as one batch (linear loss, no batch-dependent layers)."""
    pairs, real = _make_data(tmp_path)
    sds = []
    for nmb in (1, 2):
        cfg = yaml.safe_load(_config(tmp_path, pairs, real, v2=False).read_text())
        cfg["optim"]["micro_batches"] = nmb
        cfg["train"].update(steps=2, eval_every=100, ckpt_every=100)
        p = tmp_path / f"cfg_mb{nmb}.yaml"
        p.write_text(yaml.safe_dump(cfg))
        _train("--config", str(p), "--name", f"mb{nmb}")
        sds.append(torch.load(tmp_path / f"runs/mb{nmb}/model.pt"))
    for k in sds[0]:
        assert torch.allclose(sds[0][k], sds[1][k], atol=1e-6, rtol=1e-4), k


def test_init_from_loads_weights(tmp_path):
    """train.init_from: the new run's step-0 eval equals the source checkpoint's eval."""
    pairs, real = _make_data(tmp_path)
    cfg = yaml.safe_load(_config(tmp_path, pairs, real, v2=False).read_text())
    cfg["train"].update(steps=2, eval_every=2, ckpt_every=2)
    p = tmp_path / "cfg_src.yaml"
    p.write_text(yaml.safe_dump(cfg))
    _train("--config", str(p), "--name", "src")
    cfg["train"]["init_from"] = {"model": str(tmp_path / "runs/src/ckpt/step_000002.pt")}
    p2 = tmp_path / "cfg_dst.yaml"
    p2.write_text(yaml.safe_dump(cfg))
    _train("--config", str(p2), "--name", "dst")
    src = {int(r["step"]): r for r in _csv(tmp_path / "runs/src/eval.csv")}
    dst = {int(r["step"]): r for r in _csv(tmp_path / "runs/dst/eval.csv")}
    assert dst[0]["lsd_output"] == src[2]["lsd_output"]
    assert dst[0]["loss_full"] == src[2]["loss_full"]


MERT_DIR = REPO / "data/pretrained/mert_v1_95m"


def _src_run(tmp_path):
    pairs, real = _make_data(tmp_path)
    cfg = yaml.safe_load(_config(tmp_path, pairs, real, v2=False).read_text())
    cfg["optim"]["ema_decay"] = 0.5
    cfg["train"].update(steps=2, eval_every=2, ckpt_every=2)
    p = tmp_path / "cfg_src.yaml"
    p.write_text(yaml.safe_dump(cfg))
    _train("--config", str(p), "--name", "src")
    ck = tmp_path / "runs/src/ckpt"
    cfg["train"]["init_from"] = {
        "model": str(ck / "step_000002.pt"), "ema": str(ck / "step_000002_ema.pt"), "strict": False
    }  # fmt: skip
    return cfg


def _run_dst(tmp_path, cfg: dict, name: str, **model_kw) -> Path:
    cfg = yaml.safe_load(yaml.safe_dump(cfg))
    cfg["model"].update(model_kw)
    cfg["optim"].update(warmup_steps=3)  # schedule step + warmup (round 4)
    cfg["train"].update(steps=3, eval_every=3, ckpt_every=3)
    p = tmp_path / f"cfg_{name}.yaml"
    p.write_text(yaml.safe_dump(cfg))
    _train("--config", str(p), "--name", name)
    return tmp_path / "runs" / name


@pytest.mark.parametrize("variant", ["gru", "mert"])
def test_init_from_strict_false_new_module_is_exact(tmp_path, variant):
    """Warm start into a round-4 model: step-0 eval (raw and EMA) = source checkpoint's eval;
    schedule step with warmup_steps 3: lr ramps 1/3, 2/3, 3/3 (loss.csv logs the next step's)."""
    if variant == "mert" and not (MERT_DIR / "pytorch_model.bin").exists():
        pytest.skip("MERT weights not downloaded")
    cfg = _src_run(tmp_path)
    kw = {"sm_temporal": "gru"} if variant == "gru" else \
        {"mert_cond": {"dir": str(MERT_DIR), "layers": "all"}}  # fmt: skip
    run = _run_dst(tmp_path, cfg, variant, **kw)
    for f in ("eval", "eval_ema"):
        src = {int(r["step"]): r for r in _csv(tmp_path / f"runs/src/{f}.csv")}
        dst = {int(r["step"]): r for r in _csv(run / f"{f}.csv")}
        assert dst[0]["lsd_output"] == src[2]["lsd_output"], f
        assert dst[0]["loss_full"] == src[2]["loss_full"], f
    lrs = [float(r["lr"]) for r in _csv(run / "loss.csv")]
    want = [2 / 3, 1.0, 1.0]  # loss.csv lr has 4 significant digits
    assert all(abs(v / 2e-4 - w) < 1e-3 for v, w in zip(lrs, want, strict=True)), lrs
    sd = torch.load(run / "model.pt")
    assert not any(k.startswith("mert_cond._") or ".mert." in k for k in sd)
    assert sum(v.numel() for v in sd.values()) < 2e6  # no frozen MERT (~94M) in checkpoints
    if variant == "mert":
        hist = json.loads((run / "mert_cond_layers.json").read_text())
        assert [h["step"] for h in hist] == [0, 3]
        assert len(hist[0]["raw"]) == 13 and len(hist[0]["ema"]) == 13


def test_init_from_strict_false_rejects_unexpected_keys(tmp_path):
    """A checkpoint WITH round-4 keys into a model without them: unexpected keys → fail."""
    cfg = _src_run(tmp_path)
    run = _run_dst(tmp_path, cfg, "gru", sm_temporal="gru")
    cfg["train"]["init_from"] = {"model": str(run / "model.pt"), "strict": False}
    cfg["optim"]["ema_decay"] = None
    p = tmp_path / "cfg_back.yaml"
    p.write_text(yaml.safe_dump(cfg))
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"), OMP_NUM_THREADS="2")
    r = subprocess.run([sys.executable, str(REPO / "scripts/train.py"), "--config", str(p),
                        "--name", "back"], cwd=REPO, env=env, capture_output=True, text=True,
                       timeout=600)  # fmt: skip
    assert r.returncode != 0 and "unexpected" in r.stderr
