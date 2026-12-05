"""Stage 2: MS-STFT discriminator shapes, LS-GAN / feature-matching math, and a tiny CPU
train run with `gan` on (micro-batches, D-only warm-up step, stop + resume restoring D)."""

import torch
import yaml
from test_train_script import _config, _csv, _make_data, _train

from ume.losses.gan import feature_matching, lsgan_d, lsgan_g
from ume.models.hifipp import HiFiPlusPlus
from ume.models.msstftd import MultiScaleSTFTDiscriminator

N_FFTS = [2048, 1024, 512, 256, 128]


def test_msstftd_shapes_65536():
    torch.manual_seed(0)
    d = MultiScaleSTFTDiscriminator(32, N_FFTS)
    assert sum(p.numel() for p in d.parameters()) == 472330
    x = torch.randn(2, 1, 65536)
    logits, fmaps = d(x)
    assert len(logits) == len(fmaps) == 5
    for n, lg, fm in zip(N_FFTS, logits, fmaps, strict=True):
        frames, bins = (65536 - n) // (n // 4) + 1, n // 2 + 1
        assert len(fm) == 5
        assert fm[0].shape == (2, 32, frames, bins)  # time × freq, full resolution
        bins_out = bins
        for _ in range(3):  # three stride-(1, 2) convs over frequency
            bins_out = (bins_out - 1) // 2 + 1
        assert fm[-1].shape == (2, 32, frames, bins_out)
        assert lg.shape == (2, 1, frames, bins_out)
    with torch.autocast("cpu", dtype=torch.bfloat16):  # STFT runs in fp32 inside
        logits_bf, _ = d(x)
    assert logits_bf[0].dtype == torch.bfloat16
    assert torch.allclose(logits_bf[0].float(), logits[0], atol=0.05, rtol=0.05)


def test_msstftd_spec_matches_torchaudio_normalized():
    """The STFT front end = torchaudio Spectrogram(normalized=True, center=False, power=None),
    which is what EnCodec's DiscriminatorSTFT uses."""
    import torchaudio

    d = MultiScaleSTFTDiscriminator(4, [256]).discriminators[0]
    x = torch.randn(1, 1, 4096)
    ref = torchaudio.transforms.Spectrogram(n_fft=256, hop_length=64, win_length=256,
                                            window_fn=torch.hann_window, normalized=True,
                                            center=False, power=None)(x)  # fmt: skip
    ref = torch.cat([ref.real, ref.imag], dim=1).transpose(2, 3)
    assert torch.allclose(d.spec(x), ref, atol=1e-6)


def test_lsgan_and_fm_math():
    real = [torch.tensor([[1.0, 0.0]]), torch.tensor([[2.0]])]
    fake = [torch.tensor([[0.5, -1.0]]), torch.tensor([[1.0]])]
    # generator: mean((D(ŷ)-1)²) per disc = (0.25 + 4)/2 = 2.125 and 0 → mean 1.0625, sum 2.125
    assert torch.isclose(lsgan_g(fake), torch.tensor(1.0625))
    assert torch.isclose(lsgan_g(fake, "sum"), torch.tensor(2.125))
    r, f = lsgan_d(real, fake)
    # real: ((0 + 1)/2, 1) → mean 0.75; fake: ((0.25 + 1)/2, 1) → mean 0.8125
    assert torch.isclose(r, torch.tensor(0.75)) and torch.isclose(f, torch.tensor(0.8125))
    fr = [[torch.ones(2, 3), torch.full((4,), 2.0)], [torch.zeros(5)]]
    ff = [[torch.zeros(2, 3), torch.full((4,), 1.0)], [torch.full((5,), 3.0)]]
    # disc 0: layers 1 and 1 → 1; disc 1: 3 → mean over discs 2, sum 4
    assert torch.isclose(feature_matching(fr, ff), torch.tensor(2.0))
    assert torch.isclose(feature_matching(fr, ff, "sum"), torch.tensor(4.0))
    # relative (EnCodec Eq. 2): disc 0 layers 1/1 and 1/2 → 0.75; disc 1: 3/1e-8 (clamped)
    fr[1] = [torch.ones(5)]
    assert torch.isclose(feature_matching(fr, ff, relative=True), torch.tensor((0.75 + 2.0) / 2))


def test_train_gan_resume_restores_discriminator(tmp_path):
    pairs, real = _make_data(tmp_path)
    cfg = yaml.safe_load(_config(tmp_path, pairs, real, v2=False).read_text())
    cfg["optim"]["micro_batches"] = 2
    cfg["train"].update(steps=3, eval_every=1, ckpt_every=1)
    cfg["gan"] = {"disc": "msstft", "n_ffts": [256, 128], "filters": 4, "lambda_adv": 0.4,
                  "lambda_fm": 20.0, "lambda_reg": 20.0, "d_lr": 2e-4, "d_betas": [0.5, 0.999],
                  "d_lr_decay": 0.995, "d_steps_per_g": 2, "d_only_steps": 1}  # fmt: skip
    p = tmp_path / "cfg_gan.yaml"
    p.write_text(yaml.safe_dump(cfg))
    _train("--config", str(p), "--name", "gan", "--max-hours", "0")  # stops after step 1
    run = tmp_path / "runs/gan"
    ck = torch.load(run / "ckpt/last.pt")
    assert ck["step"] == 1 and {"disc", "d_opt", "d_sched"} <= set(ck)
    assert ck["d_opt"]["state"][0]["step"].item() == 2  # 2 D steps in step 1
    _train("--config", str(p), "--resume", "gan", "--max-hours", "1")
    ck = torch.load(run / "ckpt/last.pt")
    assert ck["step"] == 3
    assert ck["d_opt"]["state"][0]["step"].item() == 6  # restored optimizer state: 2 + 2 × 2
    assert ck["d_sched"]["last_epoch"] == 3
    # step 1 is D-only: generator unchanged, so its eval equals step 0's
    ev = {int(r["step"]): r for r in _csv(run / "eval.csv")}
    assert ev[1]["loss_full"] == ev[0]["loss_full"] and ev[1]["lsd_output"] == ev[0]["lsd_output"]
    assert ev[2]["loss_full"] != ev[0]["loss_full"]
    rows = _csv(run / "gan_terms.csv")
    assert [int(r["step"]) for r in rows] == [1, 2, 3]
    assert rows[0]["g_update"] == "0" and rows[0]["adv_g"] == "" and rows[1]["g_update"] == "1"
    for r in rows[1:]:
        want = 20 * float(r["reg"]) + 0.4 * float(r["adv_g"]) + 20 * float(r["fm"])
        assert abs(want - float(r["loss_g"])) < 1e-4 * max(1.0, abs(want))
        assert float(r["d_real"]) >= 0 and float(r["d_fake"]) >= 0
    loss = {int(r["step"]): float(r["loss"]) for r in _csv(run / "loss.csv")}
    assert abs(loss[3] - float(rows[2]["reg"])) < 1e-5  # loss.csv keeps the regression loss
    # generator-only weight files: load strictly into the generator (eval / enhance tools)
    for f in ("ckpt/step_000003.pt", "model.pt", "ckpt/best.pt"):
        sd = torch.load(run / f)
        assert not any("discriminators" in k for k in sd), f
        HiFiPlusPlus(sr=cfg["data"]["model_sr"], **cfg["model"]).load_state_dict(sd)
