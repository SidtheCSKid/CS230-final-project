import torch

from ume.opt.augment import paired_gain_polarity
from ume.opt.ema import EMA
from ume.opt.schedule import finally_step_decay, warmup_cosine


def _opt():
    return torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=2e-4)


def test_finally_decay():
    opt = _opt()
    sch = finally_step_decay(opt)
    for _ in range(400):
        opt.step()
        sch.step()
    assert abs(opt.param_groups[0]["lr"] - 2e-4 * 0.996**2) < 1e-12


def test_warmup_cosine_endpoints():
    opt = _opt()
    sch = warmup_cosine(opt, warmup=10, total=110, floor=0.1)
    lrs = []
    for _ in range(120):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sch.step()
    assert abs(lrs[0] - 2e-5) < 1e-12 and abs(lrs[9] - 2e-4) < 1e-12
    assert abs(lrs[110] - 2e-5) < 1e-12


def test_ema_tracks():
    m = torch.nn.Linear(2, 1)
    e = EMA(m, decay=0.5)
    with torch.no_grad():
        m.weight.add_(1.0)
    w0 = e.model.weight.clone()
    e.update(m)
    assert torch.allclose(e.model.weight, 0.5 * w0 + 0.5 * m.weight)


def test_paired_aug_consistent_and_bounded():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(16, 1, 1000) * 0.3
    y = torch.randn(16, 1, 1000) * 0.3
    xa, ya = paired_gain_polarity(x, y, gain_db=(0, 20), generator=g)
    ratio_x = xa[:, :, 0] / x[:, :, 0]
    ratio_y = ya[:, :, 0] / y[:, :, 0]
    assert torch.allclose(ratio_x, ratio_y, atol=1e-5)
    assert xa.abs().max() <= 0.99 + 1e-6 and ya.abs().max() <= 0.99 + 1e-6
    assert (ratio_x < 0).any() and (ratio_x > 0).any()


def test_ema_on_hifipp_weight_norm_model_roundtrips():
    # HiFi++ uses weight_norm parametrizations; EMA deep-copies it and must track every param
    from ume.models.hifipp import HiFiPlusPlus

    small = dict(su_widths=(4, 8), su_depth=1, up_init_ch=16, wu_widths=(4, 8), wu_depth=1,
                 sm_widths=(4, 8), sm_depth=1)  # fmt: skip
    m = HiFiPlusPlus(sr=16000, **small)
    e = EMA(m, decay=0.9)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(1.0)
    e.update(m)
    for pe, p in zip(e.model.parameters(), m.parameters(), strict=True):
        assert torch.allclose(pe, p - 0.9, atol=1e-6)  # 0.9 * (p - 1) + 0.1 * p
    m2 = HiFiPlusPlus(sr=16000, **small)
    e2 = EMA(m2, decay=0.9)
    e2.model.load_state_dict(e.state_dict())  # resume path in scripts/train.py
    x = 0.1 * torch.randn(1, 1, 4096)
    with torch.no_grad():
        assert torch.equal(e2.model(x), e.model(x))


def test_match_target_rms():
    import torch

    from ume.opt.augment import match_target_rms

    torch.manual_seed(0)
    deg = torch.randn(3, 1, 16000) * 0.2
    clean = torch.randn(3, 1, 16000) * 0.02
    out = match_target_rms(deg, clean)
    r = lambda t: t.pow(2).mean(-1).sqrt()  # noqa: E731
    assert torch.allclose(r(out), r(deg), rtol=1e-4) or (out.abs().amax() <= 0.99 + 1e-6)
    assert torch.allclose(out / clean, (out / clean)[..., :1].expand_as(out), rtol=1e-4)  # one gain
    silent = match_target_rms(deg, torch.zeros_like(clean))
    assert torch.equal(silent, torch.zeros_like(clean))
