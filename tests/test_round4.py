"""Round-4 generator options (ume.models.hifipp): model.sm_temporal gru, model.mert_cond.

Both must be exact identities at init, so a warm start from a pre-round-4 checkpoint
(load_state_dict strict=False) reproduces the checkpoint's output bit for bit.
"""

from pathlib import Path

import pytest
import torch

from ume.models.hifipp import HiFiPlusPlus, _RowGRU
from ume.opt.ema import EMA

MERT_DIR = Path(__file__).resolve().parents[1] / "data/pretrained/mert_v1_95m"
needs_mert = pytest.mark.skipif(
    not (MERT_DIR / "pytorch_model.bin").exists(), reason="MERT weights not downloaded"
)
SMALL = dict(su_widths=(4, 8), su_depth=1, up_init_ch=16, wu_widths=(4, 8), wu_depth=1,
             sm_widths=(4, 8), sm_depth=1)  # fmt: skip
MERT_CFG = {"dir": str(MERT_DIR), "layers": "all"}


def _pair(**kw):
    """(base, variant) with the variant loaded from the base's state dict (strict=False)."""
    torch.manual_seed(0)
    base = HiFiPlusPlus(sr=16000, **SMALL).eval()
    var = HiFiPlusPlus(sr=16000, **SMALL, **kw).eval()
    r = var.load_state_dict(base.state_dict(), strict=False)
    return base, var, r


def test_gru_keeps_old_keys_and_is_identity_at_init():
    base, var, r = _pair(sm_temporal="gru")
    assert r.unexpected_keys == []
    assert set(r.missing_keys) == var.optional_state_keys() and r.missing_keys
    assert all(".gru." in k or ".proj." in k for k in r.missing_keys)
    sd_b, sd_v = base.state_dict(), var.state_dict()
    assert list(sd_b) == [k for k in sd_v if k not in r.missing_keys]  # same keys, same order
    assert all(torch.equal(sd_b[k], sd_v[k]) for k in sd_b)
    assert sum(isinstance(m, _RowGRU) for m in var.sm.modules()) == 1
    for t in (4096, 65536):
        x = 0.1 * torch.randn(2, 1, t)
        with torch.no_grad():
            y = var(x)
            assert y.shape == x.shape
            assert torch.equal(y, base(x))
            with torch.autocast("cpu", dtype=torch.bfloat16):  # GRU runs fp32 inside autocast
                assert torch.equal(var(x), base(x))


def test_gru_trains_after_one_step():
    _, var, _ = _pair(sm_temporal="gru")
    g = next(m for m in var.sm.modules() if isinstance(m, _RowGRU))
    opt = torch.optim.SGD(var.parameters(), lr=1.0)
    for _ in range(2):  # step 1 moves only the zero proj; step 2 then reaches the GRU
        opt.zero_grad()
        var(0.1 * torch.randn(1, 1, 4096)).pow(2).mean().backward()
        opt.step()
    assert g.proj.weight.abs().sum() > 0
    assert g.gru.weight_ih_l0.grad.abs().sum() > 0


def test_bad_option_values_raise():
    with pytest.raises(ValueError):
        HiFiPlusPlus(sr=16000, **SMALL, sm_temporal="lstm")


def test_default_model_has_no_round4_modules():
    m = HiFiPlusPlus(sr=16000, **SMALL)
    assert m.mert_cond is None and m.optional_state_keys() == set()


@needs_mert
def test_mert_cond_identity_and_no_mert_weights_in_state_or_optimizer():
    base, var, r = _pair(mert_cond=MERT_CFG)
    assert r.unexpected_keys == [] and set(r.missing_keys) == var.optional_state_keys()
    assert all(k.startswith("mert_cond.") for k in r.missing_keys)
    mert = var.mert_cond.mert
    mert_ids = {id(p) for p in mert.parameters()}
    assert len(mert_ids) > 100
    assert not mert_ids & {id(p) for p in var.parameters()}
    opt = torch.optim.AdamW(var.parameters())
    assert not mert_ids & {id(p) for g in opt.param_groups for p in g["params"]}
    sd = var.state_dict()
    n_state = sum(v.numel() for v in sd.values())
    assert n_state < 2e6  # small model + mert_cond block; MERT alone is ~94M
    assert all(not k.startswith("mert_cond._") for k in sd)
    x160 = torch.nn.functional.pad(0.1 * torch.randn(1, 1, 160000), (0, 768))  # 10 s eval + pad
    for x in (0.1 * torch.randn(2, 1, 65536), x160):
        with torch.no_grad():
            y = var(x)
            assert y.shape == x.shape
            assert torch.equal(y, base(x))
            with torch.autocast("cpu", dtype=torch.bfloat16):
                assert torch.equal(var(x), base(x))


@needs_mert
def test_mert_cond_ema_shares_frozen_mert_and_tracks_learned_parts():
    _, var, _ = _pair(mert_cond=MERT_CFG)
    e = EMA(var, decay=0.5)
    assert e.model.mert_cond.mert is var.mert_cond.mert  # not deep-copied
    assert e.model.mert_cond is not var.mert_cond
    w = var.mert_cond.layer_weights()
    assert len(w) == 13 and abs(sum(w) - 1) < 1e-6 and max(w) - min(w) < 1e-7
    opt = torch.optim.SGD(var.parameters(), lr=1.0)
    for _ in range(2):  # step 1 moves only the zero conv; step 2 reaches the layer logits
        opt.zero_grad()
        var(0.1 * torch.randn(1, 1, 8192)).pow(2).mean().backward()
        opt.step()
        e.update(var)
    assert var.mert_cond.out.weight.abs().sum() > 0
    assert var.mert_cond.layer_logits.grad.abs().sum() > 0
    ema_w = e.model.mert_cond.out.weight
    assert ema_w.abs().sum() > 0 and not torch.equal(ema_w, var.mert_cond.out.weight.detach())
    x = 0.1 * torch.randn(1, 1, 8192)
    with torch.no_grad():
        assert not torch.equal(e.model(x), var.eval()(x))  # EMA eval uses its own mert_cond


@needs_mert
def test_mert_cond_feature_alignment():
    """features() returns [B, 768, n] at the SpectralUNet frame centres (linear interp)."""
    _, var, _ = _pair(mert_cond=MERT_CFG)
    mc = var.mert_cond
    wav = 0.1 * torch.randn(1, 65536)
    f = mc.features(wav, 256)
    assert f.shape == (1, 768, 256)
    mc.interp = "nearest"
    assert mc.features(wav, 256).shape == (1, 768, 256)


@needs_mert
def test_full_mert_matches_hf_hubert():
    """Our MERT transformer vs transformers' HubertModel with the same weights (MERTModel =
    HubertModel for this config). Skipped where transformers is not installed (not a project dep);
    run 2026-11-21 with transformers 4.46.3: max |diff| ≤ 3e-5 over all 13 hidden states."""
    tr = pytest.importorskip("transformers")
    import json

    from ume.losses.mert import load_mert_model

    cfg = json.loads((MERT_DIR / "config.json").read_text())
    hc = tr.HubertConfig(**{k: v for k, v in cfg.items()
                            if k not in ("architectures", "auto_map", "model_type")})  # fmt: skip
    hf = tr.HubertModel(hc)
    sd = torch.load(MERT_DIR / "pytorch_model.bin", map_location="cpu", weights_only=True)
    hf.load_state_dict(sd, strict=False)
    hf.eval()
    ours = load_mert_model(MERT_DIR)
    x = torch.randn(1, 48000)
    with torch.no_grad():
        ref = hf(x, output_hidden_states=True).hidden_states
        mine = ours(x)
    assert len(ref) == len(mine) == 13
    for a, b in zip(ref, mine, strict=True):
        assert (a - b).abs().max() < 1e-4
