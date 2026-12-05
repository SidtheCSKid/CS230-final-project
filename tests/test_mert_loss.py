"""MERT conv-feature loss (src/ume/losses/mert.py). Needs data/pretrained/mert_v1_95m (no git)."""

from pathlib import Path

import pytest
import torch

from ume.losses.mert import MERTFeatureLoss, load_mert_encoder, normalize

MERT_DIR = Path(__file__).resolve().parents[1] / "data/pretrained/mert_v1_95m"
pytestmark = pytest.mark.skipif(
    not (MERT_DIR / "pytorch_model.bin").exists(), reason="MERT weights not downloaded"
)

EXPECTED_KEYS = sorted(
    ["conv_layers.0.conv.weight", "conv_layers.0.layer_norm.weight"]
    + ["conv_layers.0.layer_norm.bias"]
    + [f"conv_layers.{i}.conv.weight" for i in range(1, 7)]
)


def frames(n: int) -> int:
    for k, s in zip([10, 3, 3, 3, 3, 2, 2], [5, 2, 2, 2, 2, 2, 2], strict=True):
        n = (n - k) // s + 1
    return n


def test_weights_match_state_dict_keys_exactly():
    enc, loaded = load_mert_encoder(MERT_DIR)  # strict=True inside: raises on missing/unexpected
    assert loaded == EXPECTED_KEYS
    assert sorted(enc.state_dict()) == EXPECTED_KEYS
    sd = torch.load(MERT_DIR / "pytorch_model.bin", map_location="cpu", weights_only=True)
    for k, v in enc.state_dict().items():
        assert torch.equal(v, sd["feature_extractor." + k])


def test_feature_shape_512_ch_75_hz():
    loss = MERTFeatureLoss(MERT_DIR, in_sr=16000)
    t16 = 65536  # train crop at 16 kHz (4.096 s) → 98304 samples at 24 kHz
    feats = loss.features(0.1 * torch.randn(3, 1, t16))
    assert feats.shape == (3, 512, frames(t16 * 3 // 2))
    rate = feats.shape[-1] / (t16 / 16000)
    assert 74 < rate < 75.5, rate


def test_loss_zero_equal_positive_else_grad_to_output_only():
    torch.manual_seed(0)
    loss = MERTFeatureLoss(MERT_DIR, in_sr=16000)
    y = 0.1 * torch.randn(2, 1, 16000)
    assert loss(y, y).item() == 0.0
    y_hat = (y + 0.05 * torch.randn_like(y)).requires_grad_(True)
    v = loss(y_hat, y)
    assert v.item() > 0
    v.backward()
    assert y_hat.grad is not None and y_hat.grad.abs().sum() > 0
    assert all(p.grad is None and not p.requires_grad for p in loss.parameters())
    assert not loss.training and not loss.train().training  # stays in eval mode


def test_input_normalization_makes_it_gain_invariant():
    # do_normalize (zero mean, unit variance per clip) → a gain change has (almost) zero loss
    torch.manual_seed(0)
    loss = MERTFeatureLoss(MERT_DIR, in_sr=16000)
    y = 0.1 * torch.randn(1, 1, 16000)
    assert loss(0.3 * y, y).item() < 1e-6
    x = normalize(torch.randn(2, 1000) * 5 + 3)
    assert torch.allclose(x.mean(-1), torch.zeros(2), atol=1e-5)
    assert torch.allclose(x.var(-1, unbiased=False), torch.ones(2), atol=1e-4)


def test_grad_checkpoint_same_gradient():
    torch.manual_seed(0)
    y = 0.1 * torch.randn(2, 1, 8000)
    y_hat0 = y + 0.05 * torch.randn_like(y)
    grads = []
    for ck in (False, True):
        y_hat = y_hat0.clone().requires_grad_(True)
        MERTFeatureLoss(MERT_DIR, in_sr=16000, grad_checkpoint=ck)(y_hat, y).backward()
        grads.append(y_hat.grad)
    assert torch.allclose(grads[0], grads[1], rtol=1e-4, atol=1e-8)
