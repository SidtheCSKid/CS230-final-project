import pytest
import torch

from ume.models.hifipp import HiFiPlusPlus, count_params


def test_shapes_and_param_count():
    torch.manual_seed(0)
    m = HiFiPlusPlus(sr=16000)
    x = 0.1 * torch.randn(2, 1, 8192)
    y = m(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all() and y.abs().max() <= 1.0  # tanh output
    assert m.log_mel(x.squeeze(1)).shape == (2, 80, 8192 // 256)
    # HiFi++ paper: 1.7M parameters (Tables 1-2); mirror defaults give ~1.706M
    assert 1.65e6 < count_params(m)["total"] < 1.75e6


def test_rejects_bad_length_and_rate_mismatch():
    m = HiFiPlusPlus(sr=16000)
    with pytest.raises(ValueError):
        m(torch.zeros(1, 1, 1000))
    with pytest.raises(ValueError):
        HiFiPlusPlus(sr=16000, hop=512)  # upsample product 256 != hop


def test_gradients_reach_every_module():
    torch.manual_seed(0)
    m = HiFiPlusPlus(sr=16000)
    m(0.1 * torch.randn(1, 1, 4096)).pow(2).mean().backward()
    for name in ["learn_m2l", "su", "upsampler", "wu_in", "wu", "sm", "post"]:
        grads = [p.grad for p in getattr(m, name).parameters()]
        assert all(g is not None for g in grads), name
        assert any(g.abs().sum() > 0 for g in grads), name


def test_fp32_tail_output_dtype_and_default_identity():
    """fp32_tail keeps the spectral-mask tail + output in fp32 under bf16 autocast; off =
    unchanged."""
    import torch

    from ume.models.hifipp import HiFiPlusPlus

    torch.manual_seed(0)
    a = HiFiPlusPlus(sr=16000)
    torch.manual_seed(0)
    b = HiFiPlusPlus(sr=16000, fp32_tail=True)
    x = torch.randn(1, 1, 8192) * 0.1
    with torch.no_grad():
        assert torch.equal(a(x), b(x))  # no autocast: identical
        with torch.autocast("cpu", dtype=torch.bfloat16):
            y = b(x)
    assert y.dtype == torch.float32
