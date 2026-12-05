import torch

from ume.losses.stft import MultiResSTFTL1


def test_zero_when_equal_positive_otherwise():
    torch.manual_seed(0)
    loss = MultiResSTFTL1((512, 1024, 2048), 4)
    y = 0.1 * torch.randn(2, 1, 16000)
    assert loss(y, y).item() == 0.0
    assert loss(y + 0.01 * torch.randn_like(y), y).item() > 0


def test_ignores_sign_flip_but_not_gain():
    # Magnitude-only: a polarity flip has identical |STFT|, a gain change does not
    torch.manual_seed(0)
    loss = MultiResSTFTL1((512,), 4)
    y = 0.1 * torch.randn(1, 1, 8000)
    assert loss(-y, y).item() < 1e-6
    assert loss(0.5 * y, y).item() > 0


class _OldMultiResSTFTL1(torch.nn.Module):
    """Verbatim MultiResSTFTL1 before the v2 options (git 2db33ac), for the identity check."""

    def __init__(self, n_ffts=(512, 1024, 2048), hop_divisor: int = 4):
        super().__init__()
        self.res = [(n, n // hop_divisor) for n in n_ffts]
        for n in n_ffts:
            self.register_buffer(f"win_{n}", torch.hann_window(n), persistent=False)

    def forward(self, y_hat, y):
        y_hat, y = y_hat.reshape(-1, y_hat.shape[-1]), y.reshape(-1, y.shape[-1])
        total = y_hat.new_zeros(())
        for n, hop in self.res:
            w = getattr(self, f"win_{n}")
            a = torch.stft(y_hat, n, hop, window=w, return_complex=True).abs()
            b = torch.stft(y, n, hop, window=w, return_complex=True).abs()
            total = total + (a - b).abs().mean()
        return total / len(self.res)


def test_default_is_bit_identical_to_old_loss():
    torch.manual_seed(0)
    y_hat = (0.1 * torch.randn(3, 1, 16384)).requires_grad_()
    y = 0.1 * torch.randn(3, 1, 16384)
    new, old = MultiResSTFTL1((512, 1024, 2048), 4), _OldMultiResSTFTL1((512, 1024, 2048), 4)
    a, b = new(y_hat, y), old(y_hat, y)
    assert torch.equal(a, b)
    (ga,) = torch.autograd.grad(a, y_hat)
    (gb,) = torch.autograd.grad(b, y_hat)
    assert torch.equal(ga, gb)
    # explicit default weights take the same path
    assert torch.equal(MultiResSTFTL1((512, 1024, 2048), 4, w_lin=1.0, w_log=0.0)(y_hat, y), b)


def test_terms_match_parallel_wavegan_formulas():
    torch.manual_seed(0)
    y_hat, y = 0.1 * torch.randn(2, 1, 8192), 0.1 * torch.randn(2, 1, 8192)
    loss = MultiResSTFTL1((512, 1024), 4, w_lin=0.5, w_log=2.0, w_sc=3.0)
    t = loss.terms(y_hat, y)
    assert set(t) == {"lin", "log", "sc"}
    log_ref, sc_ref = 0.0, 0.0
    for n in (512, 1024):
        w = torch.hann_window(n)

        def mag(s, n=n, w=w):
            z = torch.stft(s.reshape(-1, s.shape[-1]), n, n // 4, window=w, return_complex=True)
            return torch.sqrt(torch.clamp(z.real**2 + z.imag**2, min=1e-7))

        a, b = mag(y_hat), mag(y)
        log_ref += torch.nn.functional.l1_loss(torch.log(b), torch.log(a)) / 2
        sc_ref += torch.norm(b - a, p="fro") / torch.norm(b, p="fro") / 2
    assert torch.allclose(t["log"], log_ref) and torch.allclose(t["sc"], sc_ref)
    total = loss(y_hat, y)
    assert torch.allclose(total, 0.5 * t["lin"] + 2.0 * t["log"] + 3.0 * t["sc"])


def test_mel_term_needs_sr_and_is_zero_on_equal():
    import pytest

    with pytest.raises(ValueError):
        MultiResSTFTL1((512,), 4, w_mel=1.0)
    torch.manual_seed(0)
    y = 0.1 * torch.randn(2, 1, 16000)
    loss = MultiResSTFTL1((512,), 4, w_mel=1.0, sr=16000, mel={"n_fft": 1024, "hop": 256})
    t = loss.terms(y, y)
    assert t["mel"].item() == 0.0
    assert loss.terms(y + 0.05 * torch.randn_like(y), y)["mel"].item() > 0


def test_mel_filterbank_matches_librosa_default():
    # HiFi-GAN (Kong 2020) builds its mel basis with librosa.filters.mel (Slaney scale + norm)
    import pytest

    librosa = pytest.importorskip("librosa")
    from ume.losses.stft import LogMelL1

    m = LogMelL1(16000, n_fft=1024, hop=256, n_mels=80)
    ref = librosa.filters.mel(sr=16000, n_fft=1024, n_mels=80, fmin=0.0, fmax=8000.0)
    assert torch.allclose(m.fb.T, torch.from_numpy(ref).float(), atol=1e-6)


def test_bf16_input_is_scored_in_fp32():
    torch.manual_seed(0)
    y_hat, y = 0.1 * torch.randn(1, 1, 8192), 0.1 * torch.randn(1, 1, 8192)
    loss = MultiResSTFTL1((512,), 4, w_log=1.0)
    t = loss.terms(y_hat.bfloat16(), y)
    assert all(v.dtype == torch.float32 for v in t.values())
