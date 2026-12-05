"""MERT conv-feature loss (first used in run train_s1_aws_mert_v1).

The music analogue of FINALLY's WavLM-conv term (Babaev et al. 2024, LMOS):
MSE(φ(ŷ), φ(y)), φ = the 7-layer conv feature encoder of MERT-v1-95M (m-a-p/MERT-v1-95M,
CC BY-NC 4.0), frozen, eval mode. Our own module, no transformers / trust_remote_code: weights are
read from pytorch_model.bin with torch.load(weights_only=True), keeping only the
`feature_extractor.*` keys.

Matched to the reference code (read as text, data/pretrained/mert_v1_95m/):
- modeling_MERT.py: `self.feature_extractor = HubertFeatureEncoder(config)`;
- transformers v4.24.0 modeling_hubert.py HubertFeatureEncoder with feat_extract_norm "group":
  layer 0 = Conv1d(bias=conv_bias) → GroupNorm(num_groups=C, num_channels=C, affine) → GELU,
  layers 1..6 = Conv1d → GELU (no norm);
- activations.py v4.24.0: "gelu" = nn.functional.gelu (exact erf form);
- preprocessor_config.json do_normalize true → Wav2Vec2FeatureExtractor.zero_mean_unit_var_norm:
  per clip (x - mean) / sqrt(var + 1e-7), population variance.
MERT runs at 24 kHz (config sample_rate); the 16 kHz model output is resampled differentiably
(torchaudio Resample, same sinc defaults as ume.utils.audio.resample). Total stride 320 → 75 Hz.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.checkpoint import checkpoint

PREFIX = "feature_extractor."


class _ConvLayer(nn.Module):
    """One encoder layer; attribute names match the HF state-dict keys (conv, layer_norm)."""

    def __init__(self, c_in: int, c_out: int, k: int, s: int, bias: bool, group_norm: bool):
        super().__init__()
        self.conv = nn.Conv1d(c_in, c_out, kernel_size=k, stride=s, bias=bias)
        if group_norm:
            self.layer_norm = nn.GroupNorm(num_groups=c_out, num_channels=c_out, affine=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if hasattr(self, "layer_norm"):
            x = self.layer_norm(x)
        return F.gelu(x)


class MERTConvEncoder(nn.Module):
    """[B, T] waveform at 24 kHz (already normalized) → [B, 512, frames]."""

    def __init__(self, cfg: dict):
        super().__init__()
        if cfg["feat_extract_norm"] != "group" or cfg["feat_extract_activation"] != "gelu":
            raise ValueError("only feat_extract_norm 'group' + gelu are implemented (MERT-v1-95M)")
        if cfg.get("feature_extractor_cqt"):
            raise ValueError("CQT branch not implemented")
        dims, ks, ss = cfg["conv_dim"], cfg["conv_kernel"], cfg["conv_stride"]
        if not len(dims) == len(ks) == len(ss) == cfg["num_feat_extract_layers"]:
            raise ValueError("conv_dim / conv_kernel / conv_stride lengths disagree")
        self.conv_layers = nn.ModuleList(
            _ConvLayer(dims[i - 1] if i else 1, dims[i], ks[i], ss[i], cfg["conv_bias"], i == 0)
            for i in range(len(dims))
        )
        self.sample_rate = int(cfg["sample_rate"])  # 24000 for MERT-v1-95M
        self.grad_checkpoint = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x[:, None]
        for layer in self.conv_layers:
            if self.grad_checkpoint and h.requires_grad:
                h = checkpoint(layer, h, use_reentrant=False)
            else:
                h = layer(h)
        return h


def load_mert_encoder(mert_dir: str | Path) -> tuple[MERTConvEncoder, list[str]]:
    """Encoder with weights from mert_dir/pytorch_model.bin (strict: no missing/unexpected keys).
    Returns (encoder, sorted loaded key names)."""
    mert_dir = Path(mert_dir)
    cfg = json.loads((mert_dir / "config.json").read_text())
    enc = MERTConvEncoder(cfg)
    sd = torch.load(mert_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    sub = {k[len(PREFIX):]: v for k, v in sd.items() if k.startswith(PREFIX)}
    enc.load_state_dict(sub, strict=True)  # raises on any missing / unexpected key
    return enc, sorted(sub)


def normalize(x: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Wav2Vec2FeatureExtractor zero_mean_unit_var_norm per clip, along the last dim."""
    mean = x.mean(-1, keepdim=True)
    var = x.var(-1, keepdim=True, unbiased=False)
    return (x - mean) / torch.sqrt(var + eps)


class MERTFeatureLoss(nn.Module):
    """mean((φ(ŷ) - φ(y))²), φ = normalize → resample in_sr→24 kHz → frozen MERT conv encoder.
    Inputs [B, 1, T] or [B, T] at in_sr. Gradient flows to ŷ only."""

    def __init__(self, mert_dir: str | Path, in_sr: int = 16000, grad_checkpoint: bool = False):
        super().__init__()
        self.encoder, _ = load_mert_encoder(mert_dir)
        self.encoder.requires_grad_(False)
        self.encoder.grad_checkpoint = grad_checkpoint
        self.in_sr = in_sr
        self.resample = torchaudio.transforms.Resample(in_sr, self.encoder.sample_rate)
        self.eval()

    def train(self, mode: bool = True) -> MERTFeatureLoss:
        return super().train(False)  # always eval (frozen)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1, x.shape[-1]).float()
        return self.encoder(self.resample(normalize(x)))  # normalize per clip, as MERT's extractor

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            target = self.features(y)
        return F.mse_loss(self.features(y_hat), target)


# ----------------------------------------------------------------------------- full MERT (round 4)
# The whole MERT-v1-95M (conv encoder + feature projection + 12-layer transformer), frozen, for
# generator conditioning (model.mert_cond, ume.models.hifipp.MERTCond). Our own module, no
# transformers / trust_remote_code; attribute names match the HF state-dict keys.
# Matched to the reference code (m-a-p/MERT-v1-95M modeling_MERT.py, read via HF hub 2026-11-21):
# with deepnorm false, do_stable_layer_norm false, feature_extractor_cqt false (config.json),
# MERTModel = HubertFeatureEncoder → MERTFeatureProjection (LayerNorm(512) since
# feat_proj_layer_norm → Linear(512, 768) → dropout) → HubertEncoder (post-LN). HubertEncoder /
# HubertEncoderLayer / HubertPositionalConvEmbedding / HubertFeedForward are transformers' Hubert
# classes (from memory of modeling_hubert.py; checked numerically against transformers' HubertModel
# loaded with the same weights, see tests/test_mert_loss.py::test_full_model_matches_hf):
#   pos = GELU(SamePad(Conv1d(768, 768, k=128, pad=64, groups=16, weight_norm dim=2)))  (drop last
#   frame because k is even); x = Dropout(LayerNorm(x + pos(x)));
#   layer: x = LayerNorm(x + Dropout(Attn(x))); x = FinalLayerNorm(x + FFN(x)),
#   FFN = Linear(768, 3072) → GELU → Linear(3072, 768);
#   hidden_states = (input to layer 1, output of layer 1, ..., output of layer 12) = 13 tensors.
# Eval only: dropout, layerdrop and time masking (masked_spec_embed) are training-time only.


class _PosConv(nn.Module):
    def __init__(self, d: int, k: int, groups: int):
        super().__init__()
        self.conv = nn.Conv1d(d, d, k, padding=k // 2, groups=groups)
        self.trim = 1 if k % 2 == 0 else 0  # HubertSamePadLayer

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, M, D]
        y = self.conv(x.transpose(1, 2))
        if self.trim:
            y = y[..., : -self.trim]
        return F.gelu(y).transpose(1, 2)


class _Attention(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q_proj, self.k_proj = nn.Linear(d, d), nn.Linear(d, d)
        self.v_proj, self.out_proj = nn.Linear(d, d), nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, m, d = x.shape

        def split(t):
            return t.view(b, m, self.heads, d // self.heads).transpose(1, 2)

        # softmax(q k^T / sqrt(head_dim)) v, as HubertAttention (scaling = head_dim ** -0.5)
        y = F.scaled_dot_product_attention(split(self.q_proj(x)), split(self.k_proj(x)),
                                           split(self.v_proj(x)))  # fmt: skip
        return self.out_proj(y.transpose(1, 2).reshape(b, m, d))


class _FeedForward(nn.Module):
    def __init__(self, d: int, d_ff: int):
        super().__init__()
        self.intermediate_dense, self.output_dense = nn.Linear(d, d_ff), nn.Linear(d_ff, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output_dense(F.gelu(self.intermediate_dense(x)))


class _EncoderLayer(nn.Module):
    def __init__(self, d: int, heads: int, d_ff: int, eps: float):
        super().__init__()
        self.attention = _Attention(d, heads)
        self.layer_norm = nn.LayerNorm(d, eps=eps)
        self.feed_forward = _FeedForward(d, d_ff)
        self.final_layer_norm = nn.LayerNorm(d, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm(x + self.attention(x))
        return self.final_layer_norm(x + self.feed_forward(x))


class _Encoder(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        d, eps = cfg["hidden_size"], cfg["layer_norm_eps"]
        self.pos_conv_embed = _PosConv(d, cfg["num_conv_pos_embeddings"],
                                       cfg["num_conv_pos_embedding_groups"])  # fmt: skip
        self.layer_norm = nn.LayerNorm(d, eps=eps)
        self.layers = nn.ModuleList(
            _EncoderLayer(d, cfg["num_attention_heads"], cfg["intermediate_size"], eps)
            for _ in range(cfg["num_hidden_layers"])
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        x = self.layer_norm(x + self.pos_conv_embed(x))
        hs = [x]
        for layer in self.layers:
            x = layer(x)
            hs.append(x)
        return hs


class _FeatureProjection(nn.Module):
    def __init__(self, c: int, d: int, eps: float):
        super().__init__()
        self.layer_norm = nn.LayerNorm(c, eps=eps)
        self.projection = nn.Linear(c, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(self.layer_norm(x))


class MERTModel(nn.Module):
    """[B, T] waveform at 24 kHz (already normalized) → 13 hidden states, each [B, M, 768]
    (M = conv frames at 75 Hz)."""

    def __init__(self, cfg: dict):
        super().__init__()
        bad = {k: cfg.get(k) for k in ("deepnorm", "do_stable_layer_norm", "feature_extractor_cqt")
               if cfg.get(k)}  # fmt: skip
        if bad or not cfg.get("feat_proj_layer_norm") or cfg.get("attention_relax", -1) > 0:
            raise ValueError(f"MERT config variant not implemented: {bad}")
        if cfg["hidden_act"] != "gelu":
            raise ValueError("hidden_act must be gelu")
        self.feature_extractor = MERTConvEncoder(cfg)
        self.feature_projection = _FeatureProjection(cfg["conv_dim"][-1], cfg["hidden_size"],
                                                     cfg["layer_norm_eps"])  # fmt: skip
        self.encoder = _Encoder(cfg)
        self.sample_rate = int(cfg["sample_rate"])
        self.hidden_size = int(cfg["hidden_size"])
        self.n_states = int(cfg["num_hidden_layers"]) + 1
        self.hop = math.prod(cfg["conv_stride"])  # 320 samples at 24 kHz → 75 Hz
        # receptive field of the conv stack (400 samples): frame i spans [i * hop, i * hop + rf)
        rf = 1
        for k, s in zip(reversed(cfg["conv_kernel"]), reversed(cfg["conv_stride"]), strict=True):
            rf = (rf - 1) * s + k
        self.rf = rf

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        h = self.feature_extractor(x).transpose(1, 2)  # [B, M, 512]
        return self.encoder(self.feature_projection(h))


def load_mert_model(mert_dir: str | Path) -> MERTModel:
    """Full frozen MERT (eval mode, requires_grad False) from mert_dir/{config.json,
    pytorch_model.bin}. Strict load: every key except masked_spec_embed (training-time masking) is
    used; the positional conv's weight_norm (weight_g, weight_v; dim=2) is folded into a weight."""
    mert_dir = Path(mert_dir)
    cfg = json.loads((mert_dir / "config.json").read_text())
    model = MERTModel(cfg)
    sd = torch.load(mert_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    sd.pop("masked_spec_embed", None)
    p = "encoder.pos_conv_embed.conv."
    g, v = sd.pop(p + "weight_g"), sd.pop(p + "weight_v")  # g [1, 1, k], v [D, D/groups, k]
    sd[p + "weight"] = v * (g / v.norm(dim=(0, 1), keepdim=True))  # torch weight_norm, dim=2
    model.load_state_dict(sd, strict=True)
    model.requires_grad_(False)
    return model.eval()


def resolve_dir(path: str | Path) -> Path:
    """A relative path that does not exist from the cwd is taken relative to the repo root."""
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p
    return Path(__file__).resolve().parents[3] / p
