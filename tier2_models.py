"""Tier 2 Earth Observation Deep Learning perception stack (single-GPU 16-24 GB VRAM, bf16).

Implements:
  1. ForestChat MCI Adaptation: Siamese SegFormer (MiT-B2) + Bi-temporal Iterative
     Interaction (BI3) + SegFormer change decoder + compact Transformer captioner,
     with a two-stage bf16 training loop and early stopping on 0.5 * mIoU + 0.5 * BLEU-4.
  2. MultiEarth 2023 SAR + Optical Fusion: Siamese Attention U-Net with multimodal
     temporal fusion, training-time dynamic modality dropout, and >20% cloud routing
     to Sentinel-1 SAR.
  3. ForestNet Driver Attribution Classifier: EfficientNet-B2 + FPN visual backbone
     fused with topographic/climatic predictors and Scene Data Augmentation.
  4. Deterministic seeding and PydanticAI-compatible checkpoint export & inference.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from collections.abc import Iterable, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from torch import nn
from torch.utils.data import DataLoader

from schemas import OPTICAL_BANDS, SAR_BANDS, AlignedChipBundle, PlotSubmission

DRIVER_CLASSES: tuple[str, ...] = (
    "Plantation",
    "Smallholder Agriculture",
    "Grassland/Shrubland",
    "Other/Mining",
)

DEFAULT_CAPTION_TOKENS: tuple[str, ...] = (
    "<pad>",
    "<bos>",
    "<eos>",
    "<unk>",
    "no",
    "forest",
    "change",
    "detected",
    "intact",
    "canopy",
    "small-scale",
    "moderate",
    "large-scale",
    "deforestation",
    "clearing",
    "observed",
    "in",
    "natural",
    "tropical",
    "cover",
    "consistent",
    "with",
    "agricultural",
    "expansion",
    "plantation",
    "logging",
    "and",
    "road",
    "fragmentation",
    "post-2020",
)


# ---------------------------------------------------------------------------
# Reproducibility, Precision & Metrics Utilities
# ---------------------------------------------------------------------------


class SeedConfig(BaseModel):
    """Deterministic reproducibility configuration for Tier 2 training and inference."""

    model_config = ConfigDict(frozen=True)

    seed: int = 42
    deterministic_cudnn: bool = True
    use_bf16: bool = True


def set_deterministic_seed(config: SeedConfig | int = 42) -> int:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    seed = config.seed if isinstance(config, SeedConfig) else int(config)
    deterministic = config.deterministic_cudnn if isinstance(config, SeedConfig) else True
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic and hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return seed


def get_amp_autocast(device: torch.device, *, use_bf16: bool = True) -> AbstractContextManager[Any]:
    """Return a bf16 mixed-precision autocast context for CUDA or CPU."""
    return torch.amp.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=use_bf16,
    )


def compute_binary_miou(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Compute mean Intersection-over-Union (mIoU) across background and change classes."""
    preds = logits.argmax(dim=1).view(-1)
    targs = targets.view(-1)
    ious: list[float] = []
    for cls_id in (0, 1):
        pred_c = preds == cls_id
        targ_c = targs == cls_id
        intersection = int((pred_c & targ_c).sum().item())
        union = int((pred_c | targ_c).sum().item())
        if union == 0:
            ious.append(1.0)
        else:
            ious.append(intersection / union)
    return float(sum(ious) / len(ious))


def compute_bleu4(
    references: Sequence[Sequence[str]],
    hypotheses: Sequence[Sequence[str]],
) -> float:
    """Compute corpus-level BLEU-4 score with brevity penalty and smoothing."""
    if not references or len(references) != len(hypotheses):
        return 0.0

    clipped_counts = [0, 0, 0, 0]
    total_counts = [0, 0, 0, 0]
    ref_len = 0
    hyp_len = 0

    for ref, hyp in zip(references, hypotheses, strict=True):
        ref_tokens = list(ref)
        hyp_tokens = list(hyp)
        ref_len += len(ref_tokens)
        hyp_len += len(hyp_tokens)

        for n in range(1, 5):
            if len(hyp_tokens) < n:
                continue
            hyp_ngrams = Counter(tuple(hyp_tokens[i : i + n]) for i in range(len(hyp_tokens) - n + 1))
            ref_ngrams = Counter(tuple(ref_tokens[i : i + n]) for i in range(len(ref_tokens) - n + 1))
            total_counts[n - 1] += sum(hyp_ngrams.values())
            for ng, cnt in hyp_ngrams.items():
                clipped_counts[n - 1] += min(cnt, ref_ngrams.get(ng, 0))

    if hyp_len == 0:
        return 0.0

    # Add-1 smoothing on higher-order n-grams for short caption stability
    precisions: list[float] = []
    for n in range(4):
        num = clipped_counts[n] + (0.0 if n == 0 else 1.0)
        den = total_counts[n] + (0.0 if n == 0 else 1.0)
        if den == 0 or num == 0:
            return 0.0
        precisions.append(num / den)

    geo_mean = math.exp(sum(math.log(p) for p in precisions) / 4.0)
    bp = 1.0 if hyp_len > ref_len else math.exp(1.0 - (ref_len / max(1, hyp_len)))
    return float(bp * geo_mean)


class ChangeVocabulary:
    """Deterministic vocabulary for structured ForestChat deforestation change captions."""

    def __init__(self, tokens: Sequence[str] = DEFAULT_CAPTION_TOKENS) -> None:
        self.itos: list[str] = list(tokens)
        self.stoi: dict[str, int] = {tok: idx for idx, tok in enumerate(self.itos)}
        self.pad_id: int = self.stoi["<pad>"]
        self.bos_id: int = self.stoi["<bos>"]
        self.eos_id: int = self.stoi["<eos>"]
        self.unk_id: int = self.stoi["<unk>"]

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str, *, max_len: int = 24) -> list[int]:
        words = text.lower().strip().split()
        ids = [self.bos_id] + [self.stoi.get(w, self.unk_id) for w in words[: max_len - 2]] + [self.eos_id]
        if len(ids) < max_len:
            ids.extend([self.pad_id] * (max_len - len(ids)))
        return ids

    def decode(self, token_ids: Iterable[int]) -> str:
        words: list[str] = []
        for idx in token_ids:
            tid = int(idx)
            if tid in (self.pad_id, self.bos_id):
                continue
            if tid == self.eos_id:
                break
            words.append(self.itos[tid] if 0 <= tid < len(self.itos) else "<unk>")
        return " ".join(words)


# ---------------------------------------------------------------------------
# 1. Siamese SegFormer (MiT-B2) + BI3 + Change Captioning (ForestChat MCI)
# ---------------------------------------------------------------------------


class _OverlapPatchEmbed(nn.Module):
    """Overlapping patch embedding from SegFormer (Mix Transformer)."""

    def __init__(self, in_chans: int, embed_dim: int, kernel_size: int, stride: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2,
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        x = self.proj(x)
        _, _, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # (B, H*W, C)
        tokens = self.norm(tokens)
        return tokens, h, w


class _EfficientSelfAttention(nn.Module):
    """SegFormer spatial-reduction self-attention for single-GPU memory efficiency."""

    def __init__(self, dim: int, num_heads: int, sr_ratio: int) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}.")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.sr_ratio = sr_ratio

        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)

        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)
        else:
            self.sr = None
            self.norm = None

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, n, c = x.shape
        q = self.q(x).reshape(b, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        if self.sr is not None and self.norm is not None:
            x_2d = x.permute(0, 2, 1).reshape(b, c, h, w)
            x_sr = self.sr(x_2d).reshape(b, c, -1).permute(0, 2, 1)
            x_sr = self.norm(x_sr)
            kv = self.kv(x_sr).reshape(b, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        else:
            kv = self.kv(x).reshape(b, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)

        k, v = kv[0], kv[1]
        attn = F.scaled_dot_product_attention(q, k, v)
        out = attn.transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class _MixFFN(nn.Module):
    """Depthwise 3x3 convolutional Mix-FFN replacing fixed positional encodings."""

    def __init__(self, dim: int, mlp_ratio: int = 4) -> None:
        super().__init__()
        hidden = dim * mlp_ratio
        self.fc1 = nn.Linear(dim, hidden)
        self.dwconv = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, _, _ = x.shape
        x = self.fc1(x)
        x = x.transpose(1, 2).reshape(b, -1, h, w)
        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.act(x)
        return self.fc2(x)


class _MiTBlock(nn.Module):
    """Single Mix Transformer block (Norm -> EfficientAttention -> Norm -> MixFFN)."""

    def __init__(self, dim: int, num_heads: int, sr_ratio: int, mlp_ratio: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _EfficientSelfAttention(dim, num_heads=num_heads, sr_ratio=sr_ratio)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = _MixFFN(dim, mlp_ratio=mlp_ratio)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), h, w)
        x = x + self.ffn(self.norm2(x), h, w)
        return x


class MixTransformerB2Encoder(nn.Module):
    """SegFormer MiT-B2 hierarchical encoder extracting 4-scale feature maps.

    Canonical MiT-B2 dimensions: ``(64, 128, 320, 512)``, depths ``(3, 4, 6, 3)``.
    """

    def __init__(
        self,
        in_channels: int = 6,
        embed_dims: tuple[int, int, int, int] = (64, 128, 320, 512),
        depths: tuple[int, int, int, int] = (3, 4, 6, 3),
        num_heads: tuple[int, int, int, int] = (1, 2, 5, 8),
        sr_ratios: tuple[int, int, int, int] = (8, 4, 2, 1),
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.embed_dims = embed_dims
        self.depths = depths

        patch_kernels = (7, 3, 3, 3)
        patch_strides = (4, 2, 2, 2)
        in_dims = (in_channels, embed_dims[0], embed_dims[1], embed_dims[2])

        self.patch_embeds = nn.ModuleList(
            [
                _OverlapPatchEmbed(in_dims[i], embed_dims[i], patch_kernels[i], patch_strides[i])
                for i in range(4)
            ]
        )
        self.stages = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        _MiTBlock(embed_dims[i], num_heads=num_heads[i], sr_ratio=sr_ratios[i])
                        for _ in range(depths[i])
                    ]
                )
                for i in range(4)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(embed_dims[i]) for i in range(4)])

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Return multi-scale feature maps [F1(1/4), F2(1/8), F3(1/16), F4(1/32)]."""
        features: list[torch.Tensor] = []
        cur = x
        for i in range(4):
            tokens, h, w = self.patch_embeds[i](cur)
            for blk in self.stages[i]:
                tokens = blk(tokens, h, w)
            tokens = self.norms[i](tokens)
            feat = tokens.transpose(1, 2).reshape(x.shape[0], self.embed_dims[i], h, w)
            features.append(feat)
            cur = feat
        return features


class BI3Module(nn.Module):
    """Bi-temporal Iterative Interaction (BI3) module for a single pyramid scale.

    Exchanges cross-temporal context between t1 and t2 features over multiple
    iterative refinement steps and outputs both refined temporal features and
    multi-scale difference representations.
    """

    def __init__(self, channels: int, num_iterations: int = 2, use_cross_attn: bool = False) -> None:
        super().__init__()
        self.num_iterations = num_iterations
        self.use_cross_attn = use_cross_attn

        self.gate_1to2 = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.gate_2to1 = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.refine_1 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(8, channels), num_channels=channels),
            nn.GELU(),
        )
        self.refine_2 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(8, channels), num_channels=channels),
            nn.GELU(),
        )
        if use_cross_attn:
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=channels,
                num_heads=min(8, max(1, channels // 32)),
                batch_first=True,
            )
            self.attn_norm = nn.LayerNorm(channels)
        else:
            self.cross_attn = None
            self.attn_norm = None

        self.diff_proj = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups=min(8, channels), num_channels=channels),
            nn.GELU(),
        )

    def forward(
        self, f1: torch.Tensor, f2: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cur1, cur2 = f1, f2
        for _ in range(self.num_iterations):
            abs_diff = torch.abs(cur2 - cur1)
            cat = torch.cat([cur1, cur2, abs_diff], dim=1)
            g21 = self.gate_2to1(cat)
            g12 = self.gate_1to2(cat)
            cur1 = cur1 + self.refine_1(g21 * (cur2 - cur1))
            cur2 = cur2 + self.refine_2(g12 * (cur1 - cur2))

        if self.cross_attn is not None and self.attn_norm is not None:
            b, c, h, w = cur1.shape
            t1 = cur1.flatten(2).transpose(1, 2)
            t2 = cur2.flatten(2).transpose(1, 2)
            attn_1, _ = self.cross_attn(t1, t2, t2)
            attn_2, _ = self.cross_attn(t2, t1, t1)
            t1 = self.attn_norm(t1 + attn_1)
            t2 = self.attn_norm(t2 + attn_2)
            cur1 = t1.transpose(1, 2).reshape(b, c, h, w)
            cur2 = t2.transpose(1, 2).reshape(b, c, h, w)

        diff = self.diff_proj(torch.cat([torch.abs(cur2 - cur1), cur2 - cur1, cur1 * cur2], dim=1))
        return cur1, cur2, diff


class SegFormerChangeDecoder(nn.Module):
    """Lightweight All-MLP + upsampling decoder consuming BI3 multi-scale difference maps."""

    def __init__(
        self,
        embed_dims: tuple[int, int, int, int] = (64, 128, 320, 512),
        decoder_dim: int = 256,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        self.proj_layers = nn.ModuleList(
            [nn.Conv2d(dim, decoder_dim, kernel_size=1) for dim in embed_dims]
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(decoder_dim * 4, decoder_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(16, decoder_dim), num_channels=decoder_dim),
            nn.GELU(),
        )
        self.classifier = nn.Sequential(
            nn.Conv2d(decoder_dim, decoder_dim // 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=decoder_dim // 2),
            nn.GELU(),
            nn.Conv2d(decoder_dim // 2, num_classes, kernel_size=1),
        )

    def forward(self, diff_features: Sequence[torch.Tensor], target_hw: tuple[int, int]) -> torch.Tensor:
        base_hw = diff_features[0].shape[-2:]
        upsampled = [
            F.interpolate(self.proj_layers[i](feat), size=base_hw, mode="bilinear", align_corners=False)
            for i, feat in enumerate(diff_features)
        ]
        fused = self.fuse(torch.cat(upsampled, dim=1))
        up = F.interpolate(fused, size=target_hw, mode="bilinear", align_corners=False)
        return self.classifier(up)


class ChangeCaptionTransformerDecoder(nn.Module):
    """Convolutional projection + compact Transformer decoder for change captioning."""

    def __init__(
        self,
        high_level_dim: int = 512,
        d_model: int = 256,
        vocab_size: int = len(DEFAULT_CAPTION_TOKENS),
        num_layers: int = 2,
        nhead: int = 4,
        max_len: int = 32,
        max_spatial_tokens: int = 256,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len

        self.visual_proj = nn.Sequential(
            nn.Conv2d(high_level_dim * 3, d_model, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(16, d_model), num_channels=d_model),
            nn.GELU(),
        )
        self.visual_pos = nn.Parameter(torch.zeros(1, max_spatial_tokens, d_model))
        nn.init.normal_(self.visual_pos, std=0.02)

        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.token_pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.normal_(self.token_pos, std=0.02)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.vocab_head = nn.Linear(d_model, vocab_size)

    def encode_visual_memory(
        self, f4_t1: torch.Tensor, f4_t2: torch.Tensor, d4: torch.Tensor
    ) -> torch.Tensor:
        proj = self.visual_proj(torch.cat([f4_t1, f4_t2, d4], dim=1))
        tokens = proj.flatten(2).transpose(1, 2)  # (B, H*W, d_model)
        seq_n = tokens.shape[1]
        return tokens + self.visual_pos[:, :seq_n, :]

    def forward(
        self,
        f4_t1: torch.Tensor,
        f4_t2: torch.Tensor,
        d4: torch.Tensor,
        tgt_token_ids: torch.Tensor,
        tgt_pad_id: int = 0,
    ) -> torch.Tensor:
        memory = self.encode_visual_memory(f4_t1, f4_t2, d4)
        seq_len = tgt_token_ids.shape[1]
        tgt_emb = self.token_embed(tgt_token_ids) + self.token_pos[:, :seq_len, :]
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=tgt_token_ids.device),
            diagonal=1,
        )
        pad_mask = tgt_token_ids == tgt_pad_id
        dec_out = self.decoder(
            tgt=tgt_emb,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=pad_mask,
        )
        return self.vocab_head(dec_out)

    @torch.no_grad()
    def generate(
        self,
        f4_t1: torch.Tensor,
        f4_t2: torch.Tensor,
        d4: torch.Tensor,
        *,
        bos_id: int,
        eos_id: int,
        max_len: int = 24,
    ) -> torch.Tensor:
        """Greedy autoregressive caption generation."""
        memory = self.encode_visual_memory(f4_t1, f4_t2, d4)
        batch_size = memory.shape[0]
        generated = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=memory.device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=memory.device)

        for _ in range(max_len - 1):
            seq_len = generated.shape[1]
            tgt_emb = self.token_embed(generated) + self.token_pos[:, :seq_len, :]
            causal_mask = torch.triu(
                torch.ones((seq_len, seq_len), dtype=torch.bool, device=memory.device),
                diagonal=1,
            )
            dec_out = self.decoder(tgt=tgt_emb, memory=memory, tgt_mask=causal_mask)
            next_logits = self.vocab_head(dec_out[:, -1, :])
            next_tok = next_logits.argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_tok], dim=1)
            finished |= next_tok.squeeze(-1) == eos_id
            if bool(finished.all()):
                break
        return generated


class ForestChatMCINet(nn.Module):
    """ForestChat MCI adaptation: Siamese MiT-B2 + BI3 + SegFormer + Captioner."""

    def __init__(
        self,
        *,
        in_channels: int = 6,
        embed_dims: tuple[int, int, int, int] = (64, 128, 320, 512),
        depths: tuple[int, int, int, int] = (3, 4, 6, 3),
        num_heads: tuple[int, int, int, int] = (1, 2, 5, 8),
        sr_ratios: tuple[int, int, int, int] = (8, 4, 2, 1),
        decoder_dim: int = 256,
        caption_dim: int = 256,
        vocab_size: int = len(DEFAULT_CAPTION_TOKENS),
        bi3_iterations: int = 2,
    ) -> None:
        super().__init__()
        self.encoder = MixTransformerB2Encoder(
            in_channels=in_channels,
            embed_dims=embed_dims,
            depths=depths,
            num_heads=num_heads,
            sr_ratios=sr_ratios,
        )
        self.bi3_modules = nn.ModuleList(
            [
                BI3Module(
                    channels=embed_dims[i],
                    num_iterations=bi3_iterations,
                    use_cross_attn=(i == 3),
                )
                for i in range(4)
            ]
        )
        self.seg_decoder = SegFormerChangeDecoder(
            embed_dims=embed_dims,
            decoder_dim=decoder_dim,
            num_classes=2,
        )
        self.caption_head = ChangeCaptionTransformerDecoder(
            high_level_dim=embed_dims[3],
            d_model=caption_dim,
            vocab_size=vocab_size,
        )

    def encode_and_interact(
        self, t1: torch.Tensor, t2: torch.Tensor
    ) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        feats_t1 = self.encoder(t1)
        feats_t2 = self.encoder(t2)
        diffs: list[torch.Tensor] = []
        last_f1 = feats_t1[-1]
        last_f2 = feats_t2[-1]
        for i in range(4):
            r1, r2, diff = self.bi3_modules[i](feats_t1[i], feats_t2[i])
            diffs.append(diff)
            if i == 3:
                last_f1, last_f2 = r1, r2
        return diffs, last_f1, last_f2, diffs[-1]

    def forward(
        self,
        t1: torch.Tensor,
        t2: torch.Tensor,
        tgt_token_ids: torch.Tensor | None = None,
        *,
        pad_id: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        diffs, f4_t1, f4_t2, d4 = self.encode_and_interact(t1, t2)
        seg_logits = self.seg_decoder(diffs, target_hw=t1.shape[-2:])
        cap_logits = (
            self.caption_head(f4_t1, f4_t2, d4, tgt_token_ids, tgt_pad_id=pad_id)
            if tgt_token_ids is not None
            else None
        )
        return seg_logits, cap_logits

    @torch.no_grad()
    def generate_captions(
        self,
        t1: torch.Tensor,
        t2: torch.Tensor,
        vocab: ChangeVocabulary,
        *,
        max_len: int = 24,
    ) -> tuple[torch.Tensor, list[str]]:
        diffs, f4_t1, f4_t2, d4 = self.encode_and_interact(t1, t2)
        seg_logits = self.seg_decoder(diffs, target_hw=t1.shape[-2:])
        tok_ids = self.caption_head.generate(
            f4_t1, f4_t2, d4, bos_id=vocab.bos_id, eos_id=vocab.eos_id, max_len=max_len
        )
        captions = [vocab.decode(row.tolist()) for row in tok_ids]
        return seg_logits, captions


class ForestChatTrainingConfig(BaseModel):
    """Two-stage Forest-Change training protocol configuration."""

    model_config = ConfigDict(frozen=True)

    stage1_max_epochs: int = Field(default=100, ge=1)
    stage1_early_stopping_patience: int = Field(default=10, ge=1)
    stage2_epochs: int = Field(default=20, ge=1)
    lr: float = Field(default=1e-4, gt=0.0)
    use_bf16: bool = True
    seed: int = 42


class ForestChatTrainingResult(BaseModel):
    """Summary metrics from Stage 1 and Stage 2 ForestChat training."""

    model_config = ConfigDict(frozen=True)

    stage1_epochs_ran: int
    stage1_early_stopped: bool
    best_stage1_composite_score: float
    best_stage1_miou: float
    best_stage1_bleu4: float
    stage2_final_miou: float
    stage2_final_bleu4: float
    backbone_frozen_in_stage2: bool


class ForestChatTrainer:
    """Two-stage trainer on 256x256 Forest-Change chips with bf16 autocast."""

    def __init__(
        self,
        model: ForestChatMCINet,
        vocab: ChangeVocabulary,
        config: ForestChatTrainingConfig | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.model = model
        self.vocab = vocab
        self.config = config or ForestChatTrainingConfig()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        set_deterministic_seed(self.config.seed)

    def _evaluate(self, val_loader: DataLoader[Any]) -> tuple[float, float]:
        self.model.eval()
        miou_scores: list[float] = []
        refs: list[list[str]] = []
        hyps: list[list[str]] = []
        with torch.no_grad():
            for t1, t2, mask, cap_ids in val_loader:
                t1 = t1.to(self.device)
                t2 = t2.to(self.device)
                mask = mask.to(self.device)
                with get_amp_autocast(self.device, use_bf16=self.config.use_bf16):
                    seg_logits, captions = self.model.generate_captions(t1, t2, self.vocab)
                miou_scores.append(compute_binary_miou(seg_logits.float(), mask))
                for ref_row, hyp_str in zip(cap_ids, captions, strict=True):
                    refs.append(self.vocab.decode(ref_row.tolist()).split())
                    hyps.append(hyp_str.split())
        mean_miou = float(sum(miou_scores) / max(1, len(miou_scores)))
        bleu4 = compute_bleu4(refs, hyps)
        return mean_miou, bleu4

    def train(
        self,
        train_loader: DataLoader[Any],
        val_loader: DataLoader[Any],
    ) -> ForestChatTrainingResult:
        """Execute Stage 1 (end-to-end) and Stage 2 (frozen backbone head fine-tuning)."""
        seg_criterion = nn.CrossEntropyLoss()
        cap_criterion = nn.CrossEntropyLoss(ignore_index=self.vocab.pad_id)

        # ---- Stage 1: End-to-End Adam (lr=1e-4), normalized CE losses, bf16 autocast ----
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.lr)
        seg_loss_scale: float | None = None
        cap_loss_scale: float | None = None

        best_composite = -1.0
        best_miou = 0.0
        best_bleu4 = 0.0
        best_state: dict[str, torch.Tensor] | None = None
        epochs_no_improve = 0
        early_stopped = False
        epochs_ran = 0

        for epoch in range(1, self.config.stage1_max_epochs + 1):
            epochs_ran = epoch
            self.model.train()
            for t1, t2, mask, cap_ids in train_loader:
                t1 = t1.to(self.device)
                t2 = t2.to(self.device)
                mask = mask.to(self.device)
                cap_ids = cap_ids.to(self.device)

                cap_in = cap_ids[:, :-1]
                cap_tgt = cap_ids[:, 1:]

                optimizer.zero_grad(set_to_none=True)
                with get_amp_autocast(self.device, use_bf16=self.config.use_bf16):
                    seg_logits, cap_logits = self.model(
                        t1, t2, cap_in, pad_id=self.vocab.pad_id
                    )
                    assert cap_logits is not None
                    seg_loss = seg_criterion(seg_logits.float(), mask.long())
                    cap_loss = cap_criterion(
                        cap_logits.float().reshape(-1, cap_logits.shape[-1]),
                        cap_tgt.reshape(-1),
                    )
                    if seg_loss_scale is None:
                        seg_loss_scale = max(float(seg_loss.detach().item()), 1e-4)
                    if cap_loss_scale is None:
                        cap_loss_scale = max(float(cap_loss.detach().item()), 1e-4)

                    # Normalized cross-entropy losses
                    total_loss = 0.5 * (seg_loss / seg_loss_scale) + 0.5 * (cap_loss / cap_loss_scale)

                total_loss.backward()
                optimizer.step()

            val_miou, val_bleu4 = self._evaluate(val_loader)
            composite = 0.5 * val_miou + 0.5 * val_bleu4
            if composite > best_composite + 1e-6:
                best_composite = composite
                best_miou = val_miou
                best_bleu4 = val_bleu4
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.config.stage1_early_stopping_patience:
                    early_stopped = True
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        # ---- Stage 2: Freeze Siamese backbone, fine-tune seg & caption heads independently ----
        for param in self.model.encoder.parameters():
            param.requires_grad_(False)
        backbone_frozen = all(not p.requires_grad for p in self.model.encoder.parameters())

        seg_params = list(self.model.bi3_modules.parameters()) + list(self.model.seg_decoder.parameters())
        cap_params = list(self.model.caption_head.parameters())
        seg_opt = torch.optim.Adam(seg_params, lr=self.config.lr * 0.5)
        cap_opt = torch.optim.Adam(cap_params, lr=self.config.lr * 0.5)

        for _ in range(self.config.stage2_epochs):
            self.model.train()
            self.model.encoder.eval()
            for t1, t2, mask, cap_ids in train_loader:
                t1 = t1.to(self.device)
                t2 = t2.to(self.device)
                mask = mask.to(self.device)
                cap_ids = cap_ids.to(self.device)

                # Step 2a: Independent segmentation head update
                seg_opt.zero_grad(set_to_none=True)
                with get_amp_autocast(self.device, use_bf16=self.config.use_bf16):
                    seg_logits, _ = self.model(t1, t2, tgt_token_ids=None)
                    seg_loss = seg_criterion(seg_logits.float(), mask.long())
                seg_loss.backward()
                seg_opt.step()

                # Step 2b: Independent captioning head update
                cap_opt.zero_grad(set_to_none=True)
                with get_amp_autocast(self.device, use_bf16=self.config.use_bf16):
                    with torch.no_grad():
                        _, f4_t1, f4_t2, d4 = self.model.encode_and_interact(t1, t2)
                    cap_logits = self.model.caption_head(
                        f4_t1.detach(), f4_t2.detach(), d4.detach(), cap_ids[:, :-1], tgt_pad_id=self.vocab.pad_id
                    )
                    cap_loss = cap_criterion(
                        cap_logits.float().reshape(-1, cap_logits.shape[-1]),
                        cap_ids[:, 1:].reshape(-1),
                    )
                cap_loss.backward()
                cap_opt.step()

        stage2_miou, stage2_bleu4 = self._evaluate(val_loader)
        return ForestChatTrainingResult(
            stage1_epochs_ran=epochs_ran,
            stage1_early_stopped=early_stopped,
            best_stage1_composite_score=round(best_composite, 4),
            best_stage1_miou=round(best_miou, 4),
            best_stage1_bleu4=round(best_bleu4, 4),
            stage2_final_miou=round(stage2_miou, 4),
            stage2_final_bleu4=round(stage2_bleu4, 4),
            backbone_frozen_in_stage2=backbone_frozen,
        )


# ---------------------------------------------------------------------------
# 2. Cloud-Penetrating SAR + Optical Fusion Branch (MultiEarth 2023)
# ---------------------------------------------------------------------------


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _AttentionGate(nn.Module):
    """Spatial attention gate for U-Net skip connections."""

    def __init__(self, f_g: int, f_l: int, f_int: int) -> None:
        super().__init__()
        self.w_g = nn.Conv2d(f_g, f_int, kernel_size=1, bias=True)
        self.w_x = nn.Conv2d(f_l, f_int, kernel_size=1, bias=True)
        self.psi = nn.Sequential(nn.ReLU(inplace=True), nn.Conv2d(f_int, 1, kernel_size=1), nn.Sigmoid())

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g_up = F.interpolate(self.w_g(g), size=x.shape[-2:], mode="bilinear", align_corners=False)
        attn = self.psi(g_up + self.w_x(x))
        return x * attn


class MultiEarthSAROpticalFusionNet(nn.Module):
    """Siamese Attention U-Net with multimodal temporal fusion (Sentinel-1 + Sentinel-2).

    Supports dynamic optical modality dropout during training and automatic >20% cloud
    routing to Sentinel-1 SAR during inference.
    """

    def __init__(
        self,
        *,
        optical_channels: int = 6,
        sar_channels: int = 2,
        base_channels: int = 32,
        optical_dropout_prob: float = 0.30,
        cloud_fallback_threshold_pct: float = 20.0,
    ) -> None:
        super().__init__()
        self.optical_dropout_prob = optical_dropout_prob
        self.cloud_fallback_threshold_pct = cloud_fallback_threshold_pct

        dims = (base_channels, base_channels * 2, base_channels * 4, base_channels * 8)
        self.opt_enc = nn.ModuleList(
            [
                _ConvBlock(optical_channels if i == 0 else dims[i - 1], dims[i])
                for i in range(4)
            ]
        )
        self.sar_enc = nn.ModuleList(
            [
                _ConvBlock(sar_channels if i == 0 else dims[i - 1], dims[i])
                for i in range(4)
            ]
        )
        self.pool = nn.MaxPool2d(2)

        # Temporal + Cross-modal fusion blocks at each scale (t1, t2, |t2 - t1|)
        self.opt_temporal_fuse = nn.ModuleList(
            [nn.Conv2d(dims[i] * 3, dims[i], kernel_size=1) for i in range(4)]
        )
        self.sar_temporal_fuse = nn.ModuleList(
            [nn.Conv2d(dims[i] * 3, dims[i], kernel_size=1) for i in range(4)]
        )
        self.modal_fuse = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(dims[i] * 2, dims[i], kernel_size=3, padding=1, bias=False),
                    nn.GroupNorm(num_groups=min(8, dims[i]), num_channels=dims[i]),
                    nn.GELU(),
                )
                for i in range(4)
            ]
        )

        # Attention U-Net decoder
        self.attn_gates = nn.ModuleList(
            [
                _AttentionGate(dims[3], dims[2], dims[2] // 2),
                _AttentionGate(dims[2], dims[1], dims[1] // 2),
                _AttentionGate(dims[1], dims[0], dims[0] // 2),
            ]
        )
        self.up_blocks = nn.ModuleList(
            [
                _ConvBlock(dims[3] + dims[2], dims[2]),
                _ConvBlock(dims[2] + dims[1], dims[1]),
                _ConvBlock(dims[1] + dims[0], dims[0]),
            ]
        )
        self.head = nn.Conv2d(dims[0], 2, kernel_size=1)

    def _encode_siamese_pyramid(
        self, blocks: nn.ModuleList, x: torch.Tensor
    ) -> list[torch.Tensor]:
        feats: list[torch.Tensor] = []
        cur = x
        for i, blk in enumerate(blocks):
            cur = blk(cur)
            feats.append(cur)
            if i < 3:
                cur = self.pool(cur)
        return feats

    def forward(
        self,
        t1_opt: torch.Tensor,
        t2_opt: torch.Tensor,
        t1_sar: torch.Tensor,
        t2_sar: torch.Tensor,
        *,
        cloud_cover_pct: torch.Tensor | None = None,
        force_sar_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(seg_logits, sar_only_routed_mask)``."""
        batch_size = t1_sar.shape[0]
        device = t1_sar.device

        if force_sar_only:
            sar_only = torch.ones(batch_size, dtype=torch.bool, device=device)
        elif cloud_cover_pct is not None:
            sar_only = cloud_cover_pct.to(device) > self.cloud_fallback_threshold_pct
        elif self.training and self.optical_dropout_prob > 0.0:
            sar_only = torch.rand(batch_size, device=device) < self.optical_dropout_prob
        else:
            sar_only = torch.zeros(batch_size, dtype=torch.bool, device=device)

        opt_gate = (~sar_only).to(t1_sar.dtype).view(batch_size, 1, 1, 1)

        # Mask optical inputs cleanly when routed to SAR so cloud-corrupted values never leak
        opt1_masked = t1_opt * opt_gate
        opt2_masked = t2_opt * opt_gate

        o1 = self._encode_siamese_pyramid(self.opt_enc, opt1_masked)
        o2 = self._encode_siamese_pyramid(self.opt_enc, opt2_masked)
        s1 = self._encode_siamese_pyramid(self.sar_enc, t1_sar)
        s2 = self._encode_siamese_pyramid(self.sar_enc, t2_sar)

        fused_scales: list[torch.Tensor] = []
        for i in range(4):
            ot = self.opt_temporal_fuse[i](torch.cat([o1[i], o2[i], torch.abs(o2[i] - o1[i])], dim=1))
            ot = ot * opt_gate
            st = self.sar_temporal_fuse[i](torch.cat([s1[i], s2[i], torch.abs(s2[i] - s1[i])], dim=1))
            fused_scales.append(self.modal_fuse[i](torch.cat([ot, st], dim=1)))

        x = fused_scales[3]
        for idx, skip_idx in enumerate((2, 1, 0)):
            skip = self.attn_gates[idx](x, fused_scales[skip_idx])
            x_up = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = self.up_blocks[idx](torch.cat([x_up, skip], dim=1))

        return self.head(x), sar_only


# ---------------------------------------------------------------------------
# 3. Deforestation Driver Attribution Classifier (ForestNet EfficientNet-B2 + FPN)
# ---------------------------------------------------------------------------


class SceneDataAugmentation(nn.Module):
    """Scene Data Augmentation: random rotation (90 deg), flip, and radiometric jitter."""

    def __init__(self, jitter_std: float = 0.05, gain_range: tuple[float, float] = (0.9, 1.1)) -> None:
        super().__init__()
        self.jitter_std = jitter_std
        self.gain_range = gain_range

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        out = x.clone()
        b = out.shape[0]
        for i in range(b):
            k = int(torch.randint(0, 4, (1,), device=out.device).item())
            if k > 0:
                out[i] = torch.rot90(out[i], k=k, dims=(-2, -1))
            if bool(torch.rand(1, device=out.device).item() < 0.5):
                out[i] = torch.flip(out[i], dims=[-1])
            if bool(torch.rand(1, device=out.device).item() < 0.5):
                out[i] = torch.flip(out[i], dims=[-2])

        gains = torch.empty((b, out.shape[1], 1, 1), device=out.device, dtype=out.dtype).uniform_(
            self.gain_range[0], self.gain_range[1]
        )
        noise = torch.randn_like(out) * self.jitter_std
        return out * gains + noise


class _SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention for EfficientNet MBConv."""

    def __init__(self, channels: int, se_ratio: float = 0.25) -> None:
        super().__init__()
        squeezed = max(4, int(channels * se_ratio))
        self.fc1 = nn.Conv2d(channels, squeezed, kernel_size=1)
        self.fc2 = nn.Conv2d(squeezed, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.adaptive_avg_pool2d(x, 1)
        w = F.silu(self.fc1(w))
        w = torch.sigmoid(self.fc2(w))
        return x * w


class _MBConvBlock(nn.Module):
    """Inverted residual MBConv block used in EfficientNet-B2."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        *,
        stride: int = 1,
        expand_ratio: int = 4,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        self.use_res = stride == 1 and in_ch == out_ch
        mid = in_ch * expand_ratio
        layers: list[nn.Module] = []
        if expand_ratio != 1:
            layers.extend(
                [
                    nn.Conv2d(in_ch, mid, kernel_size=1, bias=False),
                    nn.GroupNorm(num_groups=min(8, mid), num_channels=mid),
                    nn.SiLU(inplace=True),
                ]
            )
        layers.extend(
            [
                nn.Conv2d(
                    mid,
                    mid,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=kernel_size // 2,
                    groups=mid,
                    bias=False,
                ),
                nn.GroupNorm(num_groups=min(8, mid), num_channels=mid),
                nn.SiLU(inplace=True),
                _SEBlock(mid),
                nn.Conv2d(mid, out_ch, kernel_size=1, bias=False),
                nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + out if self.use_res else out


class EfficientNetB2Backbone(nn.Module):
    """EfficientNet-B2 multi-scale pyramid extractor (strides 4, 8, 16, 32)."""

    def __init__(
        self,
        in_channels: int = 6,
        stage_channels: tuple[int, int, int, int] = (24, 48, 120, 352),
    ) -> None:
        super().__init__()
        self.stage_channels = stage_channels
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(inplace=True),
            _MBConvBlock(32, 16, stride=1, expand_ratio=1, kernel_size=3),
        )
        self.stage2 = nn.Sequential(
            _MBConvBlock(16, stage_channels[0], stride=2, expand_ratio=4, kernel_size=3),
            _MBConvBlock(stage_channels[0], stage_channels[0], stride=1, expand_ratio=4, kernel_size=3),
        )
        self.stage3 = nn.Sequential(
            _MBConvBlock(stage_channels[0], stage_channels[1], stride=2, expand_ratio=4, kernel_size=5),
            _MBConvBlock(stage_channels[1], stage_channels[1], stride=1, expand_ratio=4, kernel_size=5),
        )
        self.stage4 = nn.Sequential(
            _MBConvBlock(stage_channels[1], stage_channels[2], stride=2, expand_ratio=4, kernel_size=3),
            _MBConvBlock(stage_channels[2], stage_channels[2], stride=1, expand_ratio=4, kernel_size=5),
        )
        self.stage5 = nn.Sequential(
            _MBConvBlock(stage_channels[2], stage_channels[3], stride=2, expand_ratio=4, kernel_size=5),
            _MBConvBlock(stage_channels[3], stage_channels[3], stride=1, expand_ratio=4, kernel_size=3),
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        c1 = self.stem(x)
        c2 = self.stage2(c1)  # /4
        c3 = self.stage3(c2)  # /8
        c4 = self.stage4(c3)  # /16
        c5 = self.stage5(c4)  # /32
        return [c2, c3, c4, c5]


class ForestNetDriverClassifier(nn.Module):
    """ForestNet FPN + EfficientNet-B2 driver attribution classifier with topo/climate fusion."""

    DRIVER_CLASSES: tuple[str, ...] = DRIVER_CLASSES

    def __init__(
        self,
        *,
        in_channels: int = 6,
        aux_dim: int = 7,
        fpn_dim: int = 128,
        num_classes: int = len(DRIVER_CLASSES),
        stage_channels: tuple[int, int, int, int] = (24, 48, 120, 352),
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.aux_dim = aux_dim
        self.num_classes = num_classes

        self.augment = SceneDataAugmentation()
        self.backbone = EfficientNetB2Backbone(in_channels=in_channels, stage_channels=stage_channels)

        self.lateral_convs = nn.ModuleList(
            [nn.Conv2d(ch, fpn_dim, kernel_size=1) for ch in stage_channels]
        )
        self.smooth_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(fpn_dim, fpn_dim, kernel_size=3, padding=1, bias=False),
                    nn.GroupNorm(num_groups=min(8, fpn_dim), num_channels=fpn_dim),
                    nn.GELU(),
                )
                for _ in range(4)
            ]
        )

        self.aux_encoder = nn.Sequential(
            nn.LayerNorm(aux_dim),
            nn.Linear(aux_dim, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(fpn_dim + 64, 128),
            nn.GELU(),
            nn.Linear(128, num_classes),
        )

    def forward(
        self,
        clearing_patch: torch.Tensor,
        aux_predictors: torch.Tensor,
        *,
        apply_augmentation: bool = True,
    ) -> torch.Tensor:
        """Classify direct deforestation drivers fusing visual FPN + topo/climatic features."""
        x = self.augment(clearing_patch) if (self.training and apply_augmentation) else clearing_patch
        c2, c3, c4, c5 = self.backbone(x)

        p5 = self.lateral_convs[3](c5)
        p4 = self.lateral_convs[2](c4) + F.interpolate(p5, size=c4.shape[-2:], mode="nearest")
        p3 = self.lateral_convs[1](c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")
        p2 = self.lateral_convs[0](c2) + F.interpolate(p3, size=c2.shape[-2:], mode="nearest")

        pyramids = [self.smooth_convs[i](p) for i, p in enumerate((p2, p3, p4, p5))]
        pooled_visual = sum(F.adaptive_avg_pool2d(p, 1).flatten(1) for p in pyramids) / len(pyramids)
        aux_embed = self.aux_encoder(aux_predictors)
        fused = torch.cat([pooled_visual, aux_embed], dim=-1)
        return self.classifier(fused)


# ---------------------------------------------------------------------------
# 4. Checkpoint Export & PydanticAI-Compatible Tool Wrapper Contracts
# ---------------------------------------------------------------------------


class Tier2CheckpointMetadata(BaseModel):
    """Pydantic v2 metadata schema stored alongside serialized PyTorch checkpoints."""

    model_config = ConfigDict(frozen=True)

    model_name: str
    architecture: Literal[
        "ForestChatMCINet",
        "MultiEarthSAROpticalFusionNet",
        "ForestNetDriverClassifier",
        "MiTB2UNetBaseline",
    ]
    model_kwargs: dict[str, Any] = Field(default_factory=dict)
    precision: Literal["bf16", "fp32"] = "bf16"
    seed: int = 42
    best_epoch: int = Field(default=0, ge=0)
    best_composite_score: float = 0.0
    metrics: dict[str, float] = Field(default_factory=dict)
    driver_classes: tuple[str, ...] = DRIVER_CLASSES
    weights_filename: str = "weights.pt"


class Tier2ToolInferenceOutput(BaseModel):
    """Structured Pydantic v2 output contract compatible with PydanticAI tool wrappers."""

    model_config = ConfigDict(frozen=True)

    plot_id: str
    change_mask_area_ha: float = Field(..., ge=0.0)
    change_fraction: float = Field(..., ge=0.0, le=1.0)
    change_caption: str
    sar_fusion_active: bool
    driver_class: str
    driver_probabilities: dict[str, float]
    miou_vs_baseline_delta: float | None = None
    checkpoint_version: str


def export_checkpoint(
    model: nn.Module,
    metadata: Tier2CheckpointMetadata,
    checkpoint_dir: str | Path,
) -> Path:
    """Export PyTorch state_dict and Pydantic v2 metadata.json for PydanticAI tools."""
    out_dir = Path(checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / metadata.weights_filename
    meta_path = out_dir / "metadata.json"

    torch.save(
        {
            "state_dict": model.state_dict(),
            "architecture": metadata.architecture,
            "model_kwargs": metadata.model_kwargs,
        },
        weights_path,
    )
    meta_path.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
    return out_dir


def load_checkpoint(
    model_factory: type[nn.Module] | Any,
    checkpoint_dir: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[nn.Module, Tier2CheckpointMetadata]:
    """Load PyTorch model weights and validated Tier2CheckpointMetadata."""
    in_dir = Path(checkpoint_dir)
    meta = Tier2CheckpointMetadata.model_validate_json((in_dir / "metadata.json").read_text(encoding="utf-8"))
    payload = torch.load(in_dir / meta.weights_filename, map_location=map_location, weights_only=True)
    model = model_factory(**meta.model_kwargs)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, meta


class Tier2InferenceService:
    """Deterministic bf16-capable inference wrapper exposing PydanticAI tool outputs."""

    def __init__(
        self,
        *,
        forestchat_model: ForestChatMCINet,
        sar_fusion_model: MultiEarthSAROpticalFusionNet,
        driver_model: ForestNetDriverClassifier,
        vocab: ChangeVocabulary | None = None,
        checkpoint_version: str = "tier2-v1",
        device: torch.device | None = None,
        use_bf16: bool = True,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.forestchat = forestchat_model.to(self.device).eval()
        self.sar_fusion = sar_fusion_model.to(self.device).eval()
        self.driver_model = driver_model.to(self.device).eval()
        self.vocab = vocab or ChangeVocabulary()
        self.checkpoint_version = checkpoint_version
        self.use_bf16 = use_bf16

    @classmethod
    def from_checkpoints(
        cls,
        forestchat_dir: str | Path,
        sar_fusion_dir: str | Path,
        driver_dir: str | Path,
        *,
        device: torch.device | None = None,
        use_bf16: bool = True,
    ) -> Tier2InferenceService:
        fc_model, fc_meta = load_checkpoint(ForestChatMCINet, forestchat_dir, map_location="cpu")
        sar_model, _ = load_checkpoint(MultiEarthSAROpticalFusionNet, sar_fusion_dir, map_location="cpu")
        drv_model, _ = load_checkpoint(ForestNetDriverClassifier, driver_dir, map_location="cpu")
        assert isinstance(fc_model, ForestChatMCINet)
        assert isinstance(sar_model, MultiEarthSAROpticalFusionNet)
        assert isinstance(drv_model, ForestNetDriverClassifier)
        return cls(
            forestchat_model=fc_model,
            sar_fusion_model=sar_model,
            driver_model=drv_model,
            checkpoint_version=fc_meta.model_name,
            device=device,
            use_bf16=use_bf16,
        )

    @staticmethod
    def _normalize_optical(opt_tensor: np.ndarray) -> torch.Tensor:
        # Take first 6 reflectance bands (B02..B12, excluding SCL) and scale [0, 10000] -> [0, 1]
        opt_6 = opt_tensor[:6].astype(np.float32) / 10_000.0
        return torch.from_numpy(np.clip(opt_6, 0.0, 1.5)).unsqueeze(0)

    @staticmethod
    def _normalize_sar(sar_tensor: np.ndarray | None, hw: tuple[int, int]) -> torch.Tensor:
        if sar_tensor is None:
            return torch.zeros((1, len(SAR_BANDS), hw[0], hw[1]), dtype=torch.float32)
        clean = np.nan_to_num(sar_tensor.astype(np.float32), nan=0.0) / 25.0
        return torch.from_numpy(clean).unsqueeze(0)

    @torch.no_grad()
    def predict_from_bundle(
        self,
        plot: PlotSubmission,
        bundle: AlignedChipBundle,
        *,
        aux_predictors: np.ndarray | Sequence[float] | None = None,
        miou_vs_baseline_delta: float | None = None,
    ) -> Tier2ToolInferenceOutput:
        """Run unified Tier 2 segmentation, captioning, SAR routing, and driver attribution."""
        hw = (bundle.chip_height, bundle.chip_width)
        t1_opt = self._normalize_optical(bundle.t1_optical).to(self.device)
        t2_opt = self._normalize_optical(bundle.t2_optical).to(self.device)
        t1_sar = self._normalize_sar(bundle.t1_sar, hw).to(self.device)
        t2_sar = self._normalize_sar(bundle.t2_sar, hw).to(self.device)
        cloud_pct = torch.tensor([bundle.cloud_cover_pct], dtype=torch.float32, device=self.device)

        aux_vec = (
            np.asarray(aux_predictors, dtype=np.float32)
            if aux_predictors is not None
            else np.array([250.0, 4.0, 0.0, 1.0, 2200.0, 26.5, 2.0], dtype=np.float32)
        )
        aux_t = torch.from_numpy(aux_vec).view(1, -1).to(self.device)

        with get_amp_autocast(self.device, use_bf16=self.use_bf16):
            fc_logits, captions = self.forestchat.generate_captions(t1_opt, t2_opt, self.vocab)
            sar_logits, sar_routed = self.sar_fusion(
                t1_opt, t2_opt, t1_sar, t2_sar, cloud_cover_pct=cloud_pct
            )
            drv_logits = self.driver_model(t2_opt, aux_t, apply_augmentation=False)

        use_sar_mask = bool(sar_routed[0].item())
        chosen_logits = sar_logits if use_sar_mask else fc_logits
        change_mask = (chosen_logits.float().argmax(dim=1)[0] == 1).cpu().numpy()

        pixel_ha = (bundle.resolution_m * bundle.resolution_m) / 10_000.0
        change_px = int(np.count_nonzero(change_mask))
        change_area_ha = round(change_px * pixel_ha, 4)
        change_fraction = round(change_px / max(1, change_mask.size), 6)

        drv_probs = torch.softmax(drv_logits.float(), dim=-1)[0].cpu().numpy()
        best_drv_idx = int(np.argmax(drv_probs))
        drv_prob_map = {
            name: round(float(prob), 6)
            for name, prob in zip(DRIVER_CLASSES, drv_probs, strict=True)
        }

        # Ensure OPTICAL_BANDS check remains consistent
        assert len(OPTICAL_BANDS) >= 6
        return Tier2ToolInferenceOutput(
            plot_id=plot.plot_id,
            change_mask_area_ha=change_area_ha,
            change_fraction=change_fraction,
            change_caption=captions[0] or "no forest change detected",
            sar_fusion_active=use_sar_mask,
            driver_class=DRIVER_CLASSES[best_drv_idx],
            driver_probabilities=drv_prob_map,
            miou_vs_baseline_delta=miou_vs_baseline_delta,
            checkpoint_version=self.checkpoint_version,
        )


def checkpoint_summary_json(checkpoint_dir: str | Path) -> str:
    """Read validated checkpoint metadata JSON string for tool diagnostics."""
    meta = Tier2CheckpointMetadata.model_validate_json(
        (Path(checkpoint_dir) / "metadata.json").read_text(encoding="utf-8")
    )
    return json.dumps(meta.model_dump(), indent=2)
