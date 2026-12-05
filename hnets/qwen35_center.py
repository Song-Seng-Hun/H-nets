# Reference-derived portions: chunked Gated DeltaNet Torch fallback, adapted
# from Hugging Face Transformers v5.3.0 (Qwen3.5).
# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0 for those portions;
# see ../LICENSES/Apache-2.0.txt and https://www.apache.org/licenses/LICENSE-2.0.
# Provided AS IS, without warranties or conditions of any kind.
# Changes: separate erase/write beta, head expansion and native stack integration.
# Project-owned additions: Copyright 2026 Song-Seng-Hun; root LICENSE applies.
"""
Qwen3.5-0.8B-Base Native Center Stack with Function-Preserving GDN-2 Upgrade.

Design goals:
  1. Step-0 Exact Equivalence: Native Qwen3.5 equations (zero-centered Qwen35RMSNorm,
     gated output RMSNorm, head-interleaved Gated GQA + Partial RoPE, chunked WY Gated
     DeltaNet) so pretrained weights load with 0% knowledge loss.
  2. Function-Preserving GDN-2 Upgrade: Adds a zero-initialized `delta_gamma` head to
     each GDN layer so write_beta = sigmoid(logit(beta) + delta_gamma(x)).
     At step 0, delta_gamma == 0 => write_beta == erase_beta (exact Qwen3.5 GDN).
     During training, delta_gamma opens to decouple erase vs write gates (3-gate GDN-2)
     inside the exact chunked WY solver.
  3. Flexible Layer Slicing: Supports contiguous 8L (0..7), split 8L (0..3 + 20..23),
     or full 24L (0..23), plus clean `freeze_backbone()` for 2-phase alignment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from hnets.model import HorizontalLatticeStream


@dataclass
class Qwen35CenterConfig:
    hidden_size: int = 1024
    intermediate_size: int = 3584
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    head_dim: int = 256
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 16
    full_attention_interval: int = 4
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 0.25
    chunk_size: int = 64
    layer_indices: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)
    enable_gdn2_gamma: bool = True
    use_grad_checkpoint: bool = False
    use_lattice: bool = False
    lattice_dim: int = 64

    def layer_type_for_src_idx(self, src_idx: int) -> str:
        return "full_attention" if (src_idx + 1) % self.full_attention_interval == 0 else "linear_attention"


class Qwen35RMSNorm(nn.Module):
    """Official Qwen3.5 zero-centered RMSNorm: norm(x) * (1.0 + weight)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = out * (1.0 + self.weight.float())
        return out.type_as(x)


class Qwen35RMSNormGated(nn.Module):
    """Official Qwen3.5 GDN output norm: standard (non-zero-centered) weight * silu(gate)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        h = self.weight * h.to(dtype)
        h = h * F.silu(gate.float())
        return h.to(dtype)


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def chunk_gated_delta_rule_gdn2(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta_erase: torch.Tensor,
    beta_write: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Exact chunked WY solver for Qwen3.5 Gated DeltaNet + 3-gate GDN-2 extension.

    Recurrence per step t (S shape [B, H, K, V]):
      S_t = exp(g_t) * S_{t-1} * (I - beta_erase_t * k_t k_t^T) + beta_write_t * k_t v_t^T
      y_t = S_t^T q_t

    When beta_write is None or beta_write == beta_erase, this is mathematically identical
    to transformers' `torch_chunk_gated_delta_rule(..., use_qk_l2norm_in_kernel=True)`.
    """
    if beta_write is None:
        beta_write = beta_erase

    # Arithmetic order follows the official Transformers v5.3.0 Torch fallback
    # (Qwen/HuggingFace, Apache-2.0); separate write beta is our GDN-2 extension.
    in_dtype = query.dtype
    B, T, Hk, Dk = key.shape
    Hv, Dv = value.shape[-2:]
    if Hk != Hv:
        query = query.repeat_interleave(Hv // Hk, dim=2)
        key = key.repeat_interleave(Hv // Hk, dim=2)
    query, key = _l2norm(query), _l2norm(key)
    q, k, v, b_er, b_wr, decay = [
        t.transpose(1, 2).contiguous().float()
        for t in (query, key, value, beta_erase, beta_write, g)
    ]
    C = chunk_size
    pad = (C - T % C) % C
    q, k, v = [F.pad(t, (0, 0, 0, pad)) for t in (q, k, v)]
    b_er, b_wr, decay = [F.pad(t, (0, pad)) for t in (b_er, b_wr, decay)]
    q = q * (Dk ** -0.5)
    k_er, v_wr = k * b_er.unsqueeze(-1), v * b_wr.unsqueeze(-1)
    q, k, v, k_er, v_wr = [t.reshape(B, Hv, -1, C, t.shape[-1]) for t in (q, k, v, k_er, v_wr)]
    decay = decay.reshape(B, Hv, -1, C).cumsum(dim=-1)
    upper = torch.triu(torch.ones(C, C, dtype=torch.bool, device=q.device), diagonal=0)
    decay_mask = ((decay.unsqueeze(-1) - decay.unsqueeze(-2)).tril().exp().float()).tril()
    inverse = -((k_er @ k.transpose(-1, -2)) * decay_mask).masked_fill(upper, 0)
    for row in range(1, C):
        left = inverse[..., row, :row].clone()
        sub = inverse[..., :row, :row].clone()
        inverse[..., row, :row] = left + (left.unsqueeze(-1) * sub).sum(-2)
    inverse = inverse + torch.eye(C, dtype=inverse.dtype, device=q.device)
    value = inverse @ v_wr
    k_decay = inverse @ (k_er * decay.exp().unsqueeze(-1))
    state = torch.zeros(B, Hv, Dk, Dv, device=q.device, dtype=value.dtype) if initial_state is None else initial_state.to(value)
    outputs = torch.zeros_like(value)
    future = torch.triu(torch.ones(C, C, dtype=torch.bool, device=q.device), diagonal=1)
    for i in range((T + pad) // C):
        qi, ki, vi = q[:, :, i], k[:, :, i], value[:, :, i]
        attn = (qi @ ki.transpose(-1, -2) * decay_mask[:, :, i]).masked_fill_(future, 0)
        update = vi - k_decay[:, :, i] @ state
        inter = (qi * decay[:, :, i, :, None].exp()) @ state
        outputs[:, :, i] = inter + attn @ update
        state = state * decay[:, :, i, -1, None, None].exp() + (
            ki * (decay[:, :, i, -1, None] - decay[:, :, i]).exp()[..., None]
        ).transpose(-1, -2) @ update
    out = outputs.reshape(B, Hv, -1, Dv)[:, :, :T].transpose(1, 2).contiguous().to(in_dtype)
    return out, (state if output_final_state else None)


class Qwen35GDN2Mixer(nn.Module):
    """Native Qwen3.5 Gated DeltaNet + optional zero-init `delta_gamma` (3-gate GDN-2)."""

    def __init__(self, cfg: Qwen35CenterConfig):
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.num_k_heads = cfg.linear_num_key_heads
        self.num_v_heads = cfg.linear_num_value_heads
        self.head_k_dim = cfg.linear_key_head_dim
        self.head_v_dim = cfg.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv_kernel_size = cfg.linear_conv_kernel_dim
        self.chunk_size = cfg.chunk_size
        self.enable_gdn2_gamma = cfg.enable_gdn2_gamma

        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
            bias=False,
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.norm = Qwen35RMSNormGated(self.head_v_dim, eps=cfg.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

        # Function-preserving GDN-2 upgrade: zero-init write-gate residual
        if self.enable_gdn2_gamma:
            self.delta_gamma = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
            nn.init.zeros_(self.delta_gamma.weight)
        else:
            self.delta_gamma = None

    def forward(self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if pad_mask is not None:
            x = x * pad_mask.unsqueeze(-1).to(x.dtype)
        B, T, _ = x.shape

        mixed_qkv = self.in_proj_qkv(x).transpose(1, 2)  # [B, C, T]
        mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, :T]).transpose(1, 2)

        q, k, v = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.view(B, T, self.num_k_heads, self.head_k_dim)
        k = k.view(B, T, self.num_k_heads, self.head_k_dim)
        v = v.view(B, T, self.num_v_heads, self.head_v_dim)

        z = self.in_proj_z(x).view(B, T, self.num_v_heads, self.head_v_dim)
        a = self.in_proj_a(x)
        b = self.in_proj_b(x)

        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())
        beta_erase = b.sigmoid()
        if self.delta_gamma is not None:
            beta_write = (b + self.delta_gamma(x).to(b.dtype)).sigmoid()
        else:
            beta_write = beta_erase

        core_out, _ = chunk_gated_delta_rule_gdn2(
            q, k, v, g, beta_erase, beta_write, chunk_size=self.chunk_size
        )
        core_out = self.norm(core_out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
        core_out = core_out.reshape(B, T, self.value_dim)
        return self.out_proj(core_out)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _build_partial_rope(
    seq_len: int,
    head_dim: int,
    partial_rotary_factor: float,
    theta: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    rot_dim = int(head_dim * partial_rotary_factor)
    inv_freq = 1.0 / (theta ** (torch.arange(0, rot_dim, 2, device=device, dtype=torch.float32) / rot_dim))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [T, rot_dim/2]
    emb = torch.cat((freqs, freqs), dim=-1)  # [T, rot_dim]
    return emb.cos().to(dtype), emb.sin().to(dtype)


class Qwen35FullAttnMixer(nn.Module):
    """Native Qwen3.5 Gated GQA Attention with head-interleaved Q/Gate, QK-Norm & Partial RoPE."""

    def __init__(self, cfg: Qwen35CenterConfig):
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = cfg.head_dim
        self.partial_rotary_factor = cfg.partial_rotary_factor
        self.rope_theta = cfg.rope_theta

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self.q_norm = Qwen35RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = Qwen35RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def forward(self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, _ = x.shape
        q_and_gate = self.q_proj(x).view(B, T, self.num_heads, self.head_dim * 2)
        q, gate = torch.chunk(q_and_gate, 2, dim=-1)
        gate = gate.reshape(B, T, self.num_heads * self.head_dim)

        q = self.q_norm(q).transpose(1, 2)  # [B, H, T, D]
        k = self.k_norm(self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = _build_partial_rope(
            T, self.head_dim, self.partial_rotary_factor, self.rope_theta, x.device, q.dtype
        )
        rot_dim = cos.shape[-1]
        cos_u, sin_u = cos[None, None, :, :], sin[None, None, :, :]
        q = torch.cat(((q[..., :rot_dim] * cos_u) + (_rotate_half(q[..., :rot_dim]) * sin_u), q[..., rot_dim:]), dim=-1)
        k = torch.cat(((k[..., :rot_dim] * cos_u) + (_rotate_half(k[..., :rot_dim]) * sin_u), k[..., rot_dim:]), dim=-1)

        if pad_mask is not None and not bool(pad_mask.all()):
            if self.num_kv_groups > 1:
                k = k.repeat_interleave(self.num_kv_groups, dim=1)
                v = v.repeat_interleave(self.num_kv_groups, dim=1)
            causal = torch.tril(torch.ones((T, T), device=x.device, dtype=torch.bool))
            key_valid = pad_mask.bool()[:, None, None, :]  # [B, 1, 1, T]
            attn_mask = causal[None, None, :, :] & key_valid
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1, enable_gqa=True)

        out = out.transpose(1, 2).contiguous().reshape(B, T, self.num_heads * self.head_dim)
        out = out * torch.sigmoid(gate)
        return self.o_proj(out)


class Qwen35MLP(nn.Module):
    def __init__(self, cfg: Qwen35CenterConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen35DecoderLayer(nn.Module):
    def __init__(self, cfg: Qwen35CenterConfig, src_layer_idx: int):
        super().__init__()
        self.src_layer_idx = src_layer_idx
        self.layer_type = cfg.layer_type_for_src_idx(src_layer_idx)
        self.input_layernorm = Qwen35RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen35GDN2Mixer(cfg)
            self.self_attn = None
        else:
            self.linear_attn = None
            self.self_attn = Qwen35FullAttnMixer(cfg)
        self.post_attention_layernorm = Qwen35RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = Qwen35MLP(cfg)
        self.lattice = HorizontalLatticeStream(cfg.hidden_size, cfg.lattice_dim) if cfg.use_lattice else None
        if self.lattice is not None:
            for film in (self.lattice.film_mixer, self.lattice.film_ffn):
                nn.init.zeros_(film.weight)
                nn.init.zeros_(film.bias)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        # SSOT lattice scan/modulation disables autocast and computes in FP32.
        if self.lattice is not None:
            self.lattice.float()
        return self

    def forward(self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None, dt_norm=None) -> torch.Tensor:
        r = self.lattice.compute_state(x, valid=pad_mask, dt_norm=dt_norm) if self.lattice is not None else None
        h = self.input_layernorm(x)
        if self.lattice is not None:
            h = self.lattice.modulate(h, r, "mixer")
        if self.linear_attn is not None:
            x = x + self.linear_attn(h, pad_mask=pad_mask)
        else:
            x = x + self.self_attn(h, pad_mask=pad_mask)
        h = self.post_attention_layernorm(x)
        if self.lattice is not None:
            h = self.lattice.modulate(h, r, "ffn")
        return x + self.mlp(h)


class Qwen35CenterStack(nn.Module):
    """
    Drop-in Center stack backed by Qwen3.5-0.8B-Base native layers + zero-init GDN-2 upgrade.

    Matches `HierarchicalHNetLM`'s center contract: `forward(x, pad_mask=None) -> (out, aux)`.
    """

    def __init__(self, cfg: Qwen35CenterConfig):
        super().__init__()
        self.cfg = cfg
        self.layers = nn.ModuleList([Qwen35DecoderLayer(cfg, idx) for idx in cfg.layer_indices])
        self.final_norm = Qwen35RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
        observed_ids: Optional[torch.Tensor] = None,
        byte_pos: Optional[torch.Tensor] = None,
        cum_ratio: float = 1.0,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        mask = valid if valid is not None else pad_mask
        if mask is not None:
            if mask.shape != x.shape[:2] or mask.dtype != torch.bool:
                raise ValueError("valid/pad_mask must be bool with shape (batch, length)")
            if bool((mask[:, 1:] & ~mask[:, :-1]).any()):
                # Interior/left padding must not consume conv/state/rotary positions.
                # The official reference only promises left/right padding semantics,
                # so compare these rows against reference runs on compacted inputs.
                rows = []
                for row in range(x.size(0)):
                    idx = mask[row].nonzero(as_tuple=True)[0]
                    values = x[row:row + 1].new_zeros(x[row:row + 1].shape)
                    if idx.numel():
                        h = self._run_layers(x[row:row + 1, idx], None,
                                             byte_pos[row:row + 1, idx] if byte_pos is not None else None, cum_ratio)
                        values = values.index_copy(1, idx, h)
                    rows.append(values)
                return torch.cat(rows, dim=0), {}
        return self._run_layers(x, mask, byte_pos, cum_ratio), {}

    def _run_layers(self, x, mask, byte_pos=None, cum_ratio=1.0):
        dt_norm = None
        if self.cfg.use_lattice:
            dt_norm = torch.ones(x.shape[:2], device=x.device, dtype=torch.float32)
            if byte_pos is not None:
                if byte_pos.shape != x.shape[:2]:
                    raise ValueError("byte_pos must have shape (batch, length)")
                dt = torch.cat((dt_norm[:, :1], (byte_pos[:, 1:] - byte_pos[:, :-1]).float().clamp_min(1.0)), dim=1)
                if mask is not None:
                    dt = torch.where(mask, dt, torch.ones_like(dt))
                dt_norm = torch.log1p(dt) / math.log1p(1.0 / max(cum_ratio, 1e-4))
        for layer in self.layers:
            if self.cfg.use_grad_checkpoint and self.training and torch.is_grad_enabled():
                x = checkpoint(layer, x, mask, dt_norm, use_reentrant=False)
            else:
                x = layer(x, pad_mask=mask, dt_norm=dt_norm)
        return self.final_norm(x)

    def freeze_backbone(self, freeze: bool = True, keep_gdn2_gamma_trainable: bool = True, keep_lattice_trainable: bool = True) -> Tuple[int, int]:
        """Freeze/unfreeze pretrained Qwen backbone while optionally keeping GDN-2 `delta_gamma` trainable."""
        n_frozen, n_train = 0, 0
        for name, p in self.named_parameters():
            if (keep_gdn2_gamma_trainable and "delta_gamma" in name) or (keep_lattice_trainable and ".lattice." in name):
                p.requires_grad = True
            else:
                p.requires_grad = not freeze
            if p.requires_grad:
                n_train += p.numel()
            else:
                n_frozen += p.numel()
        return n_frozen, n_train

    def load_from_qwen35_state_dict(
        self,
        src_sd: Dict[str, torch.Tensor],
        load_final_norm: bool = True,
    ) -> Dict[str, int]:
        """
        Copy exact matching weights from a Qwen3.5-0.8B-Base state_dict into this slice.
        Leaves zero-initialized `delta_gamma` heads untouched (step-0 exact identity).
        """
        loaded = 0
        missing: List[str] = []
        dst_sd = self.state_dict()

        # Detect prefix (`model.language_model.` vs `model.`)
        prefix = "model.language_model."
        if not any(k.startswith(prefix) for k in src_sd):
            prefix = "model."

        with torch.no_grad():
            for dst_idx, src_idx in enumerate(self.cfg.layer_indices):
                src_layer_prefix = f"{prefix}layers.{src_idx}."
                dst_layer_prefix = f"layers.{dst_idx}."
                for k, dst_t in dst_sd.items():
                    if not k.startswith(dst_layer_prefix):
                        continue
                    rel = k[len(dst_layer_prefix):]
                    if "delta_gamma" in rel or rel.startswith("lattice."):
                        continue
                    src_key = src_layer_prefix + rel
                    if src_key not in src_sd:
                        missing.append(src_key)
                        continue
                    src_t = src_sd[src_key]
                    if tuple(src_t.shape) != tuple(dst_t.shape):
                        raise ValueError(f"Shape mismatch for {src_key}: {tuple(src_t.shape)} != {tuple(dst_t.shape)}")
                    dst_t.copy_(src_t.to(device=dst_t.device, dtype=dst_t.dtype))
                    loaded += 1

            if load_final_norm:
                fn_key = f"{prefix}norm.weight"
                if fn_key in src_sd:
                    self.final_norm.weight.copy_(
                        src_sd[fn_key].to(device=self.final_norm.weight.device, dtype=self.final_norm.weight.dtype)
                    )
                    loaded += 1
                else:
                    missing.append(fn_key)

        if missing:
            raise KeyError(f"Missing expected Qwen3.5 keys ({len(missing)}): {missing[:5]}")
        return {"loaded_tensors": loaded, "num_layers": len(self.layers)}


def load_qwen35_center_from_safetensors(
    safetensors_path: str | Path,
    cfg: Optional[Qwen35CenterConfig] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[Qwen35CenterStack, Dict[str, int]]:
    """Stream-load only the selected layer slice from a local Qwen3.5 safetensors file."""
    from safetensors import safe_open

    cfg = cfg or Qwen35CenterConfig()
    model = Qwen35CenterStack(cfg).to(dtype=dtype)
    needed_prefixes = tuple(f"layers.{i}." for i in cfg.layer_indices)
    src_sd: Dict[str, torch.Tensor] = {}
    with safe_open(str(safetensors_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            if any(p in k for p in needed_prefixes) or k.endswith(".norm.weight") and "layers." not in k:
                src_sd[k] = f.get_tensor(k)
    info = model.load_from_qwen35_state_dict(src_sd)
    return model, info
