"""
Recursive N-Level H-Net x Stable GDN-2 Automatic Model Builder.

Builds 1-level, 2-level (e.g. 384->1024), 3-level (e.g. 384->768->1024 or
512->768->1024), or arbitrary N-level hierarchical U-Net language models from
simple configuration variables.

Key guarantees:
  - Byte-only priors (UTF-8 boundary guard, ScriptPrior, EngramRouterPrior) are
    attached strictly to Level 0 (byte level), never to higher semantic levels.
  - All higher levels propagate `valid_mask` so padded chunk slots never corrupt
    GDN-2 state, Attention, Router compression ratio, Ratio Loss, or SIGReg.
  - Reuses Arch v10 verified primitives: Stable GDN-2 (symmetric erasure,
    low-rank full gates, FP32 WY fixed-anchor island, Falcon enc-high key shift),
    Multi-head Dynamic-Query DepthAttnRes (D4), HeadwiseDechunk, and SIGReg+Decorr.
"""

from __future__ import annotations

import argparse
import math
from functools import lru_cache
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
if __package__:
    from .stream_accel import StreamingGraphMixin
else:
    from stream_accel import StreamingGraphMixin


# ---------------------------------------------------------------------------
# 1. Core Primitives (Arch v10 Verified)
# ---------------------------------------------------------------------------

def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    if cap <= 0.0:
        return x
    return cap * torch.tanh(x / cap)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        norm = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (norm * self.weight.float()).to(orig_dtype)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_mult: float = 8 / 3):
        super().__init__()
        hidden = int(dim * hidden_mult)
        hidden = ((hidden + 63) // 64) * 64
        self.w12 = nn.Linear(dim, hidden * 2, bias=False)
        self.w3 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class LowRankGate(nn.Module):
    def __init__(self, dim: int, rank: int = 64):
        super().__init__()
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=True)
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.normal_(self.up.weight, std=0.02)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


@lru_cache(maxsize=32)
def _gdn_wy_constants(chunk_size: int, device: torch.device):
    """Immutable, bounded constants; normal tensors even after cached inference.

    Blocking CPU-to-device copies finish initialization before another CUDA
    stream can reuse the cache. Constants never enter the model state_dict.
    """
    with torch.inference_mode(False), torch.no_grad():
        pos = torch.arange(chunk_size, device="cpu")
        block_strict = pos[None, :] >= pos[:, None]
        block_causal = pos[None, :] > pos[:, None]
        eye = torch.eye(chunk_size, device="cpu", dtype=torch.float32)
        return tuple(t.to(device, non_blocking=False) for t in (block_strict, block_causal, eye))


def _gdn_wy(q_f, k_f, e_f, v_tilde, log_alpha, C, initial=None):
    """Shared chunked WY recurrence, including a caller-owned initial state."""
    B, L, H, K = q_f.shape
    pad_len = (C - (L % C)) % C
    if pad_len > 0:
        q_f = F.pad(q_f, (0, 0, 0, 0, 0, pad_len))
        k_f = F.pad(k_f, (0, 0, 0, 0, 0, pad_len))
        e_f = F.pad(e_f, (0, 0, 0, 0, 0, pad_len))
        v_tilde = F.pad(v_tilde, (0, 0, 0, 0, 0, pad_len))
        log_alpha = F.pad(log_alpha, (0, 0, 0, 0, 0, pad_len))

    L_pad = q_f.size(1)
    num_chunks = L_pad // C

    q_c = q_f.transpose(1, 2).view(B, H, num_chunks, C, K)
    k_c = k_f.transpose(1, 2).view(B, H, num_chunks, C, K)
    e_c = e_f.transpose(1, 2).view(B, H, num_chunks, C, K)
    v_c = v_tilde.transpose(1, 2).view(B, H, num_chunks, C, K)

    block_strict, block_causal, eye = _gdn_wy_constants(C, q_f.device)

    la = log_alpha.transpose(1, 2).view(B, H, num_chunks, C, K)
    g = la.cumsum(dim=-2)
    g_anchor = -0.45 * C
    exp_pos = (g - g_anchor).exp()
    exp_neg = (g_anchor - g).exp()

    e_pos = e_c * exp_pos
    k_neg = k_c * exp_neg
    q_pos = q_c * exp_pos

    ek = torch.matmul(e_pos, k_neg.transpose(-1, -2))
    A = eye + ek.masked_fill(block_strict, 0.0)

    g_exp = g.exp()
    U = torch.linalg.solve_triangular(A, v_c, upper=False, unitriangular=True)
    W = torch.linalg.solve_triangular(A, e_c * g_exp, upper=False, unitriangular=True)

    qk_raw = torch.matmul(q_pos, k_neg.transpose(-1, -2))
    qk = qk_raw.masked_fill(block_causal, 0.0)
    q_scaled = q_c * g_exp
    del g_exp  # Autograd retains what backward needs; inference releases it here.
    g_end = g[..., -1:, :]
    k_decay_end = k_c * (g_end - g).clamp(min=-30.0, max=0.0).exp()
    chunk_decay = g_end.exp().transpose(-1, -2)

    S = q_f.new_zeros(B, H, K, K) if initial is None else initial
    outs = []
    for c in range(num_chunks):
        u_corr = U[:, :, c] - torch.matmul(W[:, :, c], S)
        out_c = torch.matmul(q_scaled[:, :, c], S) + torch.matmul(qk[:, :, c], u_corr)
        outs.append(out_c)
        S = chunk_decay[:, :, c] * S + torch.matmul(k_decay_end[:, :, c].transpose(-1, -2), u_corr)

    out = torch.cat(outs, dim=2)[:, :, :L, :]

    return out, S


class PurePyTorchGDN2(nn.Module):
    """Official Stable GDN-2 Chunk-wise WY (FP32 WY island, fixed-anchor strict causal)."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        chunk_size: int = 32,
        conv_kernel: int = 4,
        use_vres: bool = False,
        k_shift_mode: str = "none",
        gate_rank: int = 64,
        erasure_mode: str = "symmetric",
    ):
        super().__init__()
        assert dim % n_heads == 0, f"dim ({dim}) must be divisible by n_heads ({n_heads})"
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.chunk_size = chunk_size
        self.use_vres = use_vres
        self.k_shift_mode = k_shift_mode
        self.erasure_mode = erasure_mode

        self.qkv_proj = nn.Linear(dim, dim * 3, bias=False)
        self.conv_q = nn.Conv1d(dim, dim, kernel_size=conv_kernel, padding=conv_kernel - 1, groups=dim)
        self.conv_k = nn.Conv1d(dim, dim, kernel_size=conv_kernel, padding=conv_kernel - 1, groups=dim)
        self.conv_v = nn.Conv1d(dim, dim, kernel_size=conv_kernel, padding=conv_kernel - 1, groups=dim)

        rank = min(gate_rank, dim)
        self.decay_gate = LowRankGate(dim, rank)
        self.erase_gate = LowRankGate(dim, rank)
        self.write_gate = LowRankGate(dim, rank)

        self.out_gate = nn.Linear(dim, dim, bias=False)
        self.out_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        if use_vres:
            self.vres_logit = nn.Parameter(torch.full((n_heads,), -1.5))

    def _causal_conv(self, x: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
        L = x.size(1)
        y = conv(x.transpose(1, 2))[..., :L].transpose(1, 2)
        return F.silu(y)

    def forward_with_v(
        self,
        x: torch.Tensor,
        v0: Optional[torch.Tensor] = None,
        valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, D = x.shape
        H, K = self.n_heads, self.head_dim
        C = self.chunk_size
        orig_dtype = x.dtype

        if valid is not None:
            x = x * valid.unsqueeze(-1).to(x.dtype)

        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        q = self._causal_conv(q, self.conv_q).view(B, L, H, K)
        k = self._causal_conv(k, self.conv_k).view(B, L, H, K)
        v = self._causal_conv(v, self.conv_v).view(B, L, H, K)

        d_raw = self.decay_gate(x)
        e_raw = self.erase_gate(x)
        w_raw = self.write_gate(x)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            v_raw = v.float()
            if self.use_vres and v0 is not None:
                lam = torch.sigmoid(self.vres_logit.float()).view(1, 1, H, 1)
                v_f = (1.0 - lam) * v_raw + lam * v0
            else:
                v_f = v_raw

            q_f = F.normalize(q.float(), p=2, dim=-1, eps=1e-6) * (K ** -0.5)
            k_f = F.normalize(k.float(), p=2, dim=-1, eps=1e-6)
            if self.k_shift_mode != "none":
                k_prev = torch.cat([torch.zeros_like(k_f[:, :1]), k_f[:, :-1]], dim=1)
                half_h = H // 2
                if self.k_shift_mode == "high_half":
                    k_f = torch.cat([k_f[:, :, :half_h, :], k_prev[:, :, half_h:, :]], dim=2)
                elif self.k_shift_mode == "low_half":
                    k_f = torch.cat([k_prev[:, :, :half_h, :], k_f[:, :, half_h:, :]], dim=2)

            log_alpha = F.logsigmoid(d_raw.float()).clamp(min=-0.9).view(B, L, H, K)
            b_erase = torch.sigmoid(e_raw.float()).view(B, L, H, K)
            w_write = torch.sigmoid(w_raw.float()).view(B, L, H, K)

            if self.erasure_mode == "symmetric":
                k_f = torch.sqrt(b_erase.clamp(min=1e-8)) * k_f
                e_f = k_f
            else:
                e_f = b_erase * k_f
            v_tilde = w_write * v_f

            if valid is not None:
                vm = valid.float().view(B, L, 1, 1)
                k_f = k_f * vm
                e_f = e_f * vm
                v_tilde = v_tilde * vm
                log_alpha = log_alpha * vm

            out, _ = _gdn_wy(q_f, k_f, e_f, v_tilde, log_alpha, C)

        out = self.out_norm(out.to(orig_dtype)).transpose(1, 2).reshape(B, L, D)
        out = out * F.silu(self.out_gate(x))
        out = self.out_proj(out)
        if valid is not None:
            out = out * valid.unsqueeze(-1).to(out.dtype)
        return out, v_raw


class GDN2Block(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        chunk_size: int = 32,
        conv_kernel: int = 4,
        use_vres: bool = False,
        k_shift_mode: str = "none",
        gate_rank: int = 64,
        erasure_mode: str = "symmetric",
        ffn_mult: float = 8 / 3,
    ):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.gdn = PurePyTorchGDN2(
            dim, n_heads, chunk_size=chunk_size, conv_kernel=conv_kernel,
            use_vres=use_vres, k_shift_mode=k_shift_mode, gate_rank=gate_rank,
            erasure_mode=erasure_mode,
        )
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, hidden_mult=ffn_mult)
        self.use_grad_checkpoint = False

    def forward_with_v(
        self,
        x: torch.Tensor,
        v0: Optional[torch.Tensor] = None,
        valid: Optional[torch.Tensor] = None,
        lattice: Optional["HorizontalLatticeStream"] = None,
        dt_norm: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r = lattice.compute_state(x, valid=valid, dt_norm=dt_norm) if lattice is not None else None
        h1 = self.norm1(x)
        if r is not None:
            h1 = lattice.modulate(h1, r, "mixer")
        gdn_out, v_raw = self.gdn.forward_with_v(h1, v0, valid=valid)
        x = x + gdn_out
        h2 = self.norm2(x)
        if r is not None:
            h2 = lattice.modulate(h2, r, "ffn")
        if self.use_grad_checkpoint and self.training and torch.is_grad_enabled():
            x = x + checkpoint(self.ffn, h2, use_reentrant=False)
        else:
            x = x + self.ffn(h2)
        if valid is not None:
            x = x * valid.unsqueeze(-1).to(x.dtype)
        return x, v_raw


def _apply_rope(x: torch.Tensor, start: int = 0, *, positions=None) -> torch.Tensor:
    half = x.shape[-1] // 2
    freq = 10000.0 ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
    pos = torch.arange(start, start + x.shape[-2], device=x.device, dtype=torch.float32) if positions is None else positions.to(device=x.device,dtype=torch.float32)
    ang = pos[:, None] * freq[None, :]
    cos, sin = ang.cos()[None, None], ang.sin()[None, None]
    left, right = x.float().chunk(2, dim=-1)
    return torch.cat([left * cos - right * sin, left * sin + right * cos], dim=-1).to(x.dtype)


def _rebase_rope(keys: torch.Tensor, shifts) -> torch.Tensor:
    """Rotate already-positioned keys by a constant or per-key position delta."""
    delta = torch.full((keys.size(-2),),float(shifts),device=keys.device) if isinstance(shifts,int) else torch.as_tensor(shifts,device=keys.device)
    if delta.ndim!=1 or delta.numel()!=keys.size(-2):raise ValueError('one RoPE shift per retained key required')
    return _apply_rope(keys,positions=delta)


class CausalAttnBlock(nn.Module):
    """GQA Full Causal Attention + Q-Conv(k=3) + Learnable KV Sinks + V-blend + Gated Attn Output + SwiGLU."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        n_kv_heads: int,
        n_sinks: int = 4,
        ffn_mult: float = 8 / 3,
        v_mode: str = "vblend",   # "vblend" | "vshift" | "none"
        gate_mode: str = "elem",  # "elem" (Qwen3-Next) | "head" | "none"
    ):
        super().__init__()
        assert dim % n_heads == 0 and n_heads % n_kv_heads == 0
        if v_mode not in ("none", "vshift", "vblend"):
            raise ValueError(f"Unknown v_mode: {v_mode}")
        if gate_mode not in ("none", "head", "elem"):
            raise ValueError(f"Unknown gate_mode: {gate_mode}")
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.n_sinks = n_sinks
        self.v_mode = v_mode
        self.gate_mode = gate_mode

        self.norm1 = RMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.q_conv = nn.Conv1d(dim, dim, kernel_size=3, padding=2, groups=dim)
        kv_dim = n_kv_heads * self.head_dim
        self.k_proj = nn.Linear(dim, kv_dim, bias=False)
        self.v_proj = nn.Linear(dim, kv_dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        if gate_mode != "none":
            self.out_gate = nn.Linear(dim, n_heads if gate_mode == "head" else dim, bias=True)
            nn.init.normal_(self.out_gate.weight, std=0.01)
            nn.init.constant_(self.out_gate.bias, 1.5)  # sigmoid(1.5) ~ 0.82 gentle open start
        else:
            self.out_gate = None
        self.o_proj = nn.Linear(dim, dim, bias=False)

        if v_mode == "vblend":
            # Per-KV-head blend lambda = sigmoid(logit), init 0.5 -> (1-lam)*v_i + lam*v_{i+1}
            self.v_blend_logit = nn.Parameter(torch.zeros(1, n_kv_heads, 1, 1))

        if n_sinks > 0:
            self.sink_k = nn.Parameter(torch.randn(1, n_kv_heads, n_sinks, self.head_dim) * 0.02)
            self.sink_v = nn.Parameter(torch.zeros(1, n_kv_heads, n_sinks, self.head_dim))

        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, hidden_mult=ffn_mult)
        self.use_grad_checkpoint = False

    def forward(
        self,
        x: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
        lattice: Optional["HorizontalLatticeStream"] = None,
        dt_norm: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, M, D = x.shape
        H, Hkv, Hd, S = self.n_heads, self.n_kv_heads, self.head_dim, self.n_sinks

        if valid is not None:
            x = x * valid.unsqueeze(-1).to(x.dtype)

        r = lattice.compute_state(x, valid=valid, dt_norm=dt_norm) if lattice is not None else None
        xn = self.norm1(x)
        if r is not None:
            xn = lattice.modulate(xn, r, "mixer")
        q_full = F.silu(self.q_conv(self.q_proj(xn).transpose(1, 2))[..., :M].transpose(1, 2))
        q = _apply_rope(self.q_norm(q_full.view(B, M, H, Hd).transpose(1, 2)), 0)
        k = _apply_rope(self.k_norm(self.k_proj(xn).view(B, M, Hkv, Hd).transpose(1, 2)), 0)
        v = self.v_proj(xn).view(B, M, Hkv, Hd).transpose(1, 2)

        if self.v_mode != "none":
            if M > 1:
                v_next = torch.cat([v[:, :, 1:, :], torch.zeros_like(v[:, :, :1, :])], dim=2)
            else:
                v_next = torch.zeros_like(v)
            if self.v_mode == "vshift":
                v = v_next
            else:
                lam = torch.sigmoid(self.v_blend_logit.float()).to(v.dtype)
                v = (1.0 - lam) * v + lam * v_next

        if S > 0:
            k = torch.cat([self.sink_k.expand(B, -1, -1, -1).to(k.dtype), k], dim=2)
            v = torch.cat([self.sink_v.expand(B, -1, -1, -1).to(v.dtype), v], dim=2)

        if Hkv != H:
            rep = H // Hkv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        diag = -1 if self.v_mode != "none" else 0
        causal = torch.tril(torch.ones(M, M, device=x.device, dtype=torch.bool), diagonal=diag)
        if valid is not None:
            allowed = causal[None, None] & valid[:, None, None, :]
        else:
            allowed = causal[None, None].expand(B, 1, M, M)

        if S > 0:
            sink_vis = torch.ones(B, 1, M, S, device=x.device, dtype=torch.bool)
            allowed = torch.cat([sink_vis, allowed], dim=-1)

        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=0.0)
        if self.out_gate is not None:
            g = torch.sigmoid(self.out_gate(xn).float()).to(attended.dtype)
            if self.gate_mode == "head":
                attended = (attended.transpose(1, 2) * g.unsqueeze(-1)).reshape(B, M, D)
            else:
                attended = attended.transpose(1, 2).reshape(B, M, D) * g
        else:
            attended = attended.transpose(1, 2).reshape(B, M, D)
        x = x + self.o_proj(attended)
        h2 = self.norm2(x)
        if r is not None:
            h2 = lattice.modulate(h2, r, "ffn")
        if self.use_grad_checkpoint and self.training and torch.is_grad_enabled():
            x = x + checkpoint(self.ffn, h2, use_reentrant=False)
        else:
            x = x + self.ffn(h2)
        if valid is not None:
            x = x * valid.unsqueeze(-1).to(x.dtype)
        return x


class DepthAttnRes(nn.Module):
    """Round 11 D4: Multi-head L2-norm DepthAttnRes with dynamic token query + Depth P-Mem registers."""

    def __init__(
        self,
        dim: int,
        n_heads: int = 8,
        n_registers: int = 8,
        softcap_val: float = 15.0,
        dyn_rank: int = 32,
        delta_query: bool = False,
    ):
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.n_registers = n_registers
        self.softcap_val = softcap_val
        self.delta_query = delta_query

        self.log_beta = nn.Parameter(torch.full((n_heads,), math.log(math.expm1(4.0))))
        self.query = nn.Parameter(torch.zeros(n_heads, self.head_dim))
        self.q_norm = RMSNorm(dim)
        self.q_down = nn.Linear(dim, min(dyn_rank, dim), bias=False)
        self.q_up = nn.Linear(min(dyn_rank, dim), dim, bias=False)
        nn.init.normal_(self.q_down.weight, std=0.02)
        nn.init.zeros_(self.q_up.weight)

        if n_registers > 0:
            self.reg_keys = nn.Parameter(torch.randn(n_registers, n_heads, self.head_dim) * 0.02)
            self.reg_vals = nn.Parameter(torch.zeros(n_registers, n_heads, self.head_dim))

    def forward(self, history: List[torch.Tensor], valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, L, D = history[0].shape
        H, Hd = self.n_heads, self.head_dim
        orig_dtype = history[0].dtype

        with torch.amp.autocast(device_type=history[0].device.type, enabled=False):
            beta = F.softplus(self.log_beta.float()).clamp(min=0.5, max=24.0)
            hist = torch.stack(history, dim=0).float().view(-1, B, L, H, Hd)
            keys = F.normalize(hist, p=2, dim=-1, eps=1e-6)
            vals = hist

            h_src = (
                history[-1] - torch.stack(history[:-1], dim=0).mean(dim=0)
                if (self.delta_query and len(history) > 1)
                else history[-1]
            )
            h_cur = self.q_norm(h_src).float()
            q_dyn = F.linear(F.linear(h_cur, self.q_down.weight.float()), self.q_up.weight.float())
            q_tot = self.query.float().view(1, 1, H, Hd) + q_dyn.view(B, L, H, Hd)
            scores = torch.einsum("blhd,mblhd->mblh", q_tot, keys) * beta.view(1, 1, 1, H)

            if self.n_registers > 0:
                rk = F.normalize(self.reg_keys.float(), p=2, dim=-1, eps=1e-6)
                r_scores = torch.einsum("blhd,rhd->rblh", q_tot, rk) * beta.view(1, 1, 1, H)
                scores = torch.cat([scores, r_scores], dim=0)

            if self.softcap_val > 0.0:
                scores = softcap(scores, self.softcap_val)
            weights = F.softmax(scores, dim=0)
            m_hist = hist.size(0)
            out = torch.einsum("mblh,mblhd->blhd", weights[:m_hist], vals)
            if self.n_registers > 0:
                out = out + torch.einsum("rblh,rhd->blhd", weights[m_hist:], self.reg_vals.float())
            out = out.reshape(B, L, D)

        out = out.to(orig_dtype)
        if valid is not None:
            out = out * valid.unsqueeze(-1).to(out.dtype)
        return out


class LDMDepthController(nn.Module):
    """Linear Depth Memory (LDM, arXiv:2610.18809): exact FP32 Sherman-Morrison RLS across depth."""

    def __init__(self, dim: int, mem_slots: int = 4, has_write: bool = True):
        super().__init__()
        self.dim = dim
        self.mem_slots = mem_slots
        self.has_write = has_write
        self.q_norm = RMSNorm(dim)
        self.q_proj = nn.Linear(dim, mem_slots, bias=True)
        nn.init.normal_(self.q_proj.weight, std=0.01)
        nn.init.zeros_(self.q_proj.bias)
        if has_write:
            self.k_norm = RMSNorm(dim)
            self.k_proj = nn.Linear(dim, mem_slots, bias=True)
            nn.init.normal_(self.k_proj.weight, std=1.0 / math.sqrt(dim))
            nn.init.zeros_(self.k_proj.bias)
            self.lam_logit = nn.Parameter(torch.tensor(3.0))
        else:
            self.k_norm = None
            self.k_proj = None
            self.lam_logit = None

    def read(self, x: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            q = self.q_proj(self.q_norm(x).float())
            out = x.float() + torch.einsum("bldm,blm->bld", M, q)
        return out.to(orig_dtype)

    def write(
        self,
        v: torch.Tensor,
        M: torch.Tensor,
        P: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=v.device.type, enabled=False):
            vf = v.float()
            k = F.normalize(self.k_proj(self.k_norm(v).float()), p=2, dim=-1, eps=1e-6)
            lam = torch.sigmoid(self.lam_logit.float()).clamp(min=0.5, max=0.999)

            P_tilde = P / lam
            Pk = torch.einsum("blij,blj->bli", P_tilde, k)
            denom = (1.0 + (k * Pk).sum(dim=-1, keepdim=True)).clamp_min(1e-4)
            g = Pk / denom

            Mk = torch.einsum("bldm,blm->bld", M, k)
            M_new = M + (vf - Mk).unsqueeze(-1) * g.unsqueeze(-2)
            P_new = P_tilde - g.unsqueeze(-1) * Pk.unsqueeze(-2)
            P_new = 0.5 * (P_new + P_new.transpose(-1, -2))

            if valid is not None:
                vm = valid.float()
                M_new = M_new * vm[:, :, None, None]
                P_new = torch.where(vm[:, :, None, None] > 0.5, P_new, P)
        return M_new, P_new


def _parallel_affine_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact Hillis-Steele parallel prefix scan for r_t = a_t * r_{t-1} + b_t (r_{-1}=0)."""
    L = a.size(1)
    state = b
    coef = a
    stride = 1
    while stride < L:
        state = torch.cat([
            state[:, :stride],
            state[:, stride:] + coef[:, stride:] * state[:, :-stride],
        ], dim=1)
        coef = torch.cat([
            coef[:, :stride],
            coef[:, stride:] * coef[:, :-stride],
        ], dim=1)
        stride *= 2
    return state


class HorizontalLatticeStream(nn.Module):
    """Latent Lattice (arXiv:2611.21608) + Continuous-Time Liquid dt-aware persistence."""

    def __init__(self, dim: int, latent_dim: int = 64):
        super().__init__()
        self.dim = dim
        self.latent_dim = latent_dim
        self.in_norm = RMSNorm(dim)
        self.u_proj = nn.Linear(dim, latent_dim, bias=False)
        self.a_proj = nn.Linear(dim, latent_dim, bias=True)
        nn.init.normal_(self.a_proj.weight, std=0.02)
        nn.init.constant_(self.a_proj.bias, 2.0)  # sigmoid(2.0) ~ 0.88 persistence
        self.dt_gamma = nn.Parameter(torch.full((latent_dim,), 0.5))
        self.r_norm = RMSNorm(latent_dim)

        self.film_mixer = nn.Linear(latent_dim, dim * 2, bias=True)
        self.film_ffn = nn.Linear(latent_dim, dim * 2, bias=True)
        nn.init.normal_(self.film_mixer.weight, std=0.01)
        nn.init.zeros_(self.film_mixer.bias)
        nn.init.normal_(self.film_ffn.weight, std=0.01)
        nn.init.zeros_(self.film_ffn.bias)

    def compute_state(
        self,
        x: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
        dt_norm: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xn = self.in_norm(x).float()
            u = F.silu(self.u_proj(xn))
            log_a = F.logsigmoid(self.a_proj(xn)).clamp(min=-3.0)
            if dt_norm is not None:
                gamma = self.dt_gamma.float().clamp(0.0, 1.5).view(1, 1, -1)
                log_a = (log_a * dt_norm.unsqueeze(-1).pow(gamma)).clamp(min=-3.0)
            a = log_a.exp().clamp(min=0.05, max=0.995)
            b = (1.0 - a) * u
            if valid is not None:
                vm = valid.float().unsqueeze(-1)
                a = torch.where(vm > 0.5, a, torch.ones_like(a))
                b = b * vm
            r = self.r_norm(_parallel_affine_scan(a, b))
            if valid is not None:
                r = r * valid.float().unsqueeze(-1)
        return r

    def modulate(self, h_norm: torch.Tensor, r: torch.Tensor, which: str) -> torch.Tensor:
        layer = self.film_mixer if which == "mixer" else self.film_ffn
        with torch.amp.autocast(device_type=h_norm.device.type, enabled=False):
            gamma, beta = layer(r).chunk(2, dim=-1)
            out = h_norm.float() * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * torch.tanh(beta)
        return out.to(h_norm.dtype)


# ---------------------------------------------------------------------------
# 2. Routing, Byte Priors, Packing, Dechunking & Regularizers
# ---------------------------------------------------------------------------

def utf8_boundary_guard(observed_ids: torch.Tensor, p: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    eligible = ~((observed_ids >= 0x80) & (observed_ids <= 0xBF))
    eligible = torch.cat([torch.ones_like(eligible[:, :1]), eligible[:, 1:]], dim=1)
    return p * eligible, b * eligible


class DeterministicScriptPrior(nn.Module):
    def __init__(self, mask_id: int = 257):
        super().__init__()
        self.mask_id = mask_id
        lut = torch.full((258,), 8, dtype=torch.long)
        lut[0x80:0xC0] = 9
        for t in (9, 10, 13, 32):
            lut[t] = 0
        for t in range(33, 127):
            if 97 <= t <= 122:
                lut[t] = 1
            elif 65 <= t <= 90:
                lut[t] = 2
            elif 48 <= t <= 57:
                lut[t] = 3
            else:
                lut[t] = 4
        lut[0xE3] = 5
        lut[0xE4:0xEA] = 6
        lut[0xEA:0xEE] = 7
        self.register_buffer("script_lut", lut)
        self.weights = nn.Parameter(torch.tensor([0.9, 0.15, 1.1, -0.85, 0.5, 0.4], dtype=torch.float32))

    def forward(self, observed_ids: torch.Tensor) -> torch.Tensor:
        B, L = observed_ids.shape
        scr = self.script_lut[observed_ids.clamp(max=257)]
        is_start = (scr != 9) & (observed_ids != self.mask_id)
        valid = observed_ids != self.mask_id

        pos = torch.arange(L, device=observed_ids.device, dtype=torch.long).unsqueeze(0).expand(B, -1)
        start_pos = torch.where(is_start, pos, torch.zeros_like(pos))
        last_start, _ = start_pos.cummax(dim=1)
        prev_char_pos = torch.cat([torch.zeros(B, 1, device=observed_ids.device, dtype=torch.long), last_start[:, :-1]], dim=1)
        prev_scr = scr.gather(1, prev_char_pos)
        prev_valid = valid.gather(1, prev_char_pos)

        active = is_start & prev_valid
        active[:, 0] = False

        cur_coarse = torch.where(scr == 2, torch.ones_like(scr), scr)
        prev_coarse = torch.where(prev_scr == 2, torch.ones_like(prev_scr), prev_scr)

        ws_enter = active & (scr == 0) & (prev_scr != 0)
        ws_exit = active & (scr != 0) & (prev_scr == 0)
        script_change = active & (scr != 0) & (prev_scr != 0) & (cur_coarse != prev_coarse)
        is_cjk = (scr >= 5) & (scr <= 7)
        same_cjk = active & is_cjk & (scr == prev_scr)
        camel = active & (prev_scr == 1) & (scr == 2)
        punct_enter = active & (scr == 4) & (prev_scr != 4) & (prev_scr != 0)

        feats = torch.stack([ws_enter, ws_exit, script_change, same_cjk, camel, punct_enter], dim=-1).float()
        return (feats * self.weights.float()).sum(dim=-1)


class EngramRouterPrior(nn.Module):
    def __init__(self, num_buckets: int = 4096, mask_id: int = 257):
        super().__init__()
        self.num_buckets = num_buckets
        self.mask_id = mask_id
        self.table_2g = nn.Embedding(num_buckets, 1)
        self.table_3g = nn.Embedding(num_buckets, 1)
        nn.init.zeros_(self.table_2g.weight)
        nn.init.zeros_(self.table_3g.weight)

    def forward(self, observed_ids: torch.Tensor) -> torch.Tensor:
        x0 = observed_ids.long()
        length = x0.shape[1]
        x1 = F.pad(x0, (1, 0), value=256)[:, :length]
        x2 = F.pad(x0, (2, 0), value=256)[:, :length]

        h2 = (x1 * 263 + x0) % self.num_buckets
        h3 = ((x2 * 263 + x1) * 263 + x0) % self.num_buckets

        valid2 = (x0 != self.mask_id) & (x1 != self.mask_id) & (x0 < 258) & (x1 < 258)
        valid3 = valid2 & (x2 != self.mask_id) & (x2 < 258)

        s2 = self.table_2g(h2).squeeze(-1).float() * valid2.float()
        s3 = self.table_3g(h3).squeeze(-1).float() * valid3.float()
        return s2 + s3


class DynamicChunkRouter(nn.Module):
    """Valid-mask-aware dynamic chunking router (supports optional byte-level priors)."""

    def __init__(
        self,
        dim: int,
        target_ratio: float = 0.25,
        logit_cap: float = 15.0,
        is_byte_level: bool = False,
        use_utf8_guard: bool = True,
        use_script_prior: bool = True,
        use_engram_prior: bool = True,
        engram_buckets: int = 4096,
        mask_id: int = 257,
    ):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.hint_proj = nn.Linear(dim, 1, bias=True)
        self.cos_scale = nn.Parameter(torch.tensor(2.0))
        self.target_ratio = target_ratio
        self.boundary_threshold: float = 0.5
        self.logit_cap = logit_cap
        self.is_byte_level = is_byte_level
        self.use_utf8_guard = is_byte_level and use_utf8_guard

        self.script_prior = DeterministicScriptPrior(mask_id=mask_id) if (is_byte_level and use_script_prior) else None
        self.engram_prior = EngramRouterPrior(num_buckets=engram_buckets, mask_id=mask_id) if (is_byte_level and use_engram_prior) else None

    def forward(
        self,
        h: torch.Tensor,
        valid: torch.Tensor,
        observed_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, L, _ = h.shape
        q = F.normalize(self.q_proj(h).float(), p=2, dim=-1, eps=1e-6)
        k = F.normalize(self.k_proj(h).float(), p=2, dim=-1, eps=1e-6)
        k_prev = torch.cat([k[:, :1, :], k[:, :-1, :]], dim=1)
        dissim = 0.5 * (1.0 - (q * k_prev).sum(dim=-1))

        logit = self.cos_scale.float() * (dissim - 0.5) + self.hint_proj(h).float().squeeze(-1)
        if observed_ids is not None:
            if self.script_prior is not None:
                logit = logit + self.script_prior(observed_ids)
            if self.engram_prior is not None:
                logit = logit + self.engram_prior(observed_ids)
        if self.logit_cap > 0.0:
            logit = softcap(logit, self.logit_cap)

        p = torch.sigmoid(logit)
        # First token of each sequence is always a chunk boundary (if valid)
        p = torch.cat([valid[:, :1].float(), p[:, 1:]], dim=1)
        p = p * valid.float()

        b_hard = ((p >= self.boundary_threshold) & valid).float()
        b = (b_hard - p.detach() + p) * valid.float()

        if self.use_utf8_guard and observed_ids is not None:
            p, b = utf8_boundary_guard(observed_ids, p, b)
            p = p * valid.float()
            b = b * valid.float()

        return p, b


class OddResidualLift(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gain = nn.Parameter(torch.full((dim,), math.atanh(0.4)))

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        val = u.float()
        amp = 0.25 * torch.tanh(self.gain.float())
        return (val + amp * torch.tanh(val)).to(u.dtype)


class HeadwiseDechunk(nn.Module):
    """Parallel Hillis-Steele affine prefix scan dechunker (valid-mask safe)."""

    def __init__(self, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.refresh_logit = nn.Parameter(torch.full((n_heads,), math.log(3.0)))

    def forward(self, z_down: torch.Tensor, b: torch.Tensor, valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch, length, dim = z_down.shape
        z = z_down.float().reshape(batch, length, self.n_heads, dim // self.n_heads)
        refresh = torch.sigmoid(self.refresh_logit.float()).view(1, 1, -1, 1)
        gate = b.float().view(batch, length, 1, 1) * refresh
        a = torch.cat([torch.zeros_like(gate[:, :1]), 1.0 - gate[:, 1:]], dim=1)
        state = torch.cat([z[:, :1], gate[:, 1:] * z[:, 1:]], dim=1)
        stride = 1
        while stride < length:
            state = torch.cat([
                state[:, :stride],
                state[:, stride:] + a[:, stride:] * state[:, :-stride],
            ], dim=1)
            a = torch.cat([
                a[:, :stride],
                a[:, stride:] * a[:, :-stride],
            ], dim=1)
            stride *= 2
        out = state.reshape(batch, length, dim).to(z_down.dtype)
        if valid is not None:
            out = out * valid.unsqueeze(-1).to(out.dtype)
        return out


class SIGRegLoss(nn.Module):
    def __init__(self, num_slices: int = 256, num_knots: int = 17, t_max: float = 3.0):
        super().__init__()
        self.num_slices = num_slices
        t_full = torch.linspace(-t_max, t_max, num_knots)
        w_full = torch.exp(-0.5 * t_full.pow(2))
        w_full = w_full / w_full.sum()
        # Even symmetry: err(0) == 0, err(-t) == err(+t) -> keep only positive knots with 2*w (meta-device safe!)
        pos_start = (num_knots + 1) // 2
        t = t_full[pos_start:]
        weights = 2.0 * w_full[pos_start:]
        phi_target = torch.exp(-0.5 * t.pow(2))
        self.register_buffer("t", t)
        self.register_buffer("weights", weights)
        self.register_buffer("phi_target", phi_target)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        # Backward compatibility: convert legacy full-grid (e.g. 17-knot) buffers into positive-half (8-knot)
        tk, wk, pk = prefix + "t", prefix + "weights", prefix + "phi_target"
        if tk in state_dict and state_dict[tk].shape != self.t.shape:
            t_old = state_dict[tk]
            n_old = t_old.numel()
            pos_start = (n_old + 1) // 2
            if n_old - pos_start == self.t.numel():
                state_dict[tk] = t_old[pos_start:].to(dtype=self.t.dtype)
                if wk in state_dict and state_dict[wk].numel() == n_old:
                    state_dict[wk] = (2.0 * state_dict[wk][pos_start:]).to(dtype=self.weights.dtype)
                if pk in state_dict and state_dict[pk].numel() == n_old:
                    state_dict[pk] = state_dict[pk][pos_start:].to(dtype=self.phi_target.dtype)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.size(0) < 4:
            return z.new_zeros(())
        z_f = z.float()
        A = torch.randn(z_f.size(-1), self.num_slices, device=z.device, dtype=torch.float32)
        A = F.normalize(A, p=2, dim=0)
        u = z_f @ A
        tu = u.unsqueeze(-1) * self.t.view(1, 1, -1)
        cos_mean = torch.cos(tu).mean(dim=0)
        sin_mean = torch.sin(tu).mean(dim=0)
        err = (cos_mean - self.phi_target.unsqueeze(0)).pow(2) + sin_mean.pow(2)
        return (err * self.weights.unsqueeze(0)).sum(dim=-1).mean()


def bottleneck_decorr_loss(z: torch.Tensor) -> torch.Tensor:
    if z.size(0) < 4:
        return z.new_zeros(())
    with torch.amp.autocast(device_type=z.device.type, enabled=False):
        zf = z.float()
        mean = zf.mean(dim=0)
        mean_loss = mean.pow(2).mean()
        zc = zf - mean
        denom = max(1, zf.size(0) - 1)
        if zf.size(0) < zf.size(1):
            gram = (zc @ zc.T) / denom
            diag = zc.pow(2).sum(dim=0) / denom
            frob_sq = gram.pow(2).sum()
        else:
            cov = (zc.T @ zc) / denom
            diag = cov.diagonal()
            frob_sq = cov.pow(2).sum()
        var_loss = (diag - 1.0).pow(2).mean()
        off_sq = (frob_sq - diag.pow(2).sum()) / (zf.size(1) * (zf.size(1) - 1))
        return mean_loss + 0.25 * var_loss + 10.0 * off_sq


def ratio_balance_loss(p: torch.Tensor, b: torch.Tensor, target_ratio: float, valid: torch.Tensor) -> torch.Tensor:
    """Valid-only ratio balance loss (denominator is strictly valid tokens, never padded length)."""
    denom = valid.float().sum().clamp(min=1.0)
    N = 1.0 / max(target_ratio, 1e-4)
    F_actual = (b.detach().float() * valid.float()).sum() / denom
    G_prob = (p.float() * valid.float()).sum() / denom
    return (N / (N - 1.0)) * ((N - 1.0) * F_actual * G_prob + (1.0 - F_actual) * (1.0 - G_prob))


def pack_selected_chunks(
    z: torch.Tensor,
    b: torch.Tensor,
    valid: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    """Vectorized pack of selected valid tokens into dense (B, M_max, D) + inner valid mask."""
    B, L, D = z.shape
    selected = (b > 0.5) & valid
    empty_rows = ~selected.any(dim=1)
    if empty_rows.any():
        selected = selected.clone()
        selected[empty_rows, 0] = True

    counts = selected.sum(dim=1)  # [B]
    max_m = int(counts.max().item())
    pos_rank = selected.long().cumsum(dim=1) - 1
    row_idx, col_idx = selected.nonzero(as_tuple=True)
    dst_col = pos_rank[row_idx, col_idx]

    pad_indices = torch.zeros((B, max_m), device=z.device, dtype=torch.long)
    pad_indices[row_idx, dst_col] = col_idx

    inner_valid = torch.arange(max_m, device=z.device)[None, :] < counts[:, None]
    packed = z.gather(1, pad_indices.unsqueeze(-1).expand(-1, -1, D)) * inner_valid.unsqueeze(-1).to(z.dtype)
    packed_b = b.gather(1, pad_indices) * inner_valid.to(b.dtype)
    return packed, packed_b, (pad_indices, counts, inner_valid), inner_valid


def scatter_chunks_back(
    decoded: torch.Tensor,
    indices: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    outer_len: int,
) -> torch.Tensor:
    pad_indices, _, inner_valid = indices
    B, _, D = decoded.shape
    buf = decoded.new_zeros((B, outer_len, D))
    src = decoded * inner_valid.unsqueeze(-1).to(decoded.dtype)
    buf.scatter_add_(1, pad_indices.unsqueeze(-1).expand(-1, -1, D), src)
    return buf


# ---------------------------------------------------------------------------
# 3. Specification Dataclasses & Pattern Parser
# ---------------------------------------------------------------------------

def parse_layer_pattern(pattern: str) -> List[str]:
    """Parse compact block patterns like 'GGGA*2', 'GGGAGGGA', 'G3A1*2', 'A*4' into ['G', 'G', 'G', 'A', ...]."""
    raw = pattern.upper().replace(" ", "")
    if "*" in raw:
        body, mult = raw.split("*", 1)
        raw = body * int(mult)
    out: List[str] = []
    i = 0
    while i < len(raw):
        ch = raw[i]
        if ch not in ("G", "A"):
            raise ValueError(f"Invalid block symbol '{ch}' in pattern '{pattern}'. Use 'G' (GDN-2) or 'A' (Attn).")
        j = i + 1
        while j < len(raw) and raw[j].isdigit():
            j += 1
        count = int(raw[i + 1 : j]) if j > i + 1 else 1
        out.extend([ch] * count)
        i = j
    if not out:
        raise ValueError(f"Empty center_pattern: '{pattern}'")
    return out


@dataclass
class StageSpec:
    """Configuration for one outer/intermediate U-Net compression stage."""
    dim: int
    enc_layers: int = 2
    dec_layers: int = 2
    target_ratio: float = 0.25
    head_dim: int = 64
    gdn_chunk_size: int = 32
    conv_kernel: int = 4
    gate_rank: int = 64
    ffn_mult: float = 8 / 3
    skip_scale: float = 1.0
    skip_dropout: float = 0.1
    falcon_enc_shift: str = "high_half"  # Applied only on byte-level encoder by default
    aux_loss_scale: float = 1.0          # Preserves each stage's aux loss weight when adding levels


@dataclass
class CenterSpec:
    """Configuration for the innermost central LM block (GDN-2 + Full Causal Attn hybrid)."""
    dim: int
    pattern: str = "GGGA*2"  # e.g. GDN x6 + Attn x2 (3:1 hybrid)
    head_dim: int = 64
    kv_ratio: int = 4        # n_kv_heads = max(1, n_heads // kv_ratio)
    n_sinks: int = 4
    gdn_chunk_size: int = 32
    conv_kernel: int = 4
    gate_rank: int = 64
    gdn_ffn_mult: float = 8 / 3
    attn_ffn_mult: float = 1.5
    v_mode: str = "vblend"      # "vblend" | "vshift" | "none"
    attn_gate: str = "elem"     # "elem" (Qwen3-Next Gated Attn) | "head" | "none"
    depth_mode: str = "attnres" # "attnres" | "ldm" | "none"
    ldm_slots: int = 4
    use_lattice: bool = True    # Latent Lattice (arXiv:2611.21608) horizontal conditioning (Center only)
    lattice_dim: int = 64


@dataclass
class HierarchicalHNetConfig:
    """Top-level configuration that auto-assembles an arbitrary N-level H-Net x GDN-2 LM."""
    name: str = "custom"
    stages: Tuple[StageSpec, ...] = field(default_factory=tuple)
    center: CenterSpec = field(default_factory=lambda: CenterSpec(dim=1024))

    vocab_size: int = 258
    bos_id: int = 256
    mask_id: int = 257

    use_attnres: bool = True
    n_depth_regs: int = 8
    attnres_dyn_rank: int = 32
    attnres_delta_query: bool = False
    use_value_residual: bool = True

    lm_softcap: float = 30.0
    router_softcap: float = 15.0
    use_utf8_guard: bool = True
    use_script_prior: bool = True
    use_engram_router: bool = True
    engram_buckets: int = 4096

    ratio_loss_weight: float = 1.5
    sigreg_weight: float = 0.6
    sigreg_num_slices: int = 256
    decorr_weight: float = 0.05
    use_grad_checkpoint: bool = False

    @property
    def num_levels(self) -> int:
        return len(self.stages) + 1


def make_config(
    level_dims: Sequence[int],
    stage_layers: Sequence[int] | Sequence[Tuple[int, int]] = (),
    target_ratios: Sequence[float] = (),
    center_pattern: str = "GGGA*2",
    center_v_mode: str = "vblend",
    center_attn_gate: str = "elem",
    center_depth_mode: str = "attnres",
    ldm_slots: int = 4,
    center_use_lattice: bool = True,
    lattice_dim: int = 64,
    skip_scale: float = 1.0,
    head_dim: int = 64,
    name: str = "custom",
    **kwargs,
) -> HierarchicalHNetConfig:
    """
    Convenience builder from plain variables!

    Examples:
      # 2-level (384 -> 1024, 110M class):
      make_config(level_dims=[384, 1024], stage_layers=[2], target_ratios=[0.25], center_pattern="GGGA*2")

      # 3-level A (384 -> 768 -> 1024, 150M class, 1/4 x 1/3):
      make_config(level_dims=[384, 768, 1024], stage_layers=[2, 2], target_ratios=[0.25, 1/3], center_pattern="GGGA*2")

      # 3-level A (512 -> 768 -> 1024):
      make_config(level_dims=[512, 768, 1024], stage_layers=[2, 2], target_ratios=[0.25, 1/3], center_pattern="GGGA*2")
    """
    n_stages = len(level_dims) - 1
    assert n_stages >= 0, "level_dims must have at least 1 dimension"

    if not stage_layers:
        layer_pairs = [(2, 2)] * n_stages
    else:
        assert len(stage_layers) == n_stages, f"Expected {n_stages} stage_layers entries, got {len(stage_layers)}"
        layer_pairs = [
            (entry, entry) if isinstance(entry, int) else (entry[0], entry[1])
            for entry in stage_layers
        ]

    if not target_ratios:
        default_ratios = [0.25] + [1.0 / 3.0] * max(0, n_stages - 1)
        ratios = default_ratios[:n_stages]
    else:
        assert len(target_ratios) == n_stages, f"Expected {n_stages} target_ratios entries, got {len(target_ratios)}"
        ratios = list(target_ratios)

    stages = tuple(
        StageSpec(
            dim=level_dims[i],
            enc_layers=layer_pairs[i][0],
            dec_layers=layer_pairs[i][1],
            target_ratio=ratios[i],
            head_dim=head_dim,
            skip_scale=skip_scale,
            falcon_enc_shift="high_half" if i == 0 else "none",
        )
        for i in range(n_stages)
    )
    center = CenterSpec(
        dim=level_dims[-1],
        pattern=center_pattern,
        head_dim=head_dim,
        v_mode=center_v_mode,
        attn_gate=center_attn_gate,
        depth_mode=center_depth_mode,
        ldm_slots=ldm_slots,
        use_lattice=center_use_lattice,
        lattice_dim=lattice_dim,
    )
    return HierarchicalHNetConfig(name=name, stages=stages, center=center, **kwargs)


# ---------------------------------------------------------------------------
# 4. Recommended Presets (Gemini + Codex Consensus)
# ---------------------------------------------------------------------------

PRESETS: Dict[str, HierarchicalHNetConfig] = {
    # 2-level presets (L -> L/4)
    "2L_65M": make_config(
        name="2L_65M (384->768, G6+A2)",
        level_dims=[384, 768],
        stage_layers=[2],
        target_ratios=[0.25],
        center_pattern="GGGA*2",
    ),
    "2L_110M": make_config(
        name="2L_110M (384->1024, G6+A2) [Codex Pick]",
        level_dims=[384, 1024],
        stage_layers=[2],
        target_ratios=[0.25],
        center_pattern="GGGA*2",
    ),
    "2L_150M": make_config(
        name="2L_150M (512->1024, G8+A3)",
        level_dims=[512, 1024],
        stage_layers=[2],
        target_ratios=[0.25],
        center_pattern="GGGAGGGAGG A".replace(" ", ""),  # G3 A1 G3 A1 G2 A1 = G8 + A3
    ),
    # 3-level A presets (L -> L/4 -> L/12, Attn strictly in L3)
    "3L_150M_384": make_config(
        name="3L_150M (384->768->1024, 1/4 x 1/3, L3 G6+A2)",
        level_dims=[384, 768, 1024],
        stage_layers=[2, 2],
        target_ratios=[0.25, 1.0 / 3.0],
        center_pattern="GGGA*2",
    ),
    "3L_160M_512": make_config(
        name="3L_160M (512->768->1024, 1/4 x 1/3, L3 G6+A2)",
        level_dims=[512, 768, 1024],
        stage_layers=[2, 2],
        target_ratios=[0.25, 1.0 / 3.0],
        center_pattern="GGGA*2",
    ),
    # Fast local RTX 2060 6GB dev presets
    "2L_dev": make_config(
        name="2L_dev (128->256, G3+A1)",
        level_dims=[128, 256],
        stage_layers=[2],
        target_ratios=[0.25],
        center_pattern="GGGA",
        head_dim=32,
        sigreg_num_slices=64,
    ),
    "3L_dev": make_config(
        name="3L_dev (128->192->256, 1/4 x 1/3, L3 G3+A1)",
        level_dims=[128, 192, 256],
        stage_layers=[2, 2],
        target_ratios=[0.25, 1.0 / 3.0],
        center_pattern="GGGA",
        head_dim=32,
        sigreg_num_slices=64,
    ),
}


# ---------------------------------------------------------------------------
# 5. Recursive Stage & Central Hybrid LM Modules
# ---------------------------------------------------------------------------

def _run_gdn_stack(
    x: torch.Tensor,
    blocks: nn.ModuleList,
    attnres: Optional[nn.ModuleList],
    valid: torch.Tensor,
) -> torch.Tensor:
    history = [x]
    v0 = None
    for i, layer in enumerate(blocks):
        h_in = attnres[i](history, valid=valid) if attnres is not None else history[-1]
        h_out, v_raw = layer.forward_with_v(h_in, v0, valid=valid)
        if i == 0:
            v0 = v_raw
        history.append(h_out)
    return history[-1]


class CentralHybridLM(nn.Module):
    """Innermost central LM: GDN-2 and Full Causal Attention blocks."""
    def create_cuda_graph_runner(self, *, max_graph_entries=32, max_center_tokens=None):
        """Caller-owned inference cache; pass it explicitly to streaming methods."""
        from .stream_accel import CenterGraphRunner
        return CenterGraphRunner(self, max_graph_entries=max_graph_entries, max_center_tokens=max_center_tokens)

    def clear_cuda_graphs(self):
        for runner in tuple(getattr(self, '_cuda_graph_runners', ())): runner.clear()

    def __getstate__(self):
        state = self.__dict__.copy()
        for key in ('_cuda_graph_runners', '_cuda_graph_capture_lock', '_cuda_graph_capture_stream'):
            state.pop(key, None)
        return state

    def _apply(self, fn, recurse=True):
        self.clear_cuda_graphs()
        result = super()._apply(fn, recurse=recurse)
        stream = getattr(self, '_cuda_graph_capture_stream', None)
        if stream is not None and stream.device != next(self.parameters()).device:
            self._cuda_graph_capture_stream = None
        return result

    def __init__(self, spec: CenterSpec, cfg: HierarchicalHNetConfig):
        super().__init__()
        self.spec = spec
        self.symbols = parse_layer_pattern(spec.pattern)
        n_heads = spec.dim // spec.head_dim
        n_kv_heads = max(1, n_heads // spec.kv_ratio)
        while n_heads % n_kv_heads != 0:
            n_kv_heads -= 1

        self.blocks = nn.ModuleList()
        gdn_seen = 0
        for sym in self.symbols:
            if sym == "G":
                self.blocks.append(
                    GDN2Block(
                        spec.dim, n_heads, chunk_size=spec.gdn_chunk_size,
                        conv_kernel=spec.conv_kernel, use_vres=(cfg.use_value_residual and gdn_seen > 0),
                        k_shift_mode="none", gate_rank=spec.gate_rank,
                        erasure_mode="symmetric", ffn_mult=spec.gdn_ffn_mult,
                    )
                )
                gdn_seen += 1
            else:
                self.blocks.append(
                    CausalAttnBlock(
                        spec.dim, n_heads=n_heads, n_kv_heads=n_kv_heads,
                        n_sinks=spec.n_sinks, ffn_mult=spec.attn_ffn_mult,
                        v_mode=spec.v_mode, gate_mode=spec.attn_gate,
                    )
                )

        if spec.depth_mode not in ("attnres", "ldm", "none"):
            raise ValueError(f"Unknown center depth_mode: {spec.depth_mode}")
        effective_depth = spec.depth_mode if (cfg.use_attnres or spec.depth_mode == "ldm") else "none"
        self.depth_mode = effective_depth

        if effective_depth == "attnres":
            cap_val = cfg.router_softcap if cfg.router_softcap > 0 else 15.0
            self.attnres = nn.ModuleList([
                DepthAttnRes(
                    spec.dim, n_heads=n_heads, n_registers=cfg.n_depth_regs,
                    softcap_val=cap_val, dyn_rank=cfg.attnres_dyn_rank,
                    delta_query=cfg.attnres_delta_query,
                )
                for _ in self.symbols
            ])
            self.ldm = None
        elif effective_depth == "ldm":
            self.attnres = None
            n_blks = len(self.symbols)
            self.ldm = nn.ModuleList([
                LDMDepthController(spec.dim, mem_slots=spec.ldm_slots, has_write=(idx < n_blks - 1))
                for idx in range(n_blks)
            ])
        else:
            self.attnres = None
            self.ldm = None

        if spec.use_lattice:
            lat_dim = min(spec.lattice_dim, spec.dim)
            self.lattice = nn.ModuleList([
                HorizontalLatticeStream(spec.dim, latent_dim=lat_dim)
                for _ in self.symbols
            ])
        else:
            self.lattice = None
        self.out_norm = RMSNorm(spec.dim)

    def forward(
        self,
        x: torch.Tensor,
        valid: torch.Tensor,
        observed_ids: Optional[torch.Tensor] = None,
        byte_pos: Optional[torch.Tensor] = None,
        cum_ratio: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        # Strictly causal elapsed byte span dt_norm (past-only: pos[m] - pos[m-1])
        dt_norm: Optional[torch.Tensor] = None
        if self.lattice is not None:
            B, L, _ = x.shape
            if byte_pos is not None:
                if L > 1:
                    diffs = (byte_pos[:, 1:] - byte_pos[:, :-1]).float().clamp_min(1.0)
                    dt = torch.cat([torch.ones((B, 1), device=x.device, dtype=torch.float32), diffs], dim=1)
                else:
                    dt = torch.ones((B, L), device=x.device, dtype=torch.float32)
                dt = torch.where(valid, dt, torch.ones_like(dt))
                dt_norm = torch.log1p(dt) / math.log1p(1.0 / max(cum_ratio, 1e-4))
            else:
                dt_norm = torch.ones((B, L), device=x.device, dtype=torch.float32)

        if self.ldm is not None:
            B, L, D = x.shape
            m = self.spec.ldm_slots
            M = torch.zeros((B, L, D, m), device=x.device, dtype=torch.float32)
            P = torch.eye(m, device=x.device, dtype=torch.float32).view(1, 1, m, m).expand(B, L, m, m).clone()
            v0 = None
            for i, (sym, blk, ctrl) in enumerate(zip(self.symbols, self.blocks, self.ldm)):
                lat = self.lattice[i] if self.lattice is not None else None
                h_in = ctrl.read(x, M) * valid.unsqueeze(-1).to(x.dtype)
                if sym == "G":
                    h_out, v_raw = blk.forward_with_v(h_in, v0, valid=valid, lattice=lat, dt_norm=dt_norm)
                    if v0 is None:
                        v0 = v_raw
                else:
                    h_out = blk(h_in, valid=valid, lattice=lat, dt_norm=dt_norm)
                v_delta = (h_out - h_in) * valid.unsqueeze(-1).to(h_out.dtype)
                x = (x + v_delta) * valid.unsqueeze(-1).to(x.dtype)
                if ctrl.has_write:
                    M, P = ctrl.write(v_delta, M, P, valid=valid)
            out = self.out_norm(x) * valid.unsqueeze(-1).to(x.dtype)
            return out, {}

        history = [x]
        v0 = None
        for i, (sym, blk) in enumerate(zip(self.symbols, self.blocks)):
            lat = self.lattice[i] if self.lattice is not None else None
            h_in = self.attnres[i](history, valid=valid) if self.attnres is not None else history[-1]
            if sym == "G":
                h_out, v_raw = blk.forward_with_v(h_in, v0, valid=valid, lattice=lat, dt_norm=dt_norm)
                if v0 is None:
                    v0 = v_raw
            else:
                h_out = blk(h_in, valid=valid, lattice=lat, dt_norm=dt_norm)
            history.append(h_out)
        out = self.out_norm(history[-1])
        out = out * valid.unsqueeze(-1).to(out.dtype)
        return out, {}


class HNetStage(StreamingGraphMixin,nn.Module):
    """One recursive U-Net level: GDN-2 Enc -> Router -> Pack -> inner_module -> Scatter -> Dechunk -> GDN-2 Dec."""

    def __init__(
        self,
        level_idx: int,
        spec: StageSpec,
        inner_dim: int,
        inner_module: nn.Module,
        cfg: HierarchicalHNetConfig,
    ):
        super().__init__()
        self.level_idx = level_idx
        self.spec = spec
        self.inner_dim = inner_dim
        self.inner = inner_module
        self.cfg = cfg

        n_heads = spec.dim // spec.head_dim
        is_byte_level = level_idx == 0

        self.encoder = nn.ModuleList([
            GDN2Block(
                spec.dim, n_heads, chunk_size=spec.gdn_chunk_size, conv_kernel=spec.conv_kernel,
                use_vres=(cfg.use_value_residual and i > 0),
                k_shift_mode=spec.falcon_enc_shift if is_byte_level else "none",
                gate_rank=spec.gate_rank, erasure_mode="symmetric", ffn_mult=spec.ffn_mult,
            )
            for i in range(spec.enc_layers)
        ])
        self.enc_norm = RMSNorm(spec.dim)

        self.router = DynamicChunkRouter(
            spec.dim,
            target_ratio=spec.target_ratio,
            logit_cap=cfg.router_softcap,
            is_byte_level=is_byte_level,
            use_utf8_guard=cfg.use_utf8_guard,
            use_script_prior=cfg.use_script_prior,
            use_engram_prior=cfg.use_engram_router,
            engram_buckets=cfg.engram_buckets,
            mask_id=cfg.mask_id,
        )

        self.up_proj = nn.Linear(spec.dim, inner_dim, bias=False)
        self.bottleneck_lift = OddResidualLift(inner_dim)
        self.bottleneck_norm = RMSNorm(inner_dim)
        self.down_proj = nn.Linear(inner_dim, spec.dim, bias=False)
        self.dechunk = HeadwiseDechunk(n_heads)

        self.skip_dropout = nn.Dropout(spec.skip_dropout)
        self.skip_proj = nn.Linear(spec.dim, spec.dim, bias=False)

        self.decoder = nn.ModuleList([
            GDN2Block(
                spec.dim, n_heads, chunk_size=spec.gdn_chunk_size, conv_kernel=spec.conv_kernel,
                use_vres=(cfg.use_value_residual and i > 0), k_shift_mode="none",
                gate_rank=spec.gate_rank, erasure_mode="symmetric", ffn_mult=spec.ffn_mult,
            )
            for i in range(spec.dec_layers)
        ])
        self.dec_norm = RMSNorm(spec.dim)

        if cfg.use_attnres:
            cap_val = cfg.router_softcap if cfg.router_softcap > 0 else 15.0
            self.enc_attnres = nn.ModuleList([
                DepthAttnRes(
                    spec.dim, n_heads=n_heads, n_registers=cfg.n_depth_regs,
                    softcap_val=cap_val, dyn_rank=cfg.attnres_dyn_rank,
                    delta_query=cfg.attnres_delta_query,
                )
                for _ in range(spec.enc_layers)
            ])
            self.dec_attnres = nn.ModuleList([
                DepthAttnRes(
                    spec.dim, n_heads=n_heads, n_registers=cfg.n_depth_regs,
                    softcap_val=cap_val, dyn_rank=cfg.attnres_dyn_rank,
                    delta_query=cfg.attnres_delta_query,
                )
                for _ in range(spec.dec_layers)
            ])
        else:
            self.enc_attnres = None
            self.dec_attnres = None

        self.sigreg = SIGRegLoss(num_slices=cfg.sigreg_num_slices)

    def forward(
        self,
        x: torch.Tensor,
        valid: torch.Tensor,
        observed_ids: Optional[torch.Tensor] = None,
        byte_pos: Optional[torch.Tensor] = None,
        cum_ratio: float = 1.0,
        compute_aux: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        # 1. Outer encoder at current resolution
        h = _run_gdn_stack(x, self.encoder, self.enc_attnres, valid=valid)
        h = self.enc_norm(h) * valid.unsqueeze(-1).to(h.dtype)

        # 2. Dynamic chunk routing (valid-mask aware; byte priors only at level 0)
        byte_ids = observed_ids if self.level_idx == 0 else None
        p, b = self.router(h, valid=valid, observed_ids=byte_ids)

        # 3. Project & pack selected valid chunks (+ propagate causal byte positions)
        z_inner_all = self.bottleneck_norm(self.bottleneck_lift(self.up_proj(h)))
        packed, packed_b, indices, inner_valid = pack_selected_chunks(z_inner_all, b, valid)

        if byte_pos is None:
            byte_pos = torch.arange(h.size(1), device=h.device, dtype=torch.long).unsqueeze(0).expand(h.size(0), -1)
        pad_indices, counts, _ = indices
        last_valid_idx = pad_indices.gather(1, (counts - 1).clamp(min=0).unsqueeze(1))
        safe_idx = torch.where(inner_valid, pad_indices, last_valid_idx)
        inner_pos = byte_pos.gather(1, safe_idx)

        # 4. Bottleneck regularization strictly on selected valid chunks
        if compute_aux:
            z_chunks = (packed * packed_b.unsqueeze(-1))[inner_valid]
            sigreg_loss = self.sigreg(z_chunks)
            decorr_loss = bottleneck_decorr_loss(z_chunks) if self.cfg.decorr_weight > 0.0 else h.new_zeros(())
            r_loss = ratio_balance_loss(p, b, self.spec.target_ratio, valid)
            actual_ratio = (b.detach().float() * valid.float()).sum() / valid.float().sum().clamp(min=1.0)

        # 5. Recurse into inner stage or central LM
        inner_kwargs = {"compute_aux": compute_aux} if isinstance(self.inner, HNetStage) else {}
        inner_out, inner_metrics = self.inner(
            packed,
            valid=inner_valid,
            observed_ids=None,
            byte_pos=inner_pos,
            cum_ratio=cum_ratio * self.spec.target_ratio,
            **inner_kwargs,
        )

        # 6. Scatter back & dechunk to current resolution
        scattered = scatter_chunks_back(inner_out, indices, outer_len=h.size(1))
        down_in = torch.where(((b > 0.5) & valid).unsqueeze(-1), scattered, z_inner_all)
        z_down = self.down_proj(down_in) * valid.unsqueeze(-1).to(h.dtype)
        h_dechunk = self.dechunk(z_down, b, valid=valid)

        if self.spec.skip_scale > 0.0:
            h_dec = h_dechunk + self.spec.skip_scale * self.skip_proj(self.skip_dropout(h))
        else:
            h_dec = h_dechunk
        h_dec = h_dec * valid.unsqueeze(-1).to(h_dec.dtype)

        # 7. Outer decoder at current resolution
        h_dec = _run_gdn_stack(h_dec, self.decoder, self.dec_attnres, valid=valid)
        h_dec = self.dec_norm(h_dec) * valid.unsqueeze(-1).to(h_dec.dtype)

        metrics = dict(inner_metrics)
        if compute_aux:
            tag = f"L{self.level_idx + 1}"
            metrics[f"{tag}_ratio"] = actual_ratio
            metrics[f"{tag}_ratio_loss"] = r_loss
            metrics[f"{tag}_sigreg_loss"] = sigreg_loss
            metrics[f"{tag}_decorr_loss"] = decorr_loss
            metrics[f"{tag}_inner_len"] = inner_valid.float().sum(dim=1).mean()
        return h_dec, metrics


def _utf8_advance(state: Tuple[int, int, int], token: int):
    """RFC 3629 DFA: remaining continuations and next-byte interval, or invalid."""
    need, lo, hi = state
    if need:
        return (need - 1, 0x80, 0xbf) if lo <= token <= hi else None
    if 0 <= token <= 0x7f:
        return (0, 0x80, 0xbf)
    if 0xc2 <= token <= 0xdf:
        return (1, 0x80, 0xbf)
    if 0xe0 <= token <= 0xef:
        return (2, 0xa0 if token == 0xe0 else 0x80, 0x9f if token == 0xed else 0xbf)
    if 0xf0 <= token <= 0xf4:
        return (3, 0x90 if token == 0xf0 else 0x80, 0x8f if token == 0xf4 else 0xbf)
    return None


def _sample_generation(logits, temperature, min_p, states, remaining, allow_control_ids=()):
    scores = logits.float()
    if states is not None:
        # The tiny DFA is CPU metadata; only one mask transfer per generation step.
        allowed = torch.zeros(scores.shape, dtype=torch.bool, device='cpu')
        for row, (need, lo, hi) in enumerate(states):
            if need:
                allowed[row, lo:hi + 1] = True
            else:
                allowed[row, :0x80] = True
                if allow_control_ids: allowed[row, list(allow_control_ids)] = True
                if remaining >= 2:
                    allowed[row, 0xc2:0xe0] = True
                if remaining >= 3:
                    allowed[row, 0xe0:0xf0] = True
                if remaining >= 4:
                    allowed[row, 0xf0:0xf5] = True
        scores = scores.masked_fill(~allowed.to(scores.device), -torch.inf)
    if temperature <= 0.:
        return scores.argmax(dim=-1, keepdim=True)
    scores = scores / temperature
    if min_p > 0.:
        # softmax ratios equal exp(logit - max), avoiding a second normalization.
        cutoff = scores.amax(dim=-1, keepdim=True) + math.log(min_p)
        scores = scores.masked_fill(scores < cutoff, -torch.inf)
    return torch.multinomial(F.softmax(scores, dim=-1), num_samples=1)


@dataclass(frozen=True)
class StreamingState:
    """Caller-owned per-row state; None/reset_mask begins a new document.

    Treat nested tensors/dicts as immutable. State keeps its autograd graph until
    the caller detaches it for TBPTT; do not reuse it after replacing weights.
    """
    rows: Tuple[Optional[dict], ...]


def _stream_conv(conv: nn.Conv1d, x: torch.Tensor, tail: Optional[torch.Tensor]):
    n = conv.kernel_size[0] - 1
    if tail is None:
        tail = x.new_zeros(x.size(0), n, x.size(-1))
    history = torch.cat([tail, x], dim=1)
    out = F.conv1d(history.transpose(1, 2), conv.weight, conv.bias, groups=conv.groups).transpose(1, 2)
    tail = history[:, -n:] if n else history[:, :0]
    # A tiny state must not retain the storage of a whole prefill segment.
    return F.silu(out), tail.clone() if x.size(1) > 1 else tail


def _stream_gdn(m: PurePyTorchGDN2, x: torch.Tensor, state: Optional[dict], v0=None):
    s = state or {}
    B, L, D = x.shape
    H, K = m.n_heads, m.head_dim
    q, k, v = m.qkv_proj(x).chunk(3, dim=-1)
    q, qt = _stream_conv(m.conv_q, q, s.get('q_tail'))
    k, kt = _stream_conv(m.conv_k, k, s.get('k_tail'))
    v, vt = _stream_conv(m.conv_v, v, s.get('v_tail'))
    d, e, w = m.decay_gate(x), m.erase_gate(x), m.write_gate(x)
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        vr = v.float().view(B, L, H, K)
        vf = vr
        if m.use_vres and v0 is not None:
            lam = torch.sigmoid(m.vres_logit.float()).view(1, 1, H, 1)
            vf = (1 - lam) * vr + lam * v0
        qf = F.normalize(q.float().view(B, L, H, K), p=2, dim=-1, eps=1e-6) * K ** -.5
        k0 = F.normalize(k.float().view(B, L, H, K), p=2, dim=-1, eps=1e-6)
        kf = k0
        if m.k_shift_mode != 'none':
            previous = s.get('prev_key', torch.zeros_like(k0[:, 0]))
            kp = torch.cat([previous.unsqueeze(1), k0[:, :-1]], dim=1)
            half = H // 2
            if m.k_shift_mode == 'high_half':
                kf = torch.cat([k0[:, :, :half], kp[:, :, half:]], dim=2)
            elif m.k_shift_mode == 'low_half':
                kf = torch.cat([kp[:, :, :half], k0[:, :, half:]], dim=2)
        log_alpha = F.logsigmoid(d.float()).clamp(min=-.9).view(B, L, H, K)
        erase = torch.sigmoid(e.float()).view(B, L, H, K)
        write = torch.sigmoid(w.float()).view(B, L, H, K)
        if m.erasure_mode == 'symmetric':
            kf = erase.clamp(min=1e-8).sqrt() * kf
            ef = kf
        else:
            ef = erase * kf
        old = s.get('S')
        if L == 1:
            # Decode avoids a triangular solve; projections/gates are shared.
            if old is None:
                old = x.new_zeros(B, H, K, K, dtype=torch.float32)
            decayed = log_alpha[:, 0].exp().unsqueeze(-1) * old
            residual = write[:, 0] * vf[:, 0] - torch.matmul(ef[:, 0].unsqueeze(-2), decayed).squeeze(-2)
            new = decayed + kf[:, 0].unsqueeze(-1) * residual.unsqueeze(-2)
            out = torch.matmul(qf[:, 0].unsqueeze(-2), new)
        else:
            out, new = _gdn_wy(qf, kf, ef, write * vf, log_alpha, m.chunk_size, old)
    out = m.out_norm(out.to(x.dtype)).transpose(1, 2).reshape(B, L, D)
    out = m.out_proj(out * F.silu(m.out_gate(x)))
    return out, vr, {'S': new, 'q_tail': qt, 'k_tail': kt, 'v_tail': vt, 'prev_key': k0[:, -1].clone() if L > 1 else k0[:, -1]}


def _stream_lattice(m: HorizontalLatticeStream, x: torch.Tensor, raw, dt_norm):
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        xn = m.in_norm(x).float()
        u = F.silu(m.u_proj(xn))
        log_a = F.logsigmoid(m.a_proj(xn)).clamp(min=-3.)
        if dt_norm is not None:
            gamma = m.dt_gamma.float().clamp(0., 1.5).view(1, 1, -1)
            log_a = (log_a * dt_norm.unsqueeze(-1).pow(gamma)).clamp(min=-3.)
        a = log_a.exp().clamp(min=.05, max=.995)
        b = (1 - a) * u
        if raw is not None:
            b = torch.cat([b[:, :1] + a[:, :1] * raw, b[:, 1:]], dim=1)
        values = _parallel_affine_scan(a, b)
        return m.r_norm(values), values[:, -1:].clone() if x.size(1) > 1 else values[:, -1:]


def _stream_attention(m: CausalAttnBlock, xn: torch.Tensor, state: Optional[dict]):
    s = state or {}
    B, L, D = xn.shape
    H, Hkv, Hd = m.n_heads, m.n_kv_heads, m.head_dim
    q, qt = _stream_conv(m.q_conv, m.q_proj(xn), s.get('q_tail'))
    offset = s.get('rope_offset', 0)
    q = _apply_rope(m.q_norm(q.view(B, L, H, Hd).transpose(1, 2)), offset)
    key = _apply_rope(m.k_norm(m.k_proj(xn).view(B, L, Hkv, Hd).transpose(1, 2)), offset)
    value = m.v_proj(xn).view(B, L, Hkv, Hd).transpose(1, 2)
    past_k = s.get('k', key[:, :, :0])
    past_v = s.get('v', value[:, :, :0])
    all_k = torch.cat([past_k, key], dim=2)
    if m.v_mode == 'none':
        finalized = torch.cat([past_v, value], dim=2)
    else:
        # The previous pending V becomes final only after the new raw V arrives.
        raw = torch.cat([s['pending_v'], value], dim=2) if 'pending_v' in s else value
        new_v = raw[:, :, 1:]
        if m.v_mode == 'vblend':
            lam = torch.sigmoid(m.v_blend_logit.float()).to(value.dtype)
            new_v = (1 - lam) * raw[:, :, :-1] + lam * new_v
        finalized = torch.cat([past_v, new_v], dim=2)
    # The last V is not readable in shift/blend mode; a masked zero is harmless.
    read_v = finalized if m.v_mode == 'none' else torch.cat([finalized, torch.zeros_like(value[:, :, :1])], dim=2)
    rk, rv = all_k, read_v
    if m.n_sinks:
        rk = torch.cat([m.sink_k.expand(B, -1, -1, -1).to(key.dtype), rk], dim=2)
        rv = torch.cat([m.sink_v.expand(B, -1, -1, -1).to(value.dtype), rv], dim=2)
    if Hkv != H:
        rk = rk.repeat_interleave(H // Hkv, dim=1)
        rv = rv.repeat_interleave(H // Hkv, dim=1)
    qp = torch.arange(offset, offset + L, device=xn.device)
    kp = torch.arange(offset + L, device=xn.device)
    allowed = kp[None, :] <= qp[:, None] if m.v_mode == 'none' else kp[None, :] < qp[:, None]
    if m.n_sinks:
        allowed = torch.cat([torch.ones(L, m.n_sinks, dtype=torch.bool, device=xn.device), allowed], dim=1)
    attended = F.scaled_dot_product_attention(q, rk, rv, attn_mask=allowed, dropout_p=0.)
    if m.out_gate is not None:
        g = torch.sigmoid(m.out_gate(xn).float()).to(attended.dtype)
        if m.gate_mode == 'head':
            attended = (attended.transpose(1, 2) * g.unsqueeze(-1)).reshape(B, L, D)
        else:
            attended = attended.transpose(1, 2).reshape(B, L, D) * g
    else:
        attended = attended.transpose(1, 2).reshape(B, L, D)
    new = {'k': all_k, 'v': finalized, 'q_tail': qt, 'rope_offset': offset + L}
    if m.v_mode != 'none':
        new['pending_v'] = value[:, :, -1:].clone() if L > 1 else value[:, :, -1:]
    return m.o_proj(attended), new


def _stream_block(m, x, state, v0=None, lattice=None, dt_norm=None):
    s = state or {}
    raw = s.get('lattice')
    r = None
    if lattice is not None:
        r, raw = _stream_lattice(lattice, x, raw, dt_norm)
    h = m.norm1(x)
    if r is not None:
        h = lattice.modulate(h, r, 'mixer')
    vr = None
    if isinstance(m, GDN2Block):
        mixed, vr, mix_state = _stream_gdn(m.gdn, h, s.get('mix'), v0)
    else:
        mixed, mix_state = _stream_attention(m, h, s.get('mix'))
    x = x + mixed
    h = m.norm2(x)
    if r is not None:
        h = lattice.modulate(h, r, 'ffn')
    x = x + (checkpoint(m.ffn, h, use_reentrant=False) if m.use_grad_checkpoint and m.training and torch.is_grad_enabled() else m.ffn(h))
    return x, vr, {'mix': mix_state, 'lattice': raw}


def _stream_stack(x, blocks, attnres, states):
    history, new, v0 = [x], [], None
    valid = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
    for i, block in enumerate(blocks):
        h = attnres[i](history, valid=valid) if attnres is not None else history[-1]
        out, vr, state = _stream_block(block, h, states[i] if states else None, v0)
        if i == 0:
            v0 = vr
        history.append(out)
        new.append(state)
    return history[-1], tuple(new)


def _center_depth(m, i, history, x, M, valid):
    if m.ldm is not None: return m.ldm[i].read(x, M)
    return m.attnres[i](history, valid=valid) if m.attnres is not None else history[-1]


def _center_layer(m, i, history, x, M, P, old, v0, dt_norm, valid, h_override=None):
    h = _center_depth(m, i, history, x, M, valid) if h_override is None else h_override
    lat = m.lattice[i] if m.lattice is not None else None
    out, vr, bs = _stream_block(m.blocks[i], h, old, v0, lat, dt_norm)
    if m.ldm is not None:
        delta = out - h
        x = x + delta
        if m.ldm[i].has_write: M, P = m.ldm[i].write(delta, M, P, valid=valid)
    return out, vr, bs, x, M, P


def _stream_center_body(m, x, states, dt_norm, valid, graph_runner=None, count=0):
    new, v0, history = [], None, [x]
    M = P = None
    if m.ldm is not None:
        slots = m.spec.ldm_slots
        M = x.new_zeros(*x.shape, slots, dtype=torch.float32)
        P = torch.eye(slots, device=x.device).view(1, 1, slots, slots).expand(x.size(0), x.size(1), slots, slots).clone()
    for i, sym in enumerate(m.symbols):
        old = states[i] if states else None
        args = (tuple(history), x, M, P, old, v0, dt_norm, valid)
        fn = lambda *args, i=i: _center_layer(m, i, *args)
        stable = sym == 'G' or (graph_runner is not None and graph_runner.max_center_tokens == count + x.size(1))
        if graph_runner is not None and stable and old is not None:
            out, vr, bs, x, M, P = graph_runner.run(('layer', i), fn, args)
        elif graph_runner is not None and sym != 'G' and (m.attnres is not None or m.ldm is not None):
            depth_args = (tuple(history), x, M, valid)
            depth = lambda *args, i=i: _center_depth(m, i, *args)
            h = graph_runner.run(('depth', i), depth, depth_args)
            out, vr, bs, x, M, P = _center_layer(m, i, *args, h_override=h)
        else: out, vr, bs, x, M, P = fn(*args)
        if sym == 'G' and v0 is None: v0 = vr
        if m.ldm is None: history.append(out)
        new.append(bs)
    return m.out_norm(x if m.ldm is not None else history[-1]), tuple(new)


def _stream_center(m: CentralHybridLM, x, state, byte_pos, cum_ratio, *, graph_runner=None):
    if graph_runner is not None: graph_runner.validate(m, x)
    s = state or {}
    valid = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
    positions = torch.as_tensor(byte_pos, device=x.device, dtype=torch.long).reshape(1, -1)
    previous = positions[:, :1] - 1 if 'last_byte_pos' not in s else positions.new_full((1, 1), s['last_byte_pos'])
    dt = (positions - torch.cat([previous, positions[:, :-1]], dim=1)).float().clamp_min(1.)
    dt_norm = torch.log1p(dt) / math.log1p(1 / max(cum_ratio, 1e-4))
    states = s.get('blocks')
    count = s.get('count', 0)
    # A full rolling window has fixed KV and recurrent tensor shapes. Capture
    # the same body once, avoiding per-layer input copies/launches/clones.
    if graph_runner is not None and states is not None and graph_runner.max_center_tokens == count + x.size(1):
        fn = lambda *args: _stream_center_body(m, *args)
        y, new = graph_runner.run(('center_window',), fn, (x, states, dt_norm, valid))
    else:
        y, new = _stream_center_body(m, x, states, dt_norm, valid, graph_runner, count)
    return y, {'blocks': new, 'last_byte_pos': int(positions[0, -1]), 'count': count + x.size(1)}


def _stream_stage(m: HNetStage, x, state, observed_id, byte_pos, cum_ratio, replay, trace, row, central_hook=None,outer_graph=False):
    s = state or {}
    L = x.size(1)
    positions = torch.as_tensor(byte_pos, device=x.device, dtype=torch.long).reshape(1, L)
    ids = None if observed_id is None else torch.as_tensor(observed_id, device=x.device, dtype=torch.long).reshape(1, L)
    encoder=lambda x,states:_stream_stack(x,m.encoder,m.enc_attnres,states)
    h, enc = m._run_stream_graph('outer_encoder',encoder,(x,s.get('encoder')),outer_graph)
    h = m.enc_norm(h)
    router = m.router
    q, k = F.normalize(router.q_proj(h).float(), dim=-1, eps=1e-6), F.normalize(router.k_proj(h).float(), dim=-1, eps=1e-6)
    previous = torch.cat([s.get('router_key', k[:, :1]), k[:, :-1]], dim=1)
    dissim = .5 * (1 - (q * previous).sum(-1))
    logit = router.cos_scale.float() * (dissim - .5) + router.hint_proj(h).float().squeeze(-1)
    tail = s.get('byte_tail', ())
    last_start_byte = s.get('last_start_byte')
    if ids is not None:
        if router.script_prior is not None:
            prefix = ids[:, :0] if last_start_byte is None else ids.new_tensor([[last_start_byte]])
            logit = logit + router.script_prior(torch.cat([prefix, ids], dim=1))[:, -L:]
        if router.engram_prior is not None:
            context = torch.cat([ids.new_tensor([tail]), ids], dim=1)
            logit = logit + router.engram_prior(context)[:, -L:]
    p = torch.sigmoid(softcap(logit, router.logit_cap))
    count = s.get('count', 0)
    if count == 0:
        p = torch.cat([torch.ones_like(p[:, :1]), p[:, 1:]], dim=1)
    if router.use_utf8_guard and ids is not None:
        continuation = (ids >= 0x80) & (ids < 0xc0)
        if count == 0:
            continuation = torch.cat([torch.zeros_like(continuation[:, :1]), continuation[:, 1:]], dim=1)
        p = p.masked_fill(continuation, 0.)
    natural = p >= router.boundary_threshold
    chosen = natural if replay is None or m.level_idx not in replay else replay[m.level_idx][row:row + 1, count:count + L].bool()
    b = p + (chosen.to(p.dtype) - p).detach()
    if trace is not None:
        for index, (pos, prob, nat, choice) in enumerate(zip(positions[0].tolist(), p[0].detach().tolist(), natural[0].tolist(), chosen[0].tolist())):
            trace.append({'row': row, 'level': m.level_idx, 'index': count + index, 'byte_pos': pos, 'p': prob, 'natural': nat, 'chosen': choice})
    selected = chosen[0].nonzero(as_tuple=True)[0]
    inner_state = s.get('inner')
    last_selected = s.get('last_selected_byte_pos')
    if not selected.numel() and 'dechunk' in s and not m.training and not torch.is_grad_enabled():
        prev_dechunk = s['dechunk']
        out_dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else h.dtype
        hd = prev_dechunk.reshape(1, 1, -1).expand(1, L, -1).to(out_dtype)
        next_dechunk = prev_dechunk
    else:
        z = m.bottleneck_norm(m.bottleneck_lift(m.up_proj(h)))
        down_in = z
        if selected.numel():
            zi, inner_state = _stream_body(m.inner, z[:, selected], inner_state, None, positions[:, selected], cum_ratio * m.spec.target_ratio, replay, trace, row, central_hook,outer_graph)
            down_in = z.index_copy(1, selected, zi)
            last_selected = int(positions[0, selected[-1]])
        zd = m.down_proj(down_in)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            refresh = torch.sigmoid(m.dechunk.refresh_logit.float()).view(1, 1, -1, 1)
            value = zd.float().view(1, L, m.dechunk.n_heads, -1)
            gate = b.float().view(1, L, 1, 1) * refresh
            a, add = 1 - gate, gate * value
            if 'dechunk' in s:
                add = torch.cat([add[:, :1] + a[:, :1] * s['dechunk'].unsqueeze(1), add[:, 1:]], dim=1)
            else:
                a = torch.cat([torch.zeros_like(a[:, :1]), a[:, 1:]], dim=1)
                add = torch.cat([value[:, :1], add[:, 1:]], dim=1)
            values = _parallel_affine_scan(a, add)
        hd = values.reshape_as(zd).to(zd.dtype)
        next_dechunk = values[:, -1].clone() if L > 1 else values[:, -1]
    if m.spec.skip_scale > 0:
        hd = hd + m.spec.skip_scale * m.skip_proj(m.skip_dropout(h))
    decoder=lambda x,states:_stream_stack(x,m.decoder,m.dec_attnres,states)
    hd, dec = m._run_stream_graph('outer_decoder',decoder,(hd,s.get('decoder')),outer_graph)
    need, script = s.get('utf8_remaining', 0), s.get('previous_script')
    if ids is not None:
        observed = ids[0].tolist()
        tail = (tail + tuple(observed))[-4:]
        scripts = router.script_prior.script_lut[ids.clamp(max=257)][0].tolist() if router.script_prior is not None else [None] * L
        for token, cur_scr in zip(observed, scripts):
            if 0xc2 <= token < 0xe0: need = 1
            elif 0xe0 <= token < 0xf0: need = 2
            elif 0xf0 <= token < 0xf5: need = 3
            elif 0x80 <= token < 0xc0: need = max(0, need - 1)
            else: need = 0
            if cur_scr is not None:
                if last_start_byte is None or (cur_scr != 9 and token != router.script_prior.mask_id):
                    last_start_byte = token
                if not 0x80 <= token < 0xc0:
                    script = cur_scr
    new = {'encoder': enc, 'decoder': dec, 'router_key': k[:, -1:].clone() if L > 1 else k[:, -1:], 'byte_tail': tail, 'last_start_byte': last_start_byte, 'previous_script': script, 'utf8_remaining': need, 'is_doc_start': False, 'dechunk': next_dechunk, 'inner': inner_state, 'count': count + L, 'last_selected_byte_pos': last_selected}
    return m.dec_norm(hd), new


def _stream_body(m, x, state, observed_id, byte_pos, cum_ratio, replay, trace, row, central_hook=None,outer_graph=False):
    if isinstance(m, HNetStage):
        return _stream_stage(m, x, state, observed_id, byte_pos, cum_ratio, replay, trace, row, central_hook,outer_graph)
    if isinstance(m, CentralHybridLM):
        if central_hook is not None:
            return central_hook(m, x, state, byte_pos, cum_ratio)
        return _stream_center(m, x, state, byte_pos, cum_ratio)
    raise NotImplementedError('This central leaf does not expose streaming state; use the unchanged cache-free path.')


class HierarchicalHNetLM(nn.Module):
    """Auto-assembled N-level H-Net x Stable GDN-2 Language Model."""

    def __init__(self, cfg: HierarchicalHNetConfig):
        super().__init__()
        self.cfg = cfg
        outer_dim = cfg.stages[0].dim if cfg.stages else cfg.center.dim
        self.embed = nn.Embedding(cfg.vocab_size, outer_dim)

        # Build recursively from innermost CenterSpec outward to Level 0
        inner_mod: nn.Module = CentralHybridLM(cfg.center, cfg)
        inner_dim = cfg.center.dim
        for idx in range(len(cfg.stages) - 1, -1, -1):
            stage_spec = cfg.stages[idx]
            inner_mod = HNetStage(
                level_idx=idx,
                spec=stage_spec,
                inner_dim=inner_dim,
                inner_module=inner_mod,
                cfg=cfg,
            )
            inner_dim = stage_spec.dim

        self.body = inner_mod
        self.lm_head = nn.Linear(outer_dim, cfg.vocab_size, bias=False)
        for block in self.modules():
            if isinstance(block, (GDN2Block, CausalAttnBlock)):
                block.use_grad_checkpoint = cfg.use_grad_checkpoint

    def create_cuda_graph_runner(self, **kwargs):
        center = self.body
        while isinstance(center, HNetStage): center = center.inner
        return center.create_cuda_graph_runner(**kwargs)

    def clear_cuda_graphs(self):
        for module in self.modules():
            if isinstance(module, (CentralHybridLM,HNetStage)): module.clear_cuda_graphs()

    def forward(
        self,
        input_ids: torch.Tensor,
        target_ids: Optional[torch.Tensor] = None,
        *,
        compute_aux: bool = True,
        last_token_only: bool = False,
        cache: Optional[StreamingState] = None,
        use_cache: bool = False,
        attention_mask: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        reset_mask: Optional[torch.Tensor] = None,
        boundary_replay: Optional[Dict[int, torch.Tensor]] = None,
        return_trace: bool = False,
        return_hidden: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if use_cache or cache is not None:
            if attention_mask is not None:
                if valid_mask is not None: raise ValueError('choose attention_mask or valid_mask, not both')
                raise ValueError('attention_mask is cache-free only; use bool valid_mask for streaming')
            if target_ids is not None and compute_aux:
                raise ValueError('cached targets require compute_aux=False; use cache-free forward for auxiliary losses')
            return self.prefill(input_ids, cache, valid_mask=valid_mask, reset_mask=reset_mask,
                boundary_replay=boundary_replay, return_trace=return_trace, target_ids=target_ids, last_token_only=last_token_only, return_hidden=return_hidden)
        if valid_mask is not None or reset_mask is not None or boundary_replay is not None or return_trace:
            raise ValueError('streaming controls require use_cache=True or a cache')
        if last_token_only and target_ids is not None:
            raise ValueError("last_token_only requires target_ids=None")
        B, L = input_ids.shape
        valid = torch.ones((B, L), device=input_ids.device, dtype=torch.bool)
        if attention_mask is not None:
            if attention_mask.ndim != 2 or attention_mask.shape != input_ids.shape:
                raise ValueError('attention_mask must have input_ids shape')
            if not bool(((attention_mask == 0) | (attention_mask == 1)).all()):
                raise ValueError('attention_mask must contain only 0 or 1')
            valid = attention_mask.to(device=input_ids.device, dtype=torch.bool)
            if not bool(valid.any(dim=1).all()): raise ValueError('attention_mask has an empty row')
        # Remove common trailing padding before kernels so adding padding cannot
        # change GEMM/scan tiling or auxiliary RNG consumption on valid tokens.
        active_len = L if attention_mask is None else int(valid.any(dim=0).nonzero()[-1].item()) + 1
        h = self.embed(input_ids[:, :active_len])
        body_kwargs = {"compute_aux": compute_aux} if isinstance(self.body, HNetStage) else {}
        h_out, metrics = self.body(h, valid=valid[:, :active_len], observed_ids=input_ids[:, :active_len], **body_kwargs)
        if last_token_only:
            h_out = h_out[:, -1:] if active_len == L else torch.zeros_like(h_out[:, -1:])
        logits = self.lm_head(h_out)
        if self.cfg.lm_softcap > 0.0:
            logits = softcap(logits, self.cfg.lm_softcap)

        if active_len < L and not last_token_only:
            logits = F.pad(logits, (0, 0, 0, L - active_len))

        out: Dict[str, torch.Tensor] = {"logits": logits}
        if return_hidden:
            out['hidden'] = F.pad(h_out, (0, 0, 0, L - active_len)) if active_len < L and not last_token_only else h_out
        out.update(metrics)

        if target_ids is not None:
            if target_ids.shape != input_ids.shape: raise ValueError('target_ids must have input_ids shape')
            targets = target_ids.masked_fill(~valid, -100)
            lm_loss = (F.cross_entropy(logits.reshape(-1, self.cfg.vocab_size), targets.reshape(-1), ignore_index=-100)
                       if bool((targets != -100).any()) else logits.sum() * 0)
            if not compute_aux:
                out.update(loss=lm_loss, lm_loss=lm_loss)
                return out
            # Preserve each existing stage's auxiliary loss weight via per-stage aux_loss_scale (no / n_stages dilution)
            ratio_loss = sum(
                (self.cfg.stages[i].aux_loss_scale * metrics[f"L{i + 1}_ratio_loss"] for i in range(len(self.cfg.stages))),
                logits.new_zeros(()),
            )
            sigreg_loss = sum(
                (self.cfg.stages[i].aux_loss_scale * metrics[f"L{i + 1}_sigreg_loss"] for i in range(len(self.cfg.stages))),
                logits.new_zeros(()),
            )
            decorr_loss = sum(
                (self.cfg.stages[i].aux_loss_scale * metrics[f"L{i + 1}_decorr_loss"] for i in range(len(self.cfg.stages))),
                logits.new_zeros(()),
            )
            total_loss = (
                lm_loss
                + self.cfg.ratio_loss_weight * ratio_loss
                + self.cfg.sigreg_weight * sigreg_loss
                + self.cfg.decorr_weight * decorr_loss
            )
            out.update({
                "loss": total_loss,
                "lm_loss": lm_loss,
                "ratio_loss": ratio_loss,
                "sigreg_loss": sigreg_loss,
                "decorr_loss": decorr_loss,
            })
        return out

    def _forward_stream(
        self, input_ids: torch.Tensor, cache: Optional[StreamingState] = None,
        *, valid_mask: Optional[torch.Tensor] = None, reset_mask: Optional[torch.Tensor] = None,
        boundary_replay: Optional[Dict[int, torch.Tensor]] = None, return_trace: bool = False,
        target_ids: Optional[torch.Tensor] = None, last_token_only: bool = False,
        bulk: bool = False, return_hidden: bool = False,
        central_hook=None, use_cuda_graph: bool = False, graph_runner=None,use_outer_cuda_graph=False,
    ) -> Dict[str, torch.Tensor]:
        """Consume new bytes only; caches contain full KV history, not a bounded memory.

        Padding does not advance state. reset_mask resets entire document rows.
        LM-only targets are supported; sequence-global auxiliary losses remain on
        the unchanged cache-free training path. No input cache tensors are mutated.
        """
        if input_ids.ndim != 2:
            raise ValueError('input_ids must have shape (batch, length)')
        B, L = input_ids.shape
        if use_cuda_graph:
            if graph_runner is None: raise ValueError('use_cuda_graph requires a caller-owned graph_runner')
            if central_hook is not None: raise ValueError('choose graph_runner or central_hook')
            center = self.body
            while isinstance(center, HNetStage): center = center.inner
            graph_runner.validate(center, input_ids)
            if self.training: raise RuntimeError('CUDA graphs require eval')
            if reset_mask is not None and bool(reset_mask.any()): graph_runner.clear()
            central_hook = graph_runner
        elif graph_runner is not None: raise ValueError('graph_runner requires use_cuda_graph=True')
        if cache is not None and len(cache.rows) != B:
            raise ValueError('cache batch size differs; pass a new cache or reorder rows explicitly')
        if valid_mask is None:
            valid_mask = torch.ones_like(input_ids, dtype=torch.bool)
        elif valid_mask.shape != input_ids.shape or valid_mask.dtype != torch.bool:
            raise ValueError('valid_mask must be bool with input_ids shape')
        if reset_mask is not None and (reset_mask.shape != (B,) or reset_mask.dtype != torch.bool):
            raise ValueError('reset_mask must be bool with shape (batch,)')
        if last_token_only and (not L or target_ids is not None):
            raise ValueError('last_token_only needs a nonempty input and no targets')
        if target_ids is not None and target_ids.shape != input_ids.shape:
            raise ValueError('target_ids must have input_ids shape')
        rows, outputs = [], []
        trace = [] if return_trace else None
        for row in range(B):
            previous = cache.rows[row] if cache is not None else None
            if reset_mask is not None and bool(reset_mask[row]):
                previous = None
            body_state = previous['body'] if previous is not None else None
            offset = previous['byte_offset'] if previous is not None else 0
            if bulk:
                cols = valid_mask[row].nonzero(as_tuple=True)[0]
                values = self.embed.weight.new_zeros(1, L, self.lm_head.in_features)
                if cols.numel():
                    token = input_ids[row:row + 1, cols]
                    positions = torch.arange(offset, offset + cols.numel(), device=input_ids.device).unsqueeze(0)
                    out, body_state = _stream_body(self.body, self.embed(token), body_state, token if isinstance(self.body, HNetStage) else None, positions, 1., boundary_replay, trace, row, central_hook,use_outer_cuda_graph)
                    values = values.index_copy(1, cols, out.to(values.dtype))
                    offset += cols.numel()
                outputs.append(values)
            else:
                values = []
                for col in range(L):
                    if not bool(valid_mask[row, col]):
                        values.append(self.embed.weight.new_zeros(1, 1, self.lm_head.in_features))
                        continue
                    token = input_ids[row:row + 1, col:col + 1]
                    out, body_state = _stream_body(self.body, self.embed(token), body_state, int(token.item()), offset, 1., boundary_replay, trace, row, central_hook,use_outer_cuda_graph)
                    values.append(out)
                    offset += 1
                outputs.append(torch.cat(values, dim=1) if values else self.embed.weight.new_zeros(1, 0, self.lm_head.in_features))
            rows.append({'body': body_state, 'byte_offset': offset} if offset else None)
        h = torch.cat(outputs, dim=0)
        logits = self.lm_head(h[:, -1:] if last_token_only else h)
        if self.cfg.lm_softcap > 0:
            logits = softcap(logits, self.cfg.lm_softcap)
        result = {'logits': logits, 'cache': StreamingState(tuple(rows))}
        if return_hidden: result['hidden'] = h[:, -1:] if last_token_only else h
        if trace is not None:
            if bulk:
                trace.sort(key=lambda event: (event['row'], event['byte_pos'], event['level']))
            result['stream_trace'] = trace
        if target_ids is not None:
            loss = F.cross_entropy(logits[valid_mask], target_ids[valid_mask]) if valid_mask.any() else logits.sum() * 0
            result.update(loss=loss, lm_loss=loss)
        return result

    def forward_stream(
        self, input_ids: torch.Tensor, cache: Optional[StreamingState] = None,
        *, valid_mask: Optional[torch.Tensor] = None, reset_mask: Optional[torch.Tensor] = None,
        boundary_replay: Optional[Dict[int, torch.Tensor]] = None, return_trace: bool = False,
        target_ids: Optional[torch.Tensor] = None, last_token_only: bool = False,
        return_hidden: bool = False,
        use_cuda_graph: bool = False, graph_runner=None,central_hook=None,use_outer_cuda_graph=False,
    ) -> Dict[str, torch.Tensor]:
        """Serial event reference; step and bulk prefill share the same kernels."""
        return self._forward_stream(input_ids, cache, valid_mask=valid_mask, reset_mask=reset_mask,
                                    boundary_replay=boundary_replay, return_trace=return_trace,
                                    target_ids=target_ids, last_token_only=last_token_only, return_hidden=return_hidden, use_cuda_graph=use_cuda_graph, graph_runner=graph_runner,central_hook=central_hook,use_outer_cuda_graph=use_outer_cuda_graph)

    def prefill(self, input_ids: torch.Tensor, cache: Optional[StreamingState] = None, *, return_hidden: bool = False, **kwargs):
        """Consume a fresh or continuation segment in bulk, compacting valid rows.

        Native GDN/attention/lattice math runs on whole segments; no past prefix
        is replayed. A row with zero selected inner events leaves that cache intact.
        """
        return self._forward_stream(input_ids, cache, bulk=True, return_hidden=return_hidden, **kwargs)

    def step(self, input_ids: torch.Tensor, cache: StreamingState, *, return_hidden: bool = False, **kwargs):
        if input_ids.ndim != 2 or input_ids.size(1) != 1:
            raise ValueError('step expects exactly one new byte per row')
        return self.forward_stream(input_ids, cache, return_hidden=return_hidden, **kwargs)

    def readout_shared_text(self,memory: torch.Tensor,input_ids: torch.Tensor,*,
                            target_ids: Optional[torch.Tensor]=None,max_new_tokens: int=0,
                            text_adapter=None,use_cuda_graph: Optional[bool]=None) -> dict:
        """New fixed-memory conditional adaptation using the trained outer decoder.

        Teacher-forced scores are causal bulk readout. Generated bytes remain AR.
        No center layer runs here; this is not unchanged native LM conditioning
        or evidence of trained multimodal speech quality. The byte cache is local
        to this call; the caller supplies conversation history in input_ids.
        """
        if memory.ndim!=3 or memory.shape[0]!=1 or memory.shape[1]<1 or memory.shape[2]!=self.cfg.center.dim:raise ValueError('shared memory must be[1,N,Dcenter]')
        if input_ids.ndim!=2 or input_ids.shape[0]!=1 or input_ids.shape[1]<1 or input_ids.dtype!=torch.long or input_ids.device!=memory.device:raise ValueError('nonempty long[1,L] prompt on memory device required')
        if type(max_new_tokens) is not int or not 0<=max_new_tokens<=256:raise ValueError('generated byte budget must be0..256')
        if target_ids is not None and (target_ids.shape!=input_ids.shape or target_ids.dtype!=torch.long or target_ids.device!=input_ids.device or max_new_tokens):raise ValueError('scoring targets must match prompt; generation and teacher forcing are separate')
        center=self.body
        while isinstance(center,HNetStage):center=center.inner
        def read(center_module,query,state,positions,ratio):
            if center_module is not center:raise ValueError('different center in shared readout')
            query=text_adapter(query) if text_adapter is not None else query
            with torch.autocast(device_type=query.device.type,enabled=False):
                q=F.rms_norm(query.float(),(query.shape[-1],))
                keys=F.rms_norm(memory.float(),(memory.shape[-1],))
                weights=torch.softmax((q@keys.transpose(-1,-2))/math.sqrt(query.shape[-1]),dim=-1)
                context=(weights@memory.float()).to(query.dtype)
            return query+context,state
        if max_new_tokens:
            ids=self.generate(input_ids,max_new_tokens=max_new_tokens,temperature=0.,use_cache=True,
                              central_hook=read,use_outer_cuda_graph=use_cuda_graph)
            return dict(ids=ids,generated_ids=ids[:,input_ids.shape[1]:])
        out=self.prefill(input_ids,target_ids=target_ids,central_hook=read,use_outer_cuda_graph=use_cuda_graph)
        out['generated_ids']=input_ids[:,:0]
        return out

    @torch.inference_mode()
    def generate(
        self, prompt_ids: torch.Tensor, max_new_tokens: int = 32,
        temperature: float = 0.8, *, use_cache: bool = False,
        utf8_safe: bool = True, min_p: float = 0.0,
        allow_control_ids: Optional[Sequence[int]] = None,
        stop_token_ids: Optional[Sequence[int]] = None,
        edit_layer=None,
        use_cuda_graph: bool = False, graph_runner=None,central_hook=None,use_outer_cuda_graph=False,
    ) -> torch.Tensor:
        """Generate bytes; UTF-8 safety and min-p apply only to sampling.

        A valid incomplete prompt is completed if the budget permits. Invalid
        prompt transitions reset the DFA (a valid new lead is reprocessed).
        An incomplete tail exceeding the budget also resets it. Prompt IDs are
        preserved; an already invalid/truncated prompt is not repaired. BOS and
        MASK reset prompt parsing. Special IDs are blocked by default. Explicit
        controls are boundary-only; stop_token_ids supports batch size 1 and
        includes the emitted stop in the returned IDs.
        """
        if prompt_ids.ndim != 2 or not prompt_ids.size(0) or not prompt_ids.size(1):
            raise ValueError('generation needs a nonempty batch of prompts')
        if not isinstance(max_new_tokens, int) or max_new_tokens < 0:
            raise ValueError('max_new_tokens must be a nonnegative integer')
        if not math.isfinite(temperature) or not 0.0 <= min_p <= 1.0:
            raise ValueError('temperature must be finite and min_p must be in [0, 1]')
        if use_cuda_graph and (self.training or not use_cache):
            raise RuntimeError('CUDA graph generation requires eval and use_cache=True')
        controls = tuple(allow_control_ids or ())
        stops = tuple(stop_token_ids or ())
        if any(type(t) is not int or not 258 <= t < self.cfg.vocab_size for t in controls):
            raise ValueError('allow_control_ids must be installed control IDs >=258')
        if controls and not utf8_safe: raise ValueError('allowed controls require utf8_safe=True')
        if any(type(t) is not int or not 0 <= t < self.cfg.vocab_size for t in stops):
            raise ValueError('stop_token_ids must be installed IDs')
        if stops and prompt_ids.size(0) != 1: raise ValueError('stop_token_ids requires batch size 1')
        if utf8_safe and any(t >= 256 and t not in controls for t in stops):
            raise ValueError('special stop tokens must also be explicitly allowed controls')
        if central_hook is not None and (not use_cache or use_cuda_graph):raise ValueError('fixed-context readout requires cached outer decoding without a center runner')
        was_training = self.training
        try:
            self.eval()
            ids = prompt_ids.clone()
            states = None
            if utf8_safe:
                states = []
                for row in ids.tolist():
                    state = (0, 0x80, 0xbf)
                    for token in row:
                        next_state = _utf8_advance(state, token)
                        if next_state is None:
                            next_state = _utf8_advance((0, 0x80, 0xbf), token)
                        state = next_state if next_state is not None else (0, 0x80, 0xbf)
                    states.append(state if controls or state[0] <= max_new_tokens else (0, 0x80, 0xbf))
            needs_hidden = edit_layer is not None and edit_layer.needs_hidden
            edit_gate_state = edit_layer.begin_generation(ids.size(0)) if edit_layer is not None else None
            cached = None
            if use_cache and max_new_tokens > 0:
                cached = (self.prefill(ids, last_token_only=True, return_hidden=True, use_cuda_graph=use_cuda_graph, graph_runner=graph_runner,central_hook=central_hook,use_outer_cuda_graph=use_outer_cuda_graph) if needs_hidden
                          else self.prefill(ids, last_token_only=True, use_cuda_graph=use_cuda_graph, graph_runner=graph_runner,central_hook=central_hook,use_outer_cuda_graph=use_outer_cuda_graph))
            for i in range(max_new_tokens):
                current = cached if use_cache else (self(ids, compute_aux=False, last_token_only=True, return_hidden=True) if needs_hidden
                                                  else self(ids, compute_aux=False, last_token_only=True))
                logits = current['logits'][:, -1]
                if edit_layer is not None:
                    hidden_last = current['hidden'][:, -1] if needs_hidden else None
                    logits = edit_layer.apply_logits(logits, ids, hidden=hidden_last, gate_state=edit_gate_state)
                nxt = _sample_generation(logits, temperature, min_p, states, max_new_tokens - i, controls)
                ids = torch.cat([ids, nxt], dim=1)
                if states is not None:
                    states = [(0, 0x80, 0xbf) if token in controls else _utf8_advance(state, token)
                              for state, token in zip(states, nxt.flatten().tolist())]
                if stops and int(nxt.item()) in stops: break
                if use_cache and i + 1 < max_new_tokens:
                    cached = (self.step(nxt, cached['cache'], last_token_only=True, return_hidden=True, use_cuda_graph=use_cuda_graph, graph_runner=graph_runner,central_hook=central_hook,use_outer_cuda_graph=use_outer_cuda_graph) if needs_hidden
                              else self.step(nxt, cached['cache'], last_token_only=True, use_cuda_graph=use_cuda_graph, graph_runner=graph_runner,central_hook=central_hook,use_outer_cuda_graph=use_outer_cuda_graph))
            return ids
        finally:
            self.train(was_training)

    def describe(self) -> str:
        """Return a human-readable summary table of levels, dimensions, parameter counts, and ratios."""
        total_params = sum(p.numel() for p in self.parameters())
        lines = [
            f"=== {self.cfg.name} ({self.cfg.num_levels}-Level) | Total: {total_params / 1e6:.2f}M ===",
            f"{'Location':<20} {'Dim':>6} {'Layers / Pattern':<20} {'Ratio':>8} {'Params':>10} {'Share':>7}",
            "-" * 77,
        ]

        io_params = sum(p.numel() for p in self.embed.parameters()) + sum(p.numel() for p in self.lm_head.parameters())
        lines.append(f"{'Embed + LM Head':<20} {self.embed.embedding_dim:>6} {'vocab=' + str(self.cfg.vocab_size):<20} {'1.00':>8} {io_params / 1e6:>9.2f}M {100.0 * io_params / total_params:>6.1f}%")

        mod: nn.Module = self.body
        cum_ratio = 1.0
        while isinstance(mod, HNetStage):
            own_params = sum(p.numel() for p in mod.parameters()) - sum(p.numel() for p in mod.inner.parameters())
            spec = mod.spec
            label = f"L{mod.level_idx + 1} Stage (GDN)"
            layer_str = f"{spec.enc_layers}+{spec.dec_layers}L (r={spec.target_ratio:.2f})"
            lines.append(
                f"{label:<20} {spec.dim:>6} {layer_str:<20} {cum_ratio:>8.3f} {own_params / 1e6:>9.2f}M {100.0 * own_params / total_params:>6.1f}%"
            )
            cum_ratio *= spec.target_ratio
            mod = mod.inner

        assert isinstance(mod, CentralHybridLM)
        c_params = sum(p.numel() for p in mod.parameters())
        g_cnt = mod.symbols.count("G")
        a_cnt = mod.symbols.count("A")
        c_label = f"L{self.cfg.num_levels} Center (LM)"
        c_layers = f"G{g_cnt}+A{a_cnt} ({mod.spec.pattern})"
        lines.append(
            f"{c_label:<20} {mod.spec.dim:>6} {c_layers:<20} {cum_ratio:>8.3f} {c_params / 1e6:>9.2f}M {100.0 * c_params / total_params:>6.1f}%"
        )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 5.5 Weight Programming, Progressive Growing & Checkpoint Mapping Utilities
# ---------------------------------------------------------------------------

def _init_gdn2_block_wp(
    block: GDN2Block,
    alpha_min: float,
    alpha_max: float,
    erase_init: float,
    write_init: float,
    res_scale: float,
    protect_reserved: int = 0,
    use_haar_v: bool = True,
) -> None:
    """Init-only multi-scale Stable GDN-2 programming (non-saturated, 100% trainable)."""
    gdn = block.gdn
    H, K = gdn.n_heads, gdn.head_dim
    D = gdn.dim
    dev = gdn.qkv_proj.weight.device

    # Per-head multi-scale decay -> channel-wise LowRankGate.up.bias
    alpha_h = torch.linspace(alpha_min, alpha_max, H, device=dev, dtype=torch.float32).clamp(0.25, 0.985)
    gdn.decay_gate.up.bias.copy_(torch.logit(alpha_h.repeat_interleave(K)))
    gdn.erase_gate.up.bias.fill_(math.log(erase_init / (1.0 - erase_init)))
    gdn.write_gate.up.bias.fill_(math.log(write_init / (1.0 - write_init)))

    for gate in (gdn.decay_gate, gdn.erase_gate, gdn.write_gate):
        nn.init.normal_(gate.down.weight, std=0.02)
        nn.init.normal_(gate.up.weight, std=0.02)

    for conv in (gdn.conv_q, gdn.conv_k, gdn.conv_v):
        if conv.bias is not None:
            conv.bias.zero_()

    # Norm-matched 4-tap Haar value-filter bank on <=1 head (<=25% budget)
    if use_haar_v and gdn.conv_v.kernel_size == (4,):
        max_budget = max(0, D // 4 - protect_reserved)
        count = min(K, max_budget)
        if count > 0:
            haar = torch.tensor(
                [
                    [0.5, 0.5, 0.5, 0.5],
                    [0.5, 0.5, -0.5, -0.5],
                    [0.0, 0.0, 2.0 ** -0.5, -(2.0 ** -0.5)],
                    [2.0 ** -0.5, -(2.0 ** -0.5), 0.0, 0.0],
                ],
                device=dev,
                dtype=torch.float32,
            )
            start = K if H > 1 else 0
            rows = gdn.conv_v.weight[start : start + count]
            original = rows.float()
            energy_scale = original.norm(dim=-1, keepdim=True)
            signs = torch.where(
                original.sum(dim=-1, keepdim=True) >= 0,
                torch.ones_like(energy_scale),
                -torch.ones_like(energy_scale),
            )
            filters = haar[torch.arange(count, device=dev) % 4].unsqueeze(1)
            rows.copy_(filters * energy_scale * signs)

    gdn.out_proj.weight.mul_(res_scale)
    block.ffn.w3.weight.mul_(res_scale)

    if protect_reserved > 0:
        gdn.out_proj.weight[:protect_reserved].zero_()
        block.ffn.w3.weight[:protect_reserved].zero_()

    # WP v7: energy-preserving row-orthogonal decorrelation on all rows<=cols projections
    for proj in gdn.qkv_proj.weight.chunk(3, dim=0):
        _orthogonal_rows_preserving_energy(proj)
    if protect_reserved > 0:
        _orthogonal_rows_preserving_energy(gdn.out_proj.weight[protect_reserved:])
        _orthogonal_rows_preserving_energy(block.ffn.w3.weight[protect_reserved:])
    else:
        _orthogonal_rows_preserving_energy(gdn.out_proj.weight)
        _orthogonal_rows_preserving_energy(block.ffn.w3.weight)
    for gate in (gdn.decay_gate, gdn.erase_gate, gdn.write_gate):
        _orthogonal_rows_preserving_energy(gate.down.weight)


@torch.no_grad()
def _orth_attnres_list_wp(attnres_list: Optional[nn.ModuleList]) -> None:
    if attnres_list is None:
        return
    for ar in attnres_list:
        _orthogonal_rows_preserving_energy(ar.q_down.weight)
        if ar.n_registers > 0:
            R, H, Hd = ar.reg_keys.shape
            if R <= Hd:
                for h in range(H):
                    _orthogonal_rows_preserving_energy(ar.reg_keys[:, h, :])


@torch.no_grad()
def _orthogonal_rows_preserving_energy(weight: torch.Tensor) -> None:
    """Decorrelate output directions via orthogonal rows while preserving each row's L2 norm."""
    rows, cols = weight.shape
    if rows > cols:
        return
    row_norm = weight.float().norm(dim=1, keepdim=True)
    basis = torch.empty((rows, cols), device=weight.device, dtype=torch.float32)
    nn.init.orthogonal_(basis)
    basis = basis / basis.norm(dim=1, keepdim=True).clamp_min(1e-12)
    weight.copy_((basis * row_norm).to(weight.dtype))


@torch.no_grad()
def apply_weight_programming(
    model: HierarchicalHNetLM,
    use_haar_v: bool = True,
) -> Dict[str, float]:
    """
    Init-only Hierarchical Weight Programming (WP v6, Gemini + Codex Joint) for N-level HierarchicalHNetLM.

    Preserves 100% parameter plasticity (no frozen weights, <=25% reserved subspace,
    non-saturated gates) while giving strong step-0 structure and faster convergence:
      1. Byte-level structured embed: 11 anchor channels (const + 10 UTF-8/script classes)
         + ~95%+ isotropic free space; LM-head multilingual byte log-prior on channel 0.
      2. All HNetStages: RMSNorm-matched orthogonal isometric up/down bottleneck,
         shared orthogonal Q=K router (cos_scale=0.5, hint_proj=0 to avoid double-counting
         L1 ScriptPrior or over-compressing L2+), orthogonal skip_proj(0.5).
      3. All Stable GDN-2 blocks: multi-scale LowRankGate decay/erase/write biases,
         zero conv DC bias, optional norm-matched 4-tap Haar conv_v on 1 head,
         depth-scaled residual outputs.
      4. Center CausalAttnBlock & HorizontalLatticeStream (WP v6): zero q_conv bias +
         depth-scaled o_proj / ffn.w3 + energy-preserving row-orthogonal Q/K/V and
         Lattice u_proj directions (Codex WP v6 win: val -0.033, multi -0.232 vs v5).
    """
    cfg = model.cfg
    D_outer = model.embed.embedding_dim
    dev = model.embed.weight.device
    reserved = 11
    has_outer_stage = isinstance(model.body, HNetStage)

    if reserved > D_outer // 4 or cfg.vocab_size < 258:
        raise ValueError(f"Weight programming requires outer dim >= 44 (got {D_outer}) and vocab >= 258.")

    for m in model.modules():
        if isinstance(m, RMSNorm):
            m.weight.fill_(1.0)

    # [1] Byte-level structured embedding
    roles = torch.full((cfg.vocab_size,), 9, device=dev, dtype=torch.long)
    roles[0x80:0xC0] = 0       # UTF-8 continuation
    roles[0xC2:0xF5] = 4       # Other UTF-8 lead
    roles[0xE3] = 1            # Japanese (Hiragana/Katakana/CJK punct)
    roles[0xE4:0xEA] = 2       # CJK Ideographs
    roles[0xEA:0xEE] = 3       # Korean Hangul
    for tok in (9, 10, 13, 32):
        roles[tok] = 5         # Whitespace
    for tok in range(33, 127):
        if 65 <= tok <= 90 or 97 <= tok <= 122:
            roles[tok] = 7     # ASCII Latin
        elif 48 <= tok <= 57:
            roles[tok] = 8     # Digits
        else:
            roles[tok] = 6     # ASCII Punctuation

    embedding = torch.zeros(cfg.vocab_size, D_outer, device=dev, dtype=torch.float32)
    embedding[:, 0] = 1.0
    embedding.scatter_(1, (roles + 1).unsqueeze(1), 2.0)
    free = torch.randn(cfg.vocab_size, D_outer - reserved, device=dev, dtype=torch.float32)
    free *= math.sqrt(D_outer - 5.0) / free.norm(dim=1, keepdim=True).clamp_min(1e-12)
    embedding[:, reserved:] = free
    model.embed.weight.copy_(embedding)

    stages_programmed = 0
    gdn_programmed = 0
    attn_programmed = 0

    # [2] Recursive HNetStages (L1, L2, ...)
    mod: nn.Module = model.body
    while isinstance(mod, HNetStage):
        D = mod.spec.dim
        I = mod.inner_dim
        is_byte = mod.level_idx == 0
        prot = reserved if is_byte else 0

        n_enc = max(1, len(mod.encoder))
        n_dec = max(1, len(mod.decoder))
        enc_scale = math.sqrt(0.65) if n_enc <= 2 else (1.0 / math.sqrt(2.0 * n_enc))
        dec_scale = math.sqrt(0.65) if n_dec <= 2 else (1.0 / math.sqrt(2.0 * n_dec))

        base_a_min = 0.50 if is_byte else 0.65
        base_a_max = 0.88 if is_byte else 0.94

        for depth, blk in enumerate(mod.encoder):
            d_shift = 0.05 * min(depth, 2)
            _init_gdn2_block_wp(
                blk,
                alpha_min=base_a_min + d_shift,
                alpha_max=min(0.97, base_a_max + 0.5 * d_shift),
                erase_init=0.35,
                write_init=0.40,
                res_scale=enc_scale,
                protect_reserved=prot,
                use_haar_v=use_haar_v,
            )
            gdn_programmed += 1

        for depth, blk in enumerate(mod.decoder):
            d_shift = 0.04 * min(depth, 2)
            _init_gdn2_block_wp(
                blk,
                alpha_min=base_a_min + d_shift,
                alpha_max=min(0.97, base_a_max + 0.5 * d_shift),
                erase_init=0.35,
                write_init=0.40,
                res_scale=dec_scale,
                protect_reserved=prot,
                use_haar_v=use_haar_v,
            )
            gdn_programmed += 1

        rot = torch.empty(D, D, device=dev, dtype=torch.float32)
        nn.init.orthogonal_(rot)
        mod.router.q_proj.weight.copy_(rot)
        mod.router.k_proj.weight.copy_(rot)
        mod.router.hint_proj.weight.zero_()
        mod.router.hint_proj.bias.zero_()
        mod.router.cos_scale.fill_(0.5)

        basis = torch.empty(I, D, device=dev, dtype=torch.float32)
        nn.init.orthogonal_(basis)
        scale = math.sqrt(I / D)
        mod.up_proj.weight.copy_(basis * scale)
        mod.down_proj.weight.copy_(basis.T / scale)

        nn.init.orthogonal_(rot, gain=0.5)
        mod.skip_proj.weight.copy_(rot)
        if prot > 0:
            mod.skip_proj.weight[:prot].zero_()

        _orth_attnres_list_wp(mod.enc_attnres)
        _orth_attnres_list_wp(mod.dec_attnres)

        stages_programmed += 1
        mod = mod.inner

    # [3] CentralHybridLM
    assert isinstance(mod, CentralHybridLM)
    n_center = max(1, len(mod.blocks))
    center_res_scale = 1.0 / math.sqrt(2.0 * n_center)
    gdn_idx = 0
    for blk in mod.blocks:
        if isinstance(blk, GDN2Block):
            d_shift = 0.02 * min(gdn_idx, 4)
            _init_gdn2_block_wp(
                blk,
                alpha_min=0.72 + d_shift,
                alpha_max=min(0.985, 0.96 + 0.5 * d_shift),
                erase_init=0.30,
                write_init=0.38,
                res_scale=center_res_scale,
                protect_reserved=0 if has_outer_stage else reserved,
                use_haar_v=use_haar_v,
            )
            gdn_idx += 1
            gdn_programmed += 1
        elif isinstance(blk, CausalAttnBlock):
            if blk.q_conv.bias is not None:
                blk.q_conv.bias.zero_()
            blk.o_proj.weight.mul_(center_res_scale)
            blk.ffn.w3.weight.mul_(center_res_scale)
            for proj in (blk.q_proj.weight, blk.k_proj.weight, blk.v_proj.weight, blk.o_proj.weight, blk.ffn.w3.weight):
                _orthogonal_rows_preserving_energy(proj)
            if blk.out_gate is not None:
                _orthogonal_rows_preserving_energy(blk.out_gate.weight)
            attn_programmed += 1

    _orth_attnres_list_wp(mod.attnres)

    if mod.lattice is not None:
        for lat in mod.lattice:
            _orthogonal_rows_preserving_energy(lat.u_proj.weight)

    # [4] LM-head: balanced std + multilingual UTF-8 byte log-prior on constant channel 0
    mass = torch.full((cfg.vocab_size,), 0.1, device=dev, dtype=torch.float32)
    mass[:0xC0] = 1.0
    mass[0xC2:0xF5] = 1.0
    mass[256:] = 1.0
    mass[65:91] = 1.5
    mass[97:123] = 1.5
    for tok in (9, 10, 13, 32):
        mass[tok] = 3.0

    log_prior = mass.log()
    log_prior -= log_prior.mean()
    nn.init.normal_(model.lm_head.weight, std=0.6 / math.sqrt(D_outer))
    model.lm_head.weight[:, 0].copy_(log_prior)

    return {
        "reserved_channels": reserved,
        "reserved_pct": 100.0 * reserved / D_outer,
        "stages_programmed": stages_programmed,
        "gdn_blocks_programmed": gdn_programmed,
        "attn_blocks_programmed": attn_programmed,
    }


@torch.no_grad()
def init_stage_gentle_warmstart(stage: HNetStage, residual_scale: float = 0.05) -> None:
    """
    Gentle partial warm-start initialization for a newly inserted HNetStage.
    NOTE: This is a soft warm-start (small residual weights, identity skip_proj,
    orthogonal up/down projections), NOT a strict function-preserving identity map
    (due to dechunk + skip summation).
    """
    # 1. Small residual outputs on encoder/decoder GDN2 + SwiGLU blocks
    for blk in list(stage.encoder) + list(stage.decoder):
        blk.gdn.out_proj.weight.mul_(residual_scale)
        blk.ffn.w3.weight.mul_(residual_scale)

    # 2. Skip projection starts as identity
    nn.init.eye_(stage.skip_proj.weight)

    # 3. Orthogonal transpose-paired bottleneck up/down projections
    d_in, d_out = stage.up_proj.in_features, stage.up_proj.out_features
    nn.init.orthogonal_(stage.up_proj.weight)
    if d_out >= d_in:
        stage.down_proj.weight.copy_(stage.up_proj.weight.T)
    else:
        nn.init.orthogonal_(stage.down_proj.weight)


# Backwards-compatible alias
init_stage_near_identity = init_stage_gentle_warmstart


@torch.no_grad()
def load_outer_from_stage1(
    model: HierarchicalHNetLM,
    stage1_sd: Dict[str, torch.Tensor],
    strict_outer: bool = False,
) -> Dict[str, List[str]]:
    """Explicitly map Stage 1 (01_hnet_gdn2_prealign) weights into Level 1 of a HierarchicalHNetLM."""
    assert isinstance(model.body, HNetStage), "Target model must have at least 1 outer HNetStage"
    dst_sd = model.state_dict()
    loaded: List[str] = []
    skipped: List[str] = []

    # Explicit key-prefix mapping from Stage 1 HNetGDN2PreAlign -> HierarchicalHNetLM Level 1
    prefix_map = [
        ("embed.", "embed."),
        ("lm_head.", "lm_head."),
        ("encoder.", "body.encoder."),
        ("enc_norm.", "body.enc_norm."),
        ("decoder.", "body.decoder."),
        ("dec_norm.", "body.dec_norm."),
        ("enc_attnres.", "body.enc_attnres."),
        ("dec_attnres.", "body.dec_attnres."),
        ("router.", "body.router."),
        ("script_prior.", "body.router.script_prior."),
        ("engram_prior.", "body.router.engram_prior."),
        ("dechunk.", "body.dechunk."),
        ("skip_proj.", "body.skip_proj."),
        ("up_proj.", "body.up_proj."),
        ("down_proj.", "body.down_proj."),
        ("bottleneck_lift.", "body.bottleneck_lift."),
        ("bottleneck_norm.", "body.bottleneck_norm."),
    ]

    for src_k, src_v in stage1_sd.items():
        mapped_k = None
        for s_pre, d_pre in prefix_map:
            if src_k.startswith(s_pre):
                mapped_k = d_pre + src_k[len(s_pre) :]
                break
        if mapped_k is None or mapped_k not in dst_sd:
            skipped.append(f"{src_k} (unmapped)")
            continue
        if dst_sd[mapped_k].shape != src_v.shape:
            skipped.append(f"{src_k} -> {mapped_k} (shape {tuple(src_v.shape)} != {tuple(dst_sd[mapped_k].shape)})")
            continue
        dst_sd[mapped_k].copy_(src_v.to(dst_sd[mapped_k].device, dtype=dst_sd[mapped_k].dtype))
        loaded.append(mapped_k)

    if strict_outer and not loaded:
        raise ValueError("No compatible Stage 1 outer parameters were loaded.")
    return {"loaded": loaded, "skipped": skipped}


@torch.no_grad()
def expand_hierarchical_checkpoint(
    target_model: HierarchicalHNetLM,
    src_sd: Dict[str, torch.Tensor],
    near_identity_new_stages: bool = True,
) -> Dict[str, List[str]]:
    """
    Expand a shallower HierarchicalHNetLM checkpoint (e.g. 2L 384->1024) into a deeper
    target model (e.g. 3L 384->768->1024):
      - Copies matching embed/lm_head and outer stage weights verbatim.
      - Maps the source's innermost center LM into the target's innermost center LM when shapes match.
      - Initializes any newly inserted intermediate stage near-identity.
    """
    dst_sd = target_model.state_dict()
    loaded: List[str] = []
    skipped: List[str] = []

    # Detect depth of source center prefix ("body.inner." for 2L, "body.inner.inner." for 3L, etc.)
    src_center_keys = [k for k in src_sd if ".blocks.0." in k]
    src_center_prefix = src_center_keys[0].split("blocks.0.")[0] if src_center_keys else None

    dst_center_keys = [k for k in dst_sd if ".blocks.0." in k]
    dst_center_prefix = dst_center_keys[0].split("blocks.0.")[0] if dst_center_keys else None

    # First initialize newly inserted intermediate stages near-identity (level_idx >= 1)
    if near_identity_new_stages:
        mod = target_model.body
        while isinstance(mod, HNetStage):
            if mod.level_idx >= 1:
                init_stage_near_identity(mod)
            mod = mod.inner

    for src_k, src_v in src_sd.items():
        # 1. Center LM remapping (e.g. 2L body.inner.* -> 3L body.inner.inner.*)
        if src_center_prefix and dst_center_prefix and src_k.startswith(src_center_prefix):
            dst_k = dst_center_prefix + src_k[len(src_center_prefix) :]
        else:
            dst_k = src_k

        if dst_k not in dst_sd:
            skipped.append(f"{src_k} (missing in target)")
            continue
        if dst_sd[dst_k].shape != src_v.shape:
            skipped.append(f"{src_k} -> {dst_k} (shape {tuple(src_v.shape)} != {tuple(dst_sd[dst_k].shape)})")
            continue
        dst_sd[dst_k].copy_(src_v.to(dst_sd[dst_k].device, dtype=dst_sd[dst_k].dtype))
        loaded.append(dst_k)

    return {"loaded": loaded, "skipped": skipped}


# ---------------------------------------------------------------------------
# 6. Verification Suite
# ---------------------------------------------------------------------------

def _verify_causality(model: HierarchicalHNetLM, device: torch.device, seq_len: int = 48) -> float:
    """Strict causality check: perturbing tokens [cutoff:] must produce 0.0 diff on logits[:cutoff]."""
    model.eval()
    torch.manual_seed(0)
    x1 = torch.randint(32, 122, (1, seq_len), device=device)
    x1[:, 0] = model.cfg.bos_id
    x2 = x1.clone()
    cutoff = seq_len // 2
    x2[:, cutoff:] = torch.randint(32, 122, (1, seq_len - cutoff), device=device)
    with torch.no_grad():
        y1 = model(x1)["logits"][:, :cutoff, :].float()
        y2 = model(x2)["logits"][:, :cutoff, :].float()
    return (y1 - y2).abs().max().item()


def _verify_padding_independence(model: HierarchicalHNetLM, device: torch.device) -> float:
    """Verify Router2 ratio metrics depend only on valid L2 tokens, never padded slots."""
    assert isinstance(model.body, HNetStage) and isinstance(model.body.inner, HNetStage)
    stage2 = model.body.inner
    stage2.eval()
    torch.manual_seed(7)
    D = stage2.spec.dim
    x = torch.randn(2, 16, D, device=device)
    valid = torch.zeros(2, 16, dtype=torch.bool, device=device)
    valid[0, :6] = True
    valid[1, :14] = True

    x_alt = x.clone()
    x_alt[0, 6:] = torch.randn(10, D, device=device) * 50.0  # Extreme noise strictly in padded slots

    with torch.no_grad():
        o1, m1 = stage2(x, valid=valid)
        o2, m2 = stage2(x_alt, valid=valid)
        diff_out = (o1[valid] - o2[valid]).abs().max().item()
        diff_rat = abs(m1["L2_ratio"].item() - m2["L2_ratio"].item())
        diff_rl = abs(m1["L2_ratio_loss"].item() - m2["L2_ratio_loss"].item())
    return max(diff_out, diff_rat, diff_rl)


def _test_decode_prefill(device):
    """Regression intent: invalid UTF8, missing anchors and serial-only prefill."""
    import copy
    # RFC3629 edge transitions, including overlong/surrogate/out-of-range forms.
    valid_text = [b'A', bytes([0xc2, 0x80]), bytes([0xdf, 0xbf]), bytes([0xe0, 0xa0, 0x80]),
                  bytes([0xed, 0x9f, 0xbf]), bytes([0xf0, 0x90, 0x80, 0x80]), bytes([0xf4, 0x8f, 0xbf, 0xbf])]
    invalid_text = [bytes([0x80]), bytes([0xc0, 0x80]), bytes([0xc1, 0xbf]), bytes([0xe0, 0x9f, 0x80]),
                    bytes([0xed, 0xa0, 0x80]), bytes([0xf0, 0x8f, 0xbf, 0xbf]), bytes([0xf4, 0x90, 0x80, 0x80]), bytes([0xf5])]
    for text in valid_text + invalid_text:
        state = (0, 0x80, 0xbf)
        for token in text:
            state = _utf8_advance(state, token) if state is not None else None
        assert (state is not None and state[0] == 0) == (text in valid_text), text
    assert _utf8_advance((0, 0x80, 0xbf), 256) is None
    assert _utf8_advance((0, 0x80, 0xbf), 257) is None
    # Mask -> temperature -> min-p: an illegal top logit must never reappear.
    logits = torch.full((2, 258), -50., device=device)
    logits[:, 0x80] = 100.; logits[:, 0xf4] = 90.; logits[:, 65] = 10.; logits[:, 66] = 0.
    states = [(0, 0x80, 0xbf), (2, 0xa0, 0xbf)]
    draws = [_sample_generation(logits, .8, .05, states, 1) for _ in range(4)]
    assert all(int(x[0]) == 65 and 0xa0 <= int(x[1]) <= 0xbf for x in draws)
    # Public generation policy: exact budget, incomplete prompt completion/reset,
    # B>1 DFA states, and train-mode restoration. Fixed logits isolate the sampler.
    torch.manual_seed(42)
    model = HierarchicalHNetLM(copy.deepcopy(PRESETS['2L_dev'])).to(device).eval()
    original_forward = model.forward
    forced = torch.arange(258, device=device, dtype=torch.float32).view(1, 1, -1)
    model.forward = lambda ids, **kwargs: {'logits': forced.expand(ids.size(0), -1, -1)}
    for budget in (1, 2, 3, 4, 5):
        prompt = torch.tensor([[256, 65], [256, 0xe0]], device=device)
        result = model.generate(prompt, budget, 0.)
        bytes(result[0, 1:].tolist()).decode('utf-8', errors='strict')
        if budget >= 2:
            bytes(result[1, 1:].tolist()).decode('utf-8', errors='strict')
        else:
            bytes(result[1, 2:].tolist()).decode('utf-8', errors='strict')
        assert result.size(1) == prompt.size(1) + budget
    broken = torch.tensor([[256, 0x80], [257, 0xf5]], device=device)
    fixed_suffix = model.generate(broken, 4, .8, min_p=.05)
    for row in fixed_suffix[:, 2:].tolist():
        bytes(row).decode('utf-8', errors='strict')
    model.train(); model.generate(torch.tensor([[256]], device=device), 0)
    assert model.training
    model.forward = original_forward
    del model
    # Parity/state threading on native N-level models. These tolerances address
    # FP32 association, not changed routing; print the original 1e-5 gate too.
    for key in ('2L_dev', '3L_dev'):
        torch.manual_seed(42)
        model = HierarchicalHNetLM(copy.deepcopy(PRESETS[key])).to(device).eval()
        malformed = [[256, 65] + [0x80] * 6 + [66, 67, 32, 68],
                     [257] * 6 + [0x80, 65, 257, 257, 66, 32],
                     [0x80] * 6 + [65, 257, 257, 257, 66, 32]]
        observed_errors = []
        with torch.no_grad():
            for data in malformed:
                ids = torch.tensor([data, data], device=device)
                ids[1, -3:] = 257
                valid = torch.ones_like(ids, dtype=torch.bool); valid[1, -3:] = False
                full = model(ids, compute_aux=False)['logits']
                bulk = model.prefill(ids, valid_mask=valid)
                serial = model.forward_stream(ids, valid_mask=valid)
                pre = model.prefill(ids[:, :5], valid_mask=valid[:, :5])
                suffix = model.prefill(ids[:, 5:], pre['cache'], valid_mask=valid[:, 5:])
                cache, parts = pre['cache'], [pre['logits']]
                for col in range(5, ids.size(1)):
                    step = model.step(ids[:, col:col + 1], cache, valid_mask=valid[:, col:col + 1])
                    parts.append(step['logits']); cache = step['cache']
                variants = [bulk['logits'], serial['logits'], torch.cat([pre['logits'], suffix['logits']], 1), torch.cat(parts, 1)]
                for output in variants:
                    diff = float((full[valid].float() - output[valid].float()).abs().max())
                    observed_errors.append(diff)
                    torch.testing.assert_close(full[valid].float(), output[valid].float(), atol=3e-5, rtol=1e-5)
                # Padding consumes no state, and reset starts a fresh document.
                blank = model.prefill(ids[:, :2], bulk['cache'], valid_mask=torch.zeros_like(valid[:, :2]))
                assert blank['cache'].rows[0]['body'] is bulk['cache'].rows[0]['body']
                reset = model.prefill(ids[:, :3], bulk['cache'], reset_mask=torch.ones(2, device=device, dtype=torch.bool))
                fresh = model.prefill(ids[:, :3])
                torch.testing.assert_close(reset['logits'], fresh['logits'], atol=0, rtol=0)
                # Segment with no inner events must preserve the inner cache.
                no_events = {0: torch.zeros(2, 64, device=device, dtype=torch.bool)}
                empty = model.prefill(ids[:, :2], pre['cache'], boundary_replay=no_events)
                assert empty['cache'].rows[0]['body']['inner'] is pre['cache'].rows[0]['body']['inner']
                for safe in (False, True):
                    prompt = ids[:1, :3]
                    a = model.generate(prompt, 4, 0., use_cache=False, utf8_safe=safe)
                    b = model.generate(prompt, 4, 0., use_cache=True, utf8_safe=safe)
                    assert torch.equal(a, b), (key, safe, 'greedy cache mismatch')
            # Ensure the public prefill runs multi-token projections, not serial replay.
            lengths = []
            hook = model.body.encoder[0].gdn.qkv_proj.register_forward_pre_hook(lambda _, args: lengths.append(args[0].size(1)))
            model.prefill(torch.tensor([[256, 65, 66, 67]], device=device)); hook.remove()
            assert max(lengths) > 1
        # AMP output scatter must accept fp16 block outputs. This caught a
        # Float/Half index_copy failure during the first real-checkpoint warmup.
        if device.type == 'cuda':
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                amp = model.prefill(ids, valid_mask=valid)
                assert torch.isfinite(amp['logits']).all()
        # Match DynamicChunkRouter's epsilon, including tiny learned projections.
        with torch.no_grad():
            router = model.body.router
            router.q_proj.weight.mul_(1e-9)
            router.k_proj.weight.copy_(router.q_proj.weight)
            router.hint_proj.weight.zero_(); router.hint_proj.bias.fill_(.2)
            tiny_ids = torch.tensor([[256] + [65] * 11], device=device)
            full_tiny = model(tiny_ids, compute_aux=False)['logits']
            bulk_tiny = model.prefill(tiny_ids)['logits']
            torch.testing.assert_close(full_tiny, bulk_tiny, atol=3e-5, rtol=1e-5)
        max_diff = max(observed_errors)
        print(f'[decode/prefill {key}] max_abs_diff={max_diff:.9g}; original_1e-5_gate={max_diff < 1e-5}; malformed/pad/reset/empty/greedy OK')
        del model


def _test_wy_constant_cache(device):
    """Inference-first cache must support training; scalar recurrence is the oracle."""
    torch.manual_seed(1234)
    B, L, H, K, C = 1, 9, 2, 4, 7
    q = F.normalize(torch.randn(B, L, H, K, device=device), dim=-1) / K ** .5
    k = F.normalize(torch.randn_like(q), dim=-1) * .7
    inputs = [q, k, k.clone(), torch.randn_like(q) * .2,
              -torch.rand_like(q) * .7, torch.randn(B, H, K, K, device=device) * .1]
    with torch.inference_mode():
        _gdn_wy(*inputs[:5], C, inputs[5])
    assert all(not t.is_inference() for t in _gdn_wy_constants(C, device))
    results, gradients = [], []
    for use_wy in (False, True):
        args = [t.detach().clone().requires_grad_() for t in inputs]
        if use_wy:
            out, state = _gdn_wy(*args[:5], C, args[5])
        else:
            state, values = args[5], []
            for i in range(L):
                decayed = args[4][:, i].exp().unsqueeze(-1) * state
                residual = args[3][:, i] - (args[2][:, i].unsqueeze(-2) @ decayed).squeeze(-2)
                state = decayed + args[1][:, i].unsqueeze(-1) * residual.unsqueeze(-2)
                values.append(args[0][:, i].unsqueeze(-2) @ state)
            out = torch.cat(values, dim=2)
        (out.square().mean() + state.square().mean()).backward()
        results.append((out, state))
        gradients.append([t.grad for t in args])
    for a, b in zip(results[0] + tuple(gradients[0]), results[1] + tuple(gradients[1])):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=0.)
    print('[WY cache] inference-first training + scalar forward/state/all-input-gradient parity OK')


def run_self_tests() -> None:
    print("=== [1] Auto-Assembly Preset Parameter Tables (meta device) ===")
    for key in ("2L_65M", "2L_110M", "2L_150M", "3L_150M_384", "3L_160M_512"):
        with torch.device("meta"):
            m = HierarchicalHNetLM(PRESETS[key])
        print(m.describe())
        print()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== [2] Live Forward/Backward/Causality/Generate Tests on {device} ===")

    for key in ("2L_dev", "3L_dev"):
        torch.manual_seed(42)
        m = HierarchicalHNetLM(PRESETS[key]).to(device)
        x = torch.randint(32, 122, (2, 64), device=device)
        x[:, 0] = m.cfg.bos_id
        y = torch.randint(32, 122, (2, 64), device=device)

        m.train()
        out = m(x, y)
        loss = out["loss"]
        loss.backward()

        # Check all trainable params have finite gradients
        grad_none = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        grad_bad = [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]

        # Exclude engram hash tables that only update visited buckets? No, embedding grad tensor exists even if sparse zeros.
        causal_diff = _verify_causality(m, device=device, seq_len=48)
        # Regression check (Codex P2): L=1 first token must match L>1 first token under k_shift
        m.eval()
        with torch.no_grad():
            y_l1 = m(x[:1, :1])["logits"][:, 0, :].float()
            y_l4 = m(x[:1, :4])["logits"][:, 0, :].float()
            l1_diff = (y_l1 - y_l4).abs().max().item()
        gen = m.generate(x[:1, :12], max_new_tokens=8, temperature=0.8)

        ratios = ", ".join(
            f"L{i + 1}_rat={out[f'L{i + 1}_ratio'].item():.3f}(len={out[f'L{i + 1}_inner_len'].item():.1f})"
            for i in range(len(m.cfg.stages))
        )
        print(
            f"[{key}] loss={loss.item():.4f} lm={out['lm_loss'].item():.4f} | {ratios} | "
            f"causal_diff={causal_diff:.1e} | l1_match={l1_diff:.1e} | grad_none={len(grad_none)} grad_bad={len(grad_bad)} | gen_shape={tuple(gen.shape)}"
        )
        assert causal_diff < 1e-5, f"Causality violation in {key}: {causal_diff}"
        assert l1_diff < 1e-5, f"L=1 vs L>1 first-token mismatch in {key}: {l1_diff}"
        assert len(grad_none) == 0, f"Params missing grad in {key}: {grad_none[:5]}"
        assert len(grad_bad) == 0, f"Non-finite grad in {key}: {grad_bad[:5]}"

        if key == "3L_dev":
            pad_diff = _verify_padding_independence(m, device=device)
            print(f"[{key}] padding_independence_diff={pad_diff:.1e}")
            assert pad_diff < 1e-5, f"Padding leakage in 3L_dev: {pad_diff}"

    # Progressive expansion test: 2L_dev (128->256) -> 3L_dev (128->192->256)
    torch.manual_seed(99)
    m2 = HierarchicalHNetLM(PRESETS["2L_dev"]).to(device)
    m3 = HierarchicalHNetLM(PRESETS["3L_dev"]).to(device)
    rep = expand_hierarchical_checkpoint(m3, m2.state_dict(), near_identity_new_stages=True)
    assert torch.equal(m2.embed.weight, m3.embed.weight), "Embed mismatch after 2L->3L expansion"
    assert torch.equal(m2.body.encoder[0].gdn.qkv_proj.weight, m3.body.encoder[0].gdn.qkv_proj.weight), "L1 mismatch"
    assert torch.equal(
        m2.body.inner.blocks[0].gdn.qkv_proj.weight,
        m3.body.inner.inner.blocks[0].gdn.qkv_proj.weight,
    ), "Center LM mismatch after 2L->3L expansion"
    x = torch.randint(32, 122, (2, 64), device=device)
    x[:, 0] = m3.cfg.bos_id
    out3 = m3(x, x)
    out3["loss"].backward()
    print(f"[expand 2L->3L] loaded={len(rep['loaded'])} skipped={len(rep['skipped'])} | expanded_loss={out3['loss'].item():.4f} | OK")

    # Weight Programming (WP v5) causality + plasticity verification on 2L_dev & 3L_dev
    for key in ("2L_dev", "3L_dev"):
        torch.manual_seed(123)
        mw = HierarchicalHNetLM(PRESETS[key]).to(device)
        wp_info = apply_weight_programming(mw)
        w0_emb = mw.embed.weight[:, :11].detach().clone()
        w0_out = mw.body.encoder[0].gdn.out_proj.weight[:11].detach().clone()
        w0_dec = mw.body.encoder[0].gdn.decay_gate.up.bias.detach().clone()

        opt_w = torch.optim.AdamW(mw.parameters(), lr=1e-3)
        xw = torch.randint(32, 122, (2, 64), device=device)
        xw[:, 0] = mw.cfg.bos_id
        yw = torch.randint(32, 122, (2, 64), device=device)
        mw.train()
        opt_w.zero_grad(set_to_none=True)
        out_w = mw(xw, yw)
        out_w["loss"].backward()
        opt_w.step()

        emb_drift = (mw.embed.weight[:, :11].detach() - w0_emb).norm().item()
        out_drift = (mw.body.encoder[0].gdn.out_proj.weight[:11].detach() - w0_out).norm().item()
        dec_drift = (mw.body.encoder[0].gdn.decay_gate.up.bias.detach() - w0_dec).norm().item()
        c_diff = _verify_causality(mw, device=device, seq_len=48)
        assert c_diff < 1e-5, f"WP causality violation in {key}: {c_diff}"
        assert emb_drift > 0.0 and out_drift > 0.0 and dec_drift > 0.0, f"WP plasticity blocked in {key}"
        print(
            f"[WP v5 {key}] reserved={wp_info['reserved_pct']:.1f}% | gdn={wp_info['gdn_blocks_programmed']} "
            f"attn={wp_info['attn_blocks_programmed']} | causal={c_diff:.1e} | "
            f"1-step drift(emb/out/dec)={emb_drift:.4f}/{out_drift:.4f}/{dec_drift:.4f} | OK"
        )

    # Center LDM mode verification (causality + grad + WP v5 compatibility)
    import copy
    cfg_ldm = copy.deepcopy(PRESETS["2L_dev"])
    cfg_ldm.center.depth_mode = "ldm"
    cfg_ldm.center.ldm_slots = 4
    torch.manual_seed(77)
    m_ldm = HierarchicalHNetLM(cfg_ldm).to(device)
    apply_weight_programming(m_ldm)
    xl = torch.randint(32, 122, (2, 64), device=device)
    xl[:, 0] = m_ldm.cfg.bos_id
    yl = torch.randint(32, 122, (2, 64), device=device)
    m_ldm.train()
    out_l = m_ldm(xl, yl)
    out_l["loss"].backward()
    gn_l = [n for n, p in m_ldm.named_parameters() if p.requires_grad and p.grad is None]
    gb_l = [n for n, p in m_ldm.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    c_l = _verify_causality(m_ldm, device=device, seq_len=48)
    assert c_l < 1e-5 and len(gn_l) == 0 and len(gb_l) == 0, f"LDM check failed: c={c_l}, gn={gn_l[:3]}, gb={gb_l[:3]}"
    print(f"[LDM 2L_dev] loss={out_l['loss'].item():.4f} | causal={c_l:.1e} | grad_none=0 grad_bad=0 | OK")

    _test_decode_prefill(device)
    _test_wy_constant_cache(device)
    print("\nALL SELF-TESTS PASSED!")


@torch.no_grad()
def inspect_hierarchical_chunks(
    model: HierarchicalHNetLM,
    text: str,
    device: Optional[torch.device] = None,
    amp_dtype: Optional[torch.dtype] = None,
) -> Dict[str, object]:
    """
    Trace dynamic chunk boundaries across ALL H-Net stages (L1, L2, L3, ...).

    Returns:
      - `combined`: single-line text with `|` (L1), `||` (L2), `|||` (L3), ...
      - `levels`: per-level list of dicts (`level`, `chunks`, `bytes`, `ratio_vs_parent`,
        `ratio_vs_bytes`, `text`)
    """
    was_training = model.training
    model.eval()
    if device is None:
        device = next(model.parameters()).device
    if amp_dtype is None:
        amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    raw_bytes = list(text.encode("utf-8"))
    id_list = [model.cfg.bos_id] + raw_bytes
    ids = torch.tensor(id_list, dtype=torch.long, device=device).unsqueeze(0)
    valid = torch.ones_like(ids, dtype=torch.bool)
    n_total = len(id_list)
    n_bytes = max(1, len(raw_bytes))

    depth_at_pos = [0] * n_total
    per_level_sets: List[Tuple[int, int, set]] = []  # (level_num, parent_len, orig_pos_set)

    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        x = model.embed(ids)
        cur_valid = valid
        cur_pos = torch.arange(n_total, device=device, dtype=torch.long)
        stage = model.body
        while isinstance(stage, HNetStage):
            lvl = stage.level_idx + 1
            h = _run_gdn_stack(x, stage.encoder, stage.enc_attnres, valid=cur_valid)
            h = stage.enc_norm(h) * cur_valid.unsqueeze(-1).to(h.dtype)
            byte_ids = ids if stage.level_idx == 0 else None
            _, b = stage.router(h, valid=cur_valid, observed_ids=byte_ids)
            z_inner_all = stage.bottleneck_norm(stage.bottleneck_lift(stage.up_proj(h)))
            packed, _, indices, inner_valid = pack_selected_chunks(z_inner_all, b, cur_valid)

            pad_indices, counts, _ = indices
            sel_local = pad_indices[0, : int(counts[0].item())]
            sel_orig = cur_pos.index_select(0, sel_local)
            orig_list = sel_orig.detach().cpu().tolist()
            parent_len = int(cur_valid[0].sum().item())
            for orig_idx in orig_list:
                if 0 <= orig_idx < n_total:
                    depth_at_pos[orig_idx] = lvl
            per_level_sets.append((lvl, parent_len, set(orig_list)))

            x = packed
            cur_valid = inner_valid
            cur_pos = sel_orig
            stage = stage.inner

    def _render(marker_fn) -> str:
        parts: List[str] = []
        cur: List[int] = []
        for idx in range(1, n_total):
            mk = marker_fn(idx)
            if mk and cur:
                parts.append(bytes(cur).decode("utf-8", errors="replace"))
                parts.append(mk)
                cur = []
            if 0 <= id_list[idx] <= 255:
                cur.append(id_list[idx])
        if cur:
            parts.append(bytes(cur).decode("utf-8", errors="replace"))
        return "".join(parts)

    combined = _render(lambda idx: "|" * depth_at_pos[idx] if depth_at_pos[idx] > 0 else "")
    levels = []
    lines = []
    for lvl, parent_len, pos_set in per_level_sets:
        # Exclude BOS (pos 0) when counting text chunks, keep at least 1 if non-empty
        text_marks = sum(1 for p in pos_set if p >= 1)
        chunks_cnt = max(1, text_marks) if raw_bytes else 0
        lvl_text = _render(lambda idx, ps=pos_set: "|" if idx in ps else "")
        r_bytes = chunks_cnt / n_bytes
        levels.append({
            "level": lvl,
            "chunks": chunks_cnt,
            "bytes": len(raw_bytes),
            "ratio_vs_parent": len(pos_set) / max(1, parent_len),
            "ratio_vs_bytes": r_bytes,
            "text": lvl_text,
        })
        lines.append(f"L{lvl} (r={r_bytes:.2f}, {chunks_cnt}/{len(raw_bytes)}B): {lvl_text}")

    if was_training:
        model.train()
    return {"formatted": "\n".join(lines), "combined": combined, "levels": levels}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recursive N-Level H-Net x GDN-2 Builder")
    parser.add_argument("--preset", type=str, default="", help=f"Print one preset table ({', '.join(PRESETS)})")
    parser.add_argument("--test", action="store_true", help="Run full assembly + GPU verification suite")
    args = parser.parse_args()

    if args.preset:
        with torch.device("meta"):
            model = HierarchicalHNetLM(PRESETS[args.preset])
        print(model.describe())
    else:
        run_self_tests()
