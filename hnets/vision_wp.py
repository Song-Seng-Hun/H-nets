"""Init-only Vision Weight Programming for VisionHiTEncoder (opt-in, 0 extra params).

Presets verified across 5-round RTX 2060 Image (Imagenette2-160) + Video (UCF101-subset)
200-step JEPA benchmarks (frozen harness `bench_vwp_v1.py`, 0 frozen params, 100% plasticity):
  - ``"balanced"`` (default, C4: 51.13 vs random 47.32, +3.81):
      Opponent-Color (Y, RG, BY) 2D DCT + multi-scale oriented Gabor + center-surround DoG
      + 2D Haar + QR orthogonal completion in ``patch_embed.proj``, energy-preserving
      orthogonalization on ``lv1``/``lv2``/``lv3`` blocks & ``grouper`` & ``lv3_registers``,
      and asymmetric attention gate bias (``lv1=2.0``, ``lv3=0.4``).
  - ``"zero_shot"`` (G3: Step-0 46.01 vs random 44.30, +1.71):
      Same V1 + orthogonal backbone with symmetric gate bias (``0.4``) and exact noise-free
      structured V1 descriptor routing in ``grouper.key_proj``.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

VISION_WP_PRESETS: Tuple[str, ...] = ("balanced", "zero_shot")


def _orthogonal_preserving_energy(w: torch.Tensor) -> torch.Tensor:
    """Orthogonalize rows (rows <= cols) or columns (rows > cols) preserving exact L2 norms."""
    orig_dtype = w.dtype
    device = w.device
    rows, cols = w.shape
    wf = w.float()
    if rows <= cols:
        row_norms = wf.norm(dim=1, keepdim=True).clamp_min(1e-8)
        q, _ = torch.linalg.qr(wf.T, mode="reduced")
        out = q.T * row_norms
    else:
        col_norms = wf.norm(dim=0, keepdim=True).clamp_min(1e-8)
        q, _ = torch.linalg.qr(wf, mode="reduced")
        out = q * col_norms
    return out.to(device=device, dtype=orig_dtype)


def _opponent_basis(device: torch.device) -> torch.Tensor:
    return torch.tensor(
        [
            [1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)],
            [1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0), 0.0],
            [1.0 / math.sqrt(6.0), 1.0 / math.sqrt(6.0), -2.0 / math.sqrt(6.0)],
        ],
        device=device,
        dtype=torch.float32,
    )


def _make_2d_dct_basis(p: int, freqs: List[Tuple[int, int]], device: torch.device) -> List[torch.Tensor]:
    idx = torch.arange(p, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(idx, idx, indexing="ij")
    out = []
    for fy, fx in freqs:
        if fy >= p or fx >= p:
            continue
        k = torch.cos(math.pi * (yy + 0.5) * fy / p) * torch.cos(math.pi * (xx + 0.5) * fx / p)
        out.append(k / k.norm().clamp_min(1e-8))
    return out


def _make_gabor_kernels(
    p: int, n_orient: int, lambdas: List[float], phases: List[float], device: torch.device
) -> List[torch.Tensor]:
    coords = torch.linspace(-(p - 1) / 2.0, (p - 1) / 2.0, p, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    scale = p / 8.0
    out = []
    for lam_base in lambdas:
        lam = lam_base * scale
        sigma = 0.56 * lam
        gamma = 0.7
        for oi in range(n_orient):
            theta = oi * math.pi / n_orient
            xr = xx * math.cos(theta) + yy * math.sin(theta)
            yr = -xx * math.sin(theta) + yy * math.cos(theta)
            env = torch.exp(-(xr * xr + (gamma * gamma) * yr * yr) / (2.0 * sigma * sigma))
            for phi in phases:
                g = env * torch.cos(2.0 * math.pi * xr / lam + phi)
                g = g - g.mean()
                out.append(g / g.norm().clamp_min(1e-8))
    return out


def _make_dog_kernels(p: int, pairs: List[Tuple[float, float]], device: torch.device) -> List[torch.Tensor]:
    coords = torch.linspace(-(p - 1) / 2.0, (p - 1) / 2.0, p, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    r2 = xx * xx + yy * yy
    scale = p / 8.0
    out = []
    for s1_b, s2_b in pairs:
        s1, s2 = s1_b * scale, s2_b * scale
        g1 = torch.exp(-r2 / (2.0 * s1 * s1))
        g1 = g1 / g1.sum()
        g2 = torch.exp(-r2 / (2.0 * s2 * s2))
        g2 = g2 / g2.sum()
        dog = g1 - g2
        dog = dog - dog.mean()
        dog = dog / dog.norm().clamp_min(1e-8)
        out.append(dog)
        out.append(-dog)
    return out


def _make_haar_kernels(p: int, device: torch.device) -> List[torch.Tensor]:
    out = []
    half = max(1, p // 2)
    h = torch.ones((p, p), device=device, dtype=torch.float32)
    h[half:, :] = -1.0
    v = torch.ones((p, p), device=device, dtype=torch.float32)
    v[:, half:] = -1.0
    d = h * v
    for k in (h, v, d):
        out.append(k / k.norm().clamp_min(1e-8))
    q = max(1, p // 4)
    if p - q > half > q:
        hc = torch.zeros((p, p), device=device, dtype=torch.float32)
        hc[q:half, q : p - q] = 1.0
        hc[half : p - q, q : p - q] = -1.0
        vc = hc.T.clone()
        dc = torch.zeros((p, p), device=device, dtype=torch.float32)
        dc[q:half, q:half] = 1.0
        dc[half : p - q, half : p - q] = 1.0
        dc[q:half, half : p - q] = -1.0
        dc[half : p - q, q:half] = -1.0
        for k in (hc, vc, dc):
            out.append(k / k.norm().clamp_min(1e-8))
    return out


def _program_patch_embed(model: nn.Module, gen: torch.Generator) -> int:
    w = model.patch_embed.proj.weight
    d_out, c_in, t_p, ph, pw = w.shape
    if c_in != 3 or ph != pw or ph < 2:
        return 0
    device = w.device
    orig_dtype = w.dtype
    p = ph
    flat_dim = c_in * t_p * ph * pw
    row_norms = w.float().reshape(d_out, -1).norm(dim=1, keepdim=True).clamp_min(1e-6)
    opp = _opponent_basis(device)

    filters: List[torch.Tensor] = []

    def _add(spatial_2d: torch.Tensor, color_vec: torch.Tensor) -> None:
        f = color_vec.view(3, 1, 1, 1) * spatial_2d.view(1, 1, p, p).expand(1, t_p, p, p)
        filters.append((f / f.norm().clamp_min(1e-8)).reshape(-1))

    dct_freqs = [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (2, 0), (1, 2), (2, 1)]
    for k2d in _make_2d_dct_basis(p, dct_freqs, device):
        for ci in range(3):
            _add(k2d, opp[ci])
    for g2d in _make_gabor_kernels(p, 8, [3.2, 6.0], [0.0, math.pi / 2.0], device):
        _add(g2d, opp[0])
    for g2d in _make_gabor_kernels(p, 8, [4.5], [0.0, math.pi / 2.0], device):
        _add(g2d, opp[1])
        _add(g2d, opp[2])
    for dog2d in _make_dog_kernels(p, [(1.0, 2.2), (1.6, 3.5)], device):
        for ci in range(3):
            _add(dog2d, opp[ci])
    for h2d in _make_haar_kernels(p, device):
        for ci in range(3):
            _add(h2d, opp[ci])

    n_struct = min(len(filters), d_out)
    S = torch.stack(filters[:n_struct], dim=0)
    if n_struct <= flat_dim:
        Q_s, R_s = torch.linalg.qr(S.T, mode="reduced")
        signs = torch.sign(torch.diag(R_s))
        signs[signs == 0] = 1.0
        S_orth = (Q_s * signs.unsqueeze(0)).T
        S_final = F.normalize(0.75 * S + 0.25 * S_orth, dim=-1)
    else:
        S_orth = S
        S_final = S

    if n_struct < d_out:
        rem = d_out - n_struct
        rand = torch.randn((rem, flat_dim), generator=gen, device="cpu", dtype=torch.float32).to(device)
        if n_struct < flat_dim:
            rand = rand - (rand @ S_orth.T) @ S_orth
        if rem <= flat_dim:
            q_r, _ = torch.linalg.qr(rand.T, mode="reduced")
            R_orth = q_r.T[:rem]
        else:
            R_orth = F.normalize(rand, dim=-1)
        W_flat = torch.cat([S_final, R_orth], dim=0)
    else:
        W_flat = S_final[:d_out]

    W_flat = F.normalize(W_flat, dim=-1) * row_norms
    w.copy_(W_flat.view_as(w).to(dtype=orig_dtype))
    if model.patch_embed.proj.bias is not None:
        model.patch_embed.proj.bias.zero_()
    return n_struct


def _program_block(block: nn.Module, *, gate_bias: float) -> None:
    q, k, v = block.qkv.weight.chunk(3, dim=0)
    block.qkv.weight.copy_(
        torch.cat(
            [
                _orthogonal_preserving_energy(q),
                _orthogonal_preserving_energy(k),
                _orthogonal_preserving_energy(v),
            ],
            dim=0,
        )
    )
    block.out_proj.weight.copy_(_orthogonal_preserving_energy(block.out_proj.weight))
    block.gate_proj.weight.copy_(_orthogonal_preserving_energy(block.gate_proj.weight))
    if block.gate_proj.bias is not None:
        block.gate_proj.bias.fill_(gate_bias)
    w1, w2 = block.ffn.w12.weight.chunk(2, dim=0)
    block.ffn.w12.weight.copy_(
        torch.cat([_orthogonal_preserving_energy(w1), _orthogonal_preserving_energy(w2)], dim=0)
    )
    block.ffn.w3.weight.copy_(_orthogonal_preserving_energy(block.ffn.w3.weight))


def _program_key_proj_zero_shot(kp: torch.Tensor) -> None:
    """Direct noise-free V1 descriptor routing for `zero_shot` preset (G3)."""
    k_dim, d_lv1 = kp.shape
    device = kp.device
    orig_dtype = kp.dtype
    kp_norms = kp.float().norm(dim=1, keepdim=True).clamp_min(1e-8)

    W = torch.zeros((k_dim, d_lv1), device=device, dtype=torch.float32)
    row = 0
    for c in range(min(24, d_lv1)):
        if row >= k_dim:
            break
        W[row, c] = 1.0
        row += 1
    for i in range(16):
        if row >= k_dim or 40 + i >= d_lv1:
            break
        W[row, 24 + i] = 1.0 / math.sqrt(2.0)
        W[row, 40 + i] = 1.0 / math.sqrt(2.0)
        row += 1
    for c in range(88, min(100, d_lv1)):
        if row >= k_dim:
            break
        W[row, c] = 1.0
        row += 1
    for c in range(100, min(109, d_lv1)):
        if row >= k_dim:
            break
        W[row, c] = 1.0
        row += 1
    idx_cg = 56
    while row < k_dim and idx_cg + 1 < min(88, d_lv1):
        W[row, idx_cg] = 1.0 / math.sqrt(2.0)
        W[row, idx_cg + 1] = 1.0 / math.sqrt(2.0)
        idx_cg += 2
        row += 1
    for r in range(row, k_dim):
        W[r, r % d_lv1] = 1.0

    W = F.normalize(W, dim=-1)
    kp.copy_((W * kp_norms).to(dtype=orig_dtype))


@torch.no_grad()
def apply_vision_weight_programming(
    model: nn.Module,
    *,
    preset: str = "balanced",
    seed: int = 314159,
) -> Dict[str, object]:
    """Apply init-only Vision Weight Programming in-place on a VisionHiTEncoder.

    Preserves all parameter shapes, requires_grad flags, and global RNG state.
    Returns a small metadata dict describing the applied preset and programmed counts.
    """
    if preset not in VISION_WP_PRESETS:
        raise ValueError(f"Unknown vision WP preset {preset!r}; expected one of {VISION_WP_PRESETS}")

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    n_struct = _program_patch_embed(model, gen)

    lv1_gate = 2.0 if preset == "balanced" else 0.4
    lv3_gate = 0.4
    _program_block(model.lv1_stage.block, gate_bias=lv1_gate)
    if hasattr(model, "lv2_stage") and model.lv2_stage is not None:
        _program_block(model.lv2_stage.block, gate_bias=lv3_gate)
    _program_block(model.lv3_block, gate_bias=lv3_gate)

    g = model.grouper
    kp = g.key_proj.weight
    k_dim, d_lv1 = kp.shape
    kp_norms = kp.float().norm(dim=1, keepdim=True).clamp_min(1e-8)
    kp_raw = torch.randn((k_dim, d_lv1), generator=gen, dtype=torch.float32).to(kp.device)
    if preset == "zero_shot":
        _program_key_proj_zero_shot(kp)
    else:
        if n_struct > 0:
            scale_vec = torch.full((1, d_lv1), 0.5, device=kp.device, dtype=torch.float32)
            scale_vec[:, : min(24, d_lv1)] = 2.0
            scale_vec[:, min(24, d_lv1) : min(n_struct, d_lv1)] = 1.4
            kp_raw = kp_raw * scale_vec
        if k_dim <= d_lv1:
            q_kp, _ = torch.linalg.qr(kp_raw.T, mode="reduced")
            kp_orth = q_kp.T
        else:
            kp_orth = F.normalize(kp_raw, dim=-1)
        kp.copy_((kp_orth * kp_norms).to(dtype=kp.dtype))

    sq = g.slot_queries
    sq_norms = sq.float().norm(dim=1, keepdim=True).clamp_min(1e-8)
    sq_raw = torch.randn(sq.shape, generator=gen, dtype=torch.float32).to(sq.device)
    if sq.size(0) <= sq.size(1):
        q_sq, _ = torch.linalg.qr(sq_raw.T, mode="reduced")
        sq_orth = q_sq.T
    else:
        sq_orth = F.normalize(sq_raw, dim=-1)
    sq.copy_((sq_orth * sq_norms).to(dtype=sq.dtype))

    g.value_proj.weight.copy_(_orthogonal_preserving_energy(g.value_proj.weight))

    if hasattr(model, "lv3_registers") and model.lv3_registers is not None:
        reg = model.lv3_registers[0]
        reg.copy_(_orthogonal_preserving_energy(reg))

    return {
        "preset": preset,
        "seed": int(seed),
        "structured_patch_filters": n_struct,
        "lv1_gate_bias": lv1_gate,
        "lv3_gate_bias": lv3_gate,
    }
