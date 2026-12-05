# zeropower_via_newtonschulz5 reference-derived portion:
# Copyright (c) 2024 Keller Jordan; MIT license, see ../LICENSES/MIT-Muon.txt.
# Source: https://github.com/KellerJordan/Muon/blob/master/muon.py
# Changes: FP32 norm-first, native CUDA dtype selection and finite-value checks.
# Project-owned optimizer additions retain the root LICENSE.
"""Pure-PyTorch NorMuon + Momentum Warmup + Cautious Weight Decay + WSD Schedule."""

from __future__ import annotations

import math
from functools import lru_cache

import torch


@lru_cache(maxsize=None)
def _native_cuda_dtype(device: torch.device) -> torch.dtype:
    with torch.cuda.device(device):
        return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


def amp_dtype_for(mode: str, device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    if mode == "auto":
        return _native_cuda_dtype(device)
    return {"bf16": torch.bfloat16, "fp16": torch.float16}[mode]


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Normalize in FP32 before native low-precision Newton-Schulz iterations."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    norm = X.norm()
    if not torch.isfinite(norm):
        raise FloatingPointError("non-finite Newton-Schulz input norm")
    X = X / (norm + 1e-7)
    if G.is_cuda:
        X = X.to(_native_cuda_dtype(G.device))
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if not torch.isfinite(X).all():
        raise FloatingPointError("non-finite Newton-Schulz result")
    return (X.T if transposed else X).to(G.dtype)


class NorMuonAdamW(torch.optim.Optimizer):
    """2D hidden weights -> NorMuon (Newton-Schulz + row EMA norm) + Cautious WD; others -> AdamW."""

    def __init__(
        self,
        param_groups,
        lr: float = 6e-4,
        muon_lr: float = 0.025,
        weight_decay: float = 0.05,
        use_normuon: bool = True,
        use_cautious_wd: bool = True,
    ):
        defaults = dict(
            lr=lr,
            muon_lr=muon_lr,
            weight_decay=weight_decay,
            momentum=0.95,
            row_beta=0.95,
            betas=(0.9, 0.95),
            eps=1e-8,
        )
        super().__init__(param_groups, defaults)
        self.use_normuon = use_normuon
        self.use_cautious_wd = use_cautious_wd

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            use_muon = group.get("use_muon", False)
            wd = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if use_muon:
                    lr = group["muon_lr"]
                    mom = group["momentum"]
                    if "buf" not in state:
                        state["buf"] = torch.zeros_like(p)
                        if self.use_normuon:
                            state["row_v"] = torch.ones((p.size(0), 1), device=p.device, dtype=torch.float32)
                            state["n_steps"] = 0
                    buf = state["buf"]
                    buf.mul_(mom).add_(g)
                    u = zeropower_via_newtonschulz5(g + mom * buf)
                    if self.use_normuon:
                        state["n_steps"] += 1
                        rb = group["row_beta"]
                        row_e = u.float().pow(2).mean(dim=-1, keepdim=True)
                        if state["n_steps"] == 1:
                            state["row_v"].copy_(row_e.clamp_min(1e-8))
                        else:
                            state["row_v"].mul_(rb).add_(row_e, alpha=1.0 - rb)
                        rv = state["row_v"].clamp_min(1e-8)
                        row_scale = (rv.mean().sqrt() / rv.sqrt()).clamp(0.5, 2.0).to(u.dtype)
                        u = u * row_scale
                    scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                    if wd > 0.0:
                        if self.use_cautious_wd:
                            p.addcmul_(p, (u * p >= 0).to(p.dtype), value=-lr * wd)
                        else:
                            p.mul_(1.0 - lr * wd)
                    p.add_(u, alpha=-lr * scale)
                else:
                    lr = group["lr"]
                    if "step" not in state:
                        state["step"] = 0
                        state["m"] = torch.zeros_like(p)
                        state["v"] = torch.zeros_like(p)
                    state["step"] += 1
                    b1, b2 = group["betas"]
                    state["m"].mul_(b1).add_(g, alpha=1.0 - b1)
                    state["v"].mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    m_hat = state["m"] / (1.0 - b1 ** state["step"])
                    v_hat = state["v"] / (1.0 - b2 ** state["step"])
                    u = m_hat / v_hat.sqrt().add_(group["eps"])
                    if wd > 0.0 and p.ndim >= 2:
                        if self.use_cautious_wd:
                            p.addcmul_(p, (u * p >= 0).to(p.dtype), value=-lr * wd)
                        else:
                            p.mul_(1.0 - lr * wd)
                    p.add_(u, alpha=-lr)
        return loss


def wsd_lr_mult(step: int, total_steps: int, warmup: int, decay_frac: float = 0.25) -> float:
    """1-based step WSD schedule: linear warmup -> 1.0 plateau -> cosine decay to 0.05."""
    if step <= warmup:
        return step / max(1, warmup)
    decay_start = max(warmup + 1, int(round(total_steps * (1.0 - decay_frac))))
    if step <= decay_start:
        return 1.0
    prog = (step - decay_start) / max(1, total_steps - decay_start)
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))


def mom_warmup_val(step: int, warmup: int) -> float:
    return 0.85 + 0.10 * min(1.0, (step - 1) / max(1, warmup - 1))
