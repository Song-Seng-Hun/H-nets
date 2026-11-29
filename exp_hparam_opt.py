"""
Hyperparameter Sweep Phase 1: Optimizer & Learning Rate on Final Fixed Model (WP v7).

Uses the exact MuonAdamWHybrid implementation from 02_hnet_hierarchical_train.ipynb
vs AdamW on the final fixed 2L model (256->384, GGGA*2, WP v7, V-blend, Gated Attn,
Center Liquid Lattice, DepthAttnRes D4, 50 steps, valid-only EffRank):

  H0_adamw_8e4     : AdamW, lr=8e-4, wd=0.05 (previous benchmark baseline)
  H1_adamw_12e4    : AdamW, lr=1.2e-3, wd=0.05
  H2_muon_01_3e4   : MuonAdamWHybrid, muon_lr=0.01, adamw_lr=3e-4 (current NB02 default)
  H3_muon_02_6e4   : MuonAdamWHybrid, muon_lr=0.02, adamw_lr=6e-4
  H4_muon_015_8e4  : MuonAdamWHybrid, muon_lr=0.015, adamw_lr=8e-4
"""

from __future__ import annotations

import math
import time
from typing import Dict

import torch

import bench_levels as bl
from bench_wp_v6 import eval_valid_only
from hnet_hierarchical import (
    HierarchicalHNetLM,
    apply_weight_programming,
    make_config,
)


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() if G.is_cuda else G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return (X.T if transposed else X).to(G.dtype)


class MuonAdamWHybrid(torch.optim.Optimizer):
    """Exact copy of NB02 MuonAdamWHybrid."""

    def __init__(self, param_groups, lr: float = 3e-4, muon_lr: float = 0.01, weight_decay: float = 0.05):
        defaults = dict(lr=lr, muon_lr=muon_lr, weight_decay=weight_decay, momentum=0.95, betas=(0.9, 0.95), eps=1e-8)
        super().__init__(param_groups, defaults)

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
                    if "buf" not in state:
                        state["buf"] = torch.zeros_like(p)
                    buf = state["buf"]
                    buf.mul_(group["momentum"]).add_(g)
                    g_orth = zeropower_via_newtonschulz5(g + group["momentum"] * buf)
                    scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(g_orth, alpha=-lr * scale)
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
                    if wd > 0.0 and p.ndim >= 2:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(m_hat, v_hat.sqrt().add_(group["eps"]), value=-lr)
        return loss


def build_opt(model: HierarchicalHNetLM, opt_mode: str, lr: float, muon_lr: float, wd: float):
    if opt_mode == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.95))
    muon_params, adam_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_muon = (
            p.ndim == 2
            and not name.startswith("embed.")
            and not name.startswith("lm_head.")
            and "engram_prior" not in name
        )
        (muon_params if is_muon else adam_params).append(p)
    groups = [
        {"params": muon_params, "use_muon": True, "lr": lr, "muon_lr": muon_lr, "weight_decay": wd},
        {"params": adam_params, "use_muon": False, "lr": lr, "muon_lr": muon_lr, "weight_decay": wd},
    ]
    return MuonAdamWHybrid(groups, lr=lr, muon_lr=muon_lr, weight_decay=wd)


def run_trial(
    label: str,
    base_sd: Dict[str, torch.Tensor],
    cfg,
    opt_mode: str,
    lr: float,
    muon_lr: float,
    wd: float,
    tr_data: torch.Tensor,
    va_data: torch.Tensor,
    multi_x: torch.Tensor,
    multi_y: torch.Tensor,
    device: torch.device,
    steps: int = 50,
    warmup: int = 10,
    batch_size: int = 4,
    seq_len: int = 512,
) -> Dict[str, float]:
    model = HierarchicalHNetLM(cfg).to(device)
    model.load_state_dict(base_sd, strict=True)
    opt = build_opt(model, opt_mode, lr, muon_lr, wd)

    va_x, va_y = bl.get_batch(va_data, 0, batch_size, seq_len, device)
    bl.set_seed(2000)
    t0 = time.perf_counter()
    max_gnorm = 0.0
    model.train()
    for step in range(1, steps + 1):
        mult = min(1.0, step / max(1, warmup)) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / steps)))
        for pg in opt.param_groups:
            pg["lr"] = lr * mult
            if "muon_lr" in pg:
                pg["muon_lr"] = muon_lr * mult
        x, y = bl.get_batch(tr_data, step - 1, batch_size, seq_len, device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            out = model(x, y)
            loss = out["loss"]
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        max_gnorm = max(max_gnorm, gn)
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    s50 = eval_valid_only(model, va_x, va_y)
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
        multi_lm = model(multi_x, multi_y)["lm_loss"].item()

    del model, opt, out, loss, x, y, va_x, va_y
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "label": label,
        "val": s50["lm"],
        "multi": multi_lm,
        "L1_rat": s50["L1_rat"],
        "sigreg": s50["sigreg"],
        "eff_r": s50["eff_r"],
        "max_gn": max_gnorm,
        "sec": elapsed,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_data, va_data, multi_stream = bl.build_streams()
    multi_x = multi_stream[:-1].unsqueeze(0).to(device)
    multi_y = multi_stream[1:].unsqueeze(0).to(device)

    cfg = make_config(
        name="2L_hparam_p1",
        level_dims=[256, 384],
        stage_layers=[2],
        target_ratios=[0.25],
        center_pattern="GGGA*2",
        center_v_mode="vblend",
        center_attn_gate="elem",
        center_depth_mode="attnres",
        center_use_lattice=True,
        lattice_dim=64,
        head_dim=64,
        sigreg_num_slices=64,
    )

    bl.set_seed(1000)
    m0 = HierarchicalHNetLM(cfg).to(device)
    apply_weight_programming(m0, use_haar_v=True)
    base_sd = {k: v.detach().cpu().clone() for k, v in m0.state_dict().items()}
    del m0
    if device.type == "cuda":
        torch.cuda.empty_cache()

    trials = [
        ("H0_adamw_8e4", "adamw", 8e-4, 0.0, 0.05),
        ("H1_adamw_12e4", "adamw", 1.2e-3, 0.0, 0.05),
        ("H2_muon_01_3e4", "muon_adamw", 3e-4, 0.01, 0.05),
        ("H3_muon_02_6e4", "muon_adamw", 6e-4, 0.02, 0.05),
        ("H4_muon_015_8e4", "muon_adamw", 8e-4, 0.015, 0.05),
    ]

    print("=== Hyperparameter Sweep Phase 1: Optimizer & LR (2L 256->384, Final WP v7, 50 steps) ===")
    rows = []
    for label, mode, lr, mlr, wd in trials:
        r = run_trial(label, base_sd, cfg, mode, lr, mlr, wd, tr_data, va_data, multi_x, multi_y, device)
        rows.append(r)
        print(
            f"{r['label']:<16} | val={r['val']:.4f} | multi={r['multi']:.4f} | L1={r['L1_rat']:.3f} | "
            f"sig={r['sigreg']:.4f} | vEffR={r['eff_r']:.1f}% | maxGN={r['max_gn']:.2f} | {r['sec']:.1f}s"
        )

    best = min(rows, key=lambda d: d["val"])
    print(f"\n-> Phase 1 Best Val: {best['label']} (val={best['val']:.4f}, multi={best['multi']:.4f}, vEffR={best['eff_r']:.1f}%)")


if __name__ == "__main__":
    main()
