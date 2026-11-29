"""
WSM / Model Soup Checkpoint Averaging Utility for HierarchicalHNetLM.

Averages floating-point model weights across N late-stage checkpoints (e.g. final
2-3 checkpoints from a WSD decay phase or multiple annealing branches) while keeping
non-floating buffers intact. Writes output atomically.

Usage:
  python E:\dev\ml_proj\merge_checkpoints.py \
      --inputs E:\dev\ml_proj\checkpoints\2L_110M_local\step_04000.pt \
               E:\dev\ml_proj\checkpoints\2L_110M_local\step_05000.pt \
      --output E:\dev\ml_proj\checkpoints\2L_110M_local\soup_4k_5k.pt
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch


@torch.no_grad()
def merge_state_dicts(
    state_dicts: Sequence[Dict[str, torch.Tensor]],
    weights: Optional[Sequence[float]] = None,
) -> Dict[str, torch.Tensor]:
    if not state_dicts:
        raise ValueError("At least one state_dict is required for merging.")
    n = len(state_dicts)
    if weights is None:
        w = [1.0 / n] * n
    else:
        if len(weights) != n:
            raise ValueError(f"weights length ({len(weights)}) != state_dicts length ({n})")
        total = float(sum(weights))
        if total <= 0.0:
            raise ValueError("Sum of weights must be positive.")
        w = [float(x) / total for x in weights]

    keys = list(state_dicts[0].keys())
    for idx, sd in enumerate(state_dicts[1:], start=1):
        if list(sd.keys()) != keys:
            raise ValueError(f"State dict #{idx} key mismatch with #0.")

    merged: Dict[str, torch.Tensor] = {}
    for k in keys:
        t0 = state_dicts[0][k]
        if torch.is_floating_point(t0):
            acc = t0.detach().float() * w[0]
            for sd, wi in zip(state_dicts[1:], w[1:]):
                if sd[k].shape != t0.shape:
                    raise ValueError(f"Shape mismatch on '{k}': {tuple(sd[k].shape)} vs {tuple(t0.shape)}")
                acc.add_(sd[k].detach().float(), alpha=wi)
            merged[k] = acc.to(dtype=t0.dtype)
        else:
            merged[k] = t0.detach().clone()
    return merged


def merge_checkpoint_files(
    input_paths: Sequence[Path],
    output_path: Path,
    weights: Optional[Sequence[float]] = None,
) -> Path:
    ckpts = [torch.load(p, map_location="cpu", weights_only=False) for p in input_paths]
    sds = [c["model"] if isinstance(c, dict) and "model" in c else c for c in ckpts]
    merged_sd = merge_state_dicts(sds, weights=weights)

    meta = ckpts[-1] if isinstance(ckpts[-1], dict) else {}
    payload = {
        "preset": meta.get("preset", "unknown"),
        "merged_from": [str(p) for p in input_paths],
        "weights": list(weights) if weights is not None else [1.0 / len(input_paths)] * len(input_paths),
        "model": merged_sd,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, output_path)
    return output_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Average N HierarchicalHNetLM checkpoints (WSM / Model Soup).")
    ap.add_argument("--inputs", nargs="+", required=True, help="List of .pt checkpoint paths to merge")
    ap.add_argument("--output", type=str, required=True, help="Output merged .pt path")
    ap.add_argument("--weights", nargs="+", type=float, default=None, help="Optional relative weights per checkpoint")
    args = ap.parse_args()

    in_paths = [Path(p) for p in args.inputs]
    for p in in_paths:
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
    out_path = merge_checkpoint_files(in_paths, Path(args.output), weights=args.weights)
    print(f"Merged {len(in_paths)} checkpoints -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
