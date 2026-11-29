"""H-nets: Pure-PyTorch N-level Hierarchical Byte-Level LM (H-Net x Stable GDN-2)."""

from hnets.model import (
    HierarchicalHNetConfig,
    HierarchicalHNetLM,
    PRESETS,
    apply_weight_programming,
    expand_hierarchical_checkpoint,
    inspect_hierarchical_chunks,
    load_outer_from_stage1,
    make_config,
)
from hnets.optim import (
    NorMuonAdamW,
    mom_warmup_val,
    wsd_lr_mult,
    zeropower_via_newtonschulz5,
)

__all__ = [
    "HierarchicalHNetConfig",
    "HierarchicalHNetLM",
    "PRESETS",
    "apply_weight_programming",
    "expand_hierarchical_checkpoint",
    "inspect_hierarchical_chunks",
    "load_outer_from_stage1",
    "make_config",
    "NorMuonAdamW",
    "mom_warmup_val",
    "wsd_lr_mult",
    "zeropower_via_newtonschulz5",
]
