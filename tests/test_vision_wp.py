"""CPU unit tests for opt-in init-only Vision Weight Programming (`hnets.vision_wp`)."""
from __future__ import annotations

import pytest
import torch

import hnets
from hnets.vision_hit import VisionHiTConfig, VisionHiTEncoder
from hnets.vision_wp import VISION_WP_PRESETS, apply_vision_weight_programming


def _small_cfg(**overrides) -> VisionHiTConfig:
    base = dict(
        in_chans=3,
        img_size=64,
        patch_size=8,
        d_lv1=192,
        d_lv2=384,
        d_lv3=256,
        heads_lv1=6,
        heads_lv2=6,
        heads_lv3=8,
        window_size=4,
        num_slots=16,
        n_registers=4,
        grouping_dc_residual=True,
    )
    base.update(overrides)
    return VisionHiTConfig(**base)


@pytest.mark.parametrize("preset", VISION_WP_PRESETS)
def test_apply_vision_wp_preserves_structure_plasticity_and_rng(preset: str):
    torch.manual_seed(1000)
    m = VisionHiTEncoder(_small_cfg())
    before_keys = list(m.state_dict().keys())
    before_ids = {n: id(p) for n, p in m.named_parameters()}
    before_patch_norms = m.patch_embed.proj.weight.detach().float().reshape(192, -1).norm(dim=1)
    before_rng = torch.get_rng_state().clone()

    info = apply_vision_weight_programming(m, preset=preset, seed=314159)
    after_rng = torch.get_rng_state()

    assert info["preset"] == preset
    assert info["structured_patch_filters"] == 118
    assert torch.equal(before_rng, after_rng), "Global RNG state must remain unchanged"
    assert list(m.state_dict().keys()) == before_keys
    assert {n: id(p) for n, p in m.named_parameters()} == before_ids
    assert all(p.requires_grad for p in m.parameters()), "Zero frozen parameters allowed"
    assert all(torch.isfinite(p).all() for p in m.parameters()), "All weights must be finite"

    # Row norms on patch_embed preserved
    after_patch_norms = m.patch_embed.proj.weight.detach().float().reshape(192, -1).norm(dim=1)
    assert torch.allclose(before_patch_norms, after_patch_norms, atol=1e-4, rtol=1e-3)

    # Gate bias check
    lv1_b = float(m.lv1_stage.block.gate_proj.bias.mean().item())
    lv3_b = float(m.lv3_block.gate_proj.bias.mean().item())
    if preset == "balanced":
        assert abs(lv1_b - 2.0) < 1e-6
        assert abs(lv3_b - 0.4) < 1e-6
    else:
        assert abs(lv1_b - 0.4) < 1e-6
        assert abs(lv3_b - 0.4) < 1e-6

    # Strict checkpoint compatibility with an unprogrammed encoder
    m2 = VisionHiTEncoder(_small_cfg())
    m2.load_state_dict(m.state_dict(), strict=True)


@pytest.mark.parametrize("preset", VISION_WP_PRESETS)
def test_apply_vision_wp_determinism_and_gradients(preset: str):
    torch.manual_seed(123)
    m1 = VisionHiTEncoder(_small_cfg())
    apply_vision_weight_programming(m1, preset=preset, seed=777)

    torch.manual_seed(123)
    m2 = VisionHiTEncoder(_small_cfg())
    apply_vision_weight_programming(m2, preset=preset, seed=777)

    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert n1 == n2
        assert torch.equal(p1, p2), f"Non-deterministic parameter: {n1}"

    x = torch.randn(2, 3, 64, 64)
    pkt = m1(x)
    loss = pkt.tokens.pow(2).mean()
    loss.backward()

    for key in (
        "patch_embed.proj.weight",
        "lv1_stage.block.gate_proj.bias",
        "grouper.key_proj.weight",
        "grouper.value_proj.weight",
        "lv3_block.out_proj.weight",
    ):
        p = dict(m1.named_parameters())[key]
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert float(p.grad.abs().sum().item()) > 0.0, f"Zero grad on {key}"


def test_apply_vision_wp_default_scale_and_tiny_edge_cases():
    # Default patch_size=16, d_lv1=384, d_lv3=1024
    m_def = VisionHiTEncoder(VisionHiTConfig(img_size=128, patch_size=16, d_lv1=384, d_lv2=768, d_lv3=512))
    info_def = hnets.apply_vision_weight_programming(m_def, preset="balanced")
    assert info_def["structured_patch_filters"] == 118
    assert all(torch.isfinite(p).all() for p in m_def.parameters())

    # Tiny config where d_lv1 < n_struct and k_dim <= d_lv1
    m_tiny = VisionHiTEncoder(_small_cfg(d_lv1=64, d_lv2=128, d_lv3=128, heads_lv1=4, heads_lv2=4, heads_lv3=4, num_slots=8))
    info_tiny = apply_vision_weight_programming(m_tiny, preset="zero_shot")
    assert info_tiny["structured_patch_filters"] == 64
    out = m_tiny(torch.randn(1, 3, 64, 64))
    assert torch.isfinite(out.tokens).all()

    with pytest.raises(ValueError):
        apply_vision_weight_programming(m_tiny, preset="invalid_preset")
