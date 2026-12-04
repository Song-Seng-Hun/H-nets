"""Tests for N1 causal spatial slot ordering and query-guided regrouping from h1 cache."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch

from hnets.vision_hit import (
    CentralPrefixAdapter,
    VisionHiTConfig,
    VisionHiTEncoder,
    VisionPacket,
    order_vision_packet,
)


def make_cfg(size=(96, 160), **kw) -> VisionHiTConfig:
    base = dict(
        img_size=size,
        patch_size=8,
        window_size=4,
        d_lv1=16,
        d_lv2=32,
        d_lv3=64,
        heads_lv1=2,
        heads_lv2=4,
        heads_lv3=4,
        num_slots=8,
        ffn_mult=2.0,
    )
    base.update(kw)
    return VisionHiTConfig(**base)


def test_order_vision_packet_dc_pinned_and_aligned_permutation():
    """Slot 0 stays pinned when keep_first=True; detail slots sort spatially with aligned fields."""
    torch.set_num_threads(2)
    B, K, D, N = 2, 5, 4, 6
    # Deliberately out-of-order coords for slots 1..4
    coords = torch.tensor(
        [
            [[0.5, 0.5], [0.8, 0.9], [0.2, 0.1], [0.7, 0.1], [0.1, 0.8]],
            [[0.5, 0.5], [0.9, 0.2], [0.1, 0.9], [0.2, 0.2], [0.8, 0.8]],
        ],
        dtype=torch.float32,
    )
    tokens = torch.arange(B * K * D, dtype=torch.float32).view(B, K, D)
    valid = torch.tensor([[True, True, True, False, True], [True, True, True, True, True]])
    attn = torch.arange(B * K * N, dtype=torch.float32).view(B, K, N)
    pkt = VisionPacket(tokens=tokens, valid=valid, slot_coords=coords, attn_weights=attn)

    ordered = order_vision_packet(pkt, mode="row_major", keep_first=True)
    # Slot 0 (DC) must remain untouched at index 0
    assert torch.equal(ordered.tokens[:, 0], pkt.tokens[:, 0])
    assert torch.equal(ordered.slot_coords[:, 0], pkt.slot_coords[:, 0])
    # Row 0: slot 3 is invalid -> must move to the very end (index 4); valid slots 2(0.2,0.1), 4(0.1,0.8), 1(0.8,0.9)
    assert not ordered.valid[0, 4].item()
    assert ordered.valid[0, :4].all()
    assert torch.equal(ordered.tokens[0, 1], pkt.tokens[0, 2])
    assert torch.equal(ordered.tokens[0, 2], pkt.tokens[0, 4])
    assert torch.equal(ordered.tokens[0, 3], pkt.tokens[0, 1])
    assert torch.equal(ordered.attn_weights[0, 1], pkt.attn_weights[0, 2])

    # Morton Z-order also preserves DC at 0 and keeps all fields aligned
    morton = order_vision_packet(pkt, mode="morton", keep_first=True)
    assert torch.equal(morton.tokens[:, 0], pkt.tokens[:, 0])
    assert not morton.valid[0, 4].item()
    assert torch.equal(order_vision_packet(pkt, mode="none").tokens, pkt.tokens)


def test_central_prefix_adapter_slot_order_option_zero_extra_params():
    """CentralPrefixAdapter slot_order adds 0 parameters and stays checkpoint-compatible."""
    torch.set_num_threads(2)
    a = CentralPrefixAdapter(32, slot_order="none")
    b = CentralPrefixAdapter(32, slot_order="row_major")
    assert a.state_dict().keys() == b.state_dict().keys()
    b.load_state_dict(a.state_dict(), strict=True)
    with pytest.raises(ValueError):
        CentralPrefixAdapter(32, slot_order="invalid")


def test_regroup_from_cache_neutral_parity_and_query_concentration():
    """Neutral regroup matches encode_with_cache bit-for-bit; query shifts slots to target region."""
    torch.set_num_threads(2)
    torch.manual_seed(42)
    enc = VisionHiTEncoder(make_cfg((96, 160), num_slots=16)).eval()
    x = torch.rand(2, 3, 96, 160)
    with torch.no_grad():
        pkt_ref, cache = enc.encode_with_cache(x)
        pkt_neutral, cache_neutral = enc.regroup_from_cache(cache, query_vec=None, query_strength=0.0)
        assert torch.equal(pkt_neutral.tokens, pkt_ref.tokens)
        assert torch.equal(pkt_neutral.slot_coords, pkt_ref.slot_coords)
        assert torch.equal(cache_neutral.lv1_assign, cache.lv1_assign)

        # Bias strongly toward top-left quadrant (Hp=12, Wp=20 -> rows 0..5, cols 0..9)
        Hp, Wp = cache.grid_lv1
        patch_bias = torch.zeros((2, Hp, Wp))
        patch_bias[:, :6, :10] = 1.0
        pkt_tl, cache_tl = enc.regroup_from_cache(cache, patch_bias=patch_bias.reshape(2, -1), query_strength=4.0)

        # Count detail slot centers landing inside top-left quadrant (u < 0.5 and v < 0.5)
        c_ref = pkt_ref.slot_coords[:, 1:]
        c_tl = pkt_tl.slot_coords[:, 1:]
        in_tl_ref = ((c_ref[..., 0] < 0.5) & (c_ref[..., 1] < 0.5)).float().mean().item()
        in_tl_q = ((c_tl[..., 0] < 0.5) & (c_tl[..., 1] < 0.5)).float().mean().item()
        assert in_tl_q > in_tl_ref + 0.15

        # Query-vec path (cosine against h1) produces finite distinct tokens
        q_vec = cache.h1[:, :10].mean(dim=1)
        pkt_qv, _ = enc.regroup_from_cache(cache, query_vec=q_vec, query_strength=3.0)
        assert torch.isfinite(pkt_qv.tokens).all()
        assert not torch.equal(pkt_qv.tokens, pkt_ref.tokens)


def test_regroup_gradients_and_validation():
    """regroup_from_cache backpropagates cleanly and rejects invalid inputs."""
    torch.set_num_threads(2)
    torch.manual_seed(7)
    enc = VisionHiTEncoder(make_cfg((96, 160))).train()
    x = torch.rand(1, 3, 96, 160)
    _, cache = enc.encode_with_cache(x)
    q_vec = torch.randn(1, 16, requires_grad=True)
    pkt, _ = enc.regroup_from_cache(cache, query_vec=q_vec, query_strength=2.0)
    pkt.tokens.square().mean().backward()
    assert q_vec.grad is not None and torch.isfinite(q_vec.grad).all()

    with pytest.raises(ValueError):
        enc.regroup_from_cache(cache, query_vec=q_vec.detach(), patch_bias=torch.zeros(1, 240))
    with pytest.raises(ValueError):
        enc.regroup_from_cache(cache, query_strength=-1.0)
    with pytest.raises(ValueError):
        enc.regroup_from_cache(cache, query_vec=torch.randn(2, 16))  # batch mismatch
