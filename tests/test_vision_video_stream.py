"""Streaming video slot carry-over and delta temporal compression contracts; CPU only."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch

def test_tpatch4_video_uses_latest_four_and_replicates_startup():
    from hnets.vision_hit import VisionHiTEncoder,VisionHiTConfig
    torch.set_num_threads(2)
    model=VisionHiTEncoder(VisionHiTConfig(img_size=64,t_patch=4,d_lv1=32,d_lv2=64,d_lv3=64,heads_lv1=4,heads_lv2=4,heads_lv3=4,window_size=2,num_slots=4,n_registers=2)).eval()
    seen=[]
    hook=model.patch_embed.proj.register_forward_pre_hook(lambda m,a:seen.append(a[0][0,0,:,0,0].tolist()))
    video=torch.arange(6,dtype=torch.float32).view(1,1,6,1,1).expand(1,3,6,64,64)
    with torch.no_grad():packets,state,_=model.encode_video(video)
    hook.remove()
    assert seen==[[0,0,0,0],[0,0,0,1],[0,0,1,2],[0,1,2,3],[1,2,3,4],[2,3,4,5]]
    assert len(packets)==6 and state.prev_frame.shape==(1,3,4,64,64)

from hnets.vision_hit import VisionHiTConfig, VisionHiTEncoder, VisionStreamState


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


@pytest.mark.parametrize("size,mode", [((64, 64), "dynamic_merge"), ((96, 160), "dynamic_merge"), ((64, 64), "fixed")])
def test_stream_step_frame0_matches_forward_bit_exact(size, mode):
    """Frame 0 with state=None must match single-frame forward() bit-for-bit."""
    torch.set_num_threads(2)
    torch.manual_seed(17)
    enc = VisionHiTEncoder(make_cfg(size, grouping_mode=mode)).eval()
    x = torch.rand(2, 3, *size)
    with torch.no_grad():
        pkt_ref = enc(x, frame_id=7, capture_time=0.5, available_at=0.6, source_id="cam0")
        pkt_s, state = enc.encode_stream_step(
            x, None, frame_id=7, capture_time=0.5, available_at=0.6, source_id="cam0"
        )
    assert torch.equal(pkt_s.tokens, pkt_ref.tokens)
    assert torch.equal(pkt_s.slot_coords, pkt_ref.slot_coords)
    assert torch.equal(pkt_s.attn_weights, pkt_ref.attn_weights)
    assert pkt_s.frame_id == 7 and pkt_s.capture_time == 0.5 and pkt_s.source_id == "cam0"
    assert isinstance(state, VisionStreamState)
    assert state.skipped_windows == 0 and state.total_windows > 0
    if mode == "dynamic_merge":
        assert state.slot_queries is not None and state.slot_centers is not None
        assert not state.slot_queries.requires_grad and not state.slot_centers.requires_grad
    else:
        assert state.slot_queries is None and state.slot_centers is None


def test_delta_full_frame_skip_and_partial_window_skip():
    """Identical frame triggers full skip; 1-window edit recomputes only changed window."""
    torch.set_num_threads(2)
    torch.manual_seed(23)
    # 96x160 with patch=8, window=4 -> grid 12x20 -> 3x5 = 15 windows per image
    enc = VisionHiTEncoder(make_cfg((96, 160))).eval()
    f0 = torch.rand(2, 3, 96, 160)
    with torch.no_grad():
        p0, s0 = enc.encode_stream_step(f0, None, frame_delta_tau=0.012, window_delta_tau=0.025, frame_id=0)
        # Identical next frame -> full-frame skip
        p1, s1 = enc.encode_stream_step(
            f0.clone(), s0, frame_delta_tau=0.012, window_delta_tau=0.025, frame_id=1, capture_time=0.1
        )
        assert s1.skipped_windows == s1.total_windows == 2 * 15
        assert torch.equal(p1.tokens, p0.tokens)
        assert p1.frame_id == 1 and p1.capture_time == 0.1

        # Modify only top-left 32x32 window (1 of 15 windows) on both batch items
        f2 = f0.clone()
        f2[:, :, :32, :32] = (f2[:, :, :32, :32] + 0.5).clamp(0.0, 1.0)
        p2, s2 = enc.encode_stream_step(
            f2, s1, frame_delta_tau=0.012, window_delta_tau=0.025, frame_id=2, capture_time=0.2
        )
        assert s2.total_windows == 2 * 15
        assert s2.skipped_windows == 2 * 14
        assert not torch.equal(p2.tokens, p1.tokens)
        # Untouched bottom-right patches in h1 must match cached prev_h1 exactly
        h1_prev_2d = s1.prev_h1.view(2, 12, 20, 16)
        h1_cur_2d = s2.prev_h1.view(2, 12, 20, 16)
        assert torch.equal(h1_cur_2d[:, 4:, :, :], h1_prev_2d[:, 4:, :, :])
        assert torch.equal(h1_cur_2d[:, :4, 4:, :], h1_prev_2d[:, :4, 4:, :])
        assert not torch.equal(h1_cur_2d[:, :4, :4, :], h1_prev_2d[:, :4, :4, :])


def test_encode_video_carry_over_gradients_and_stats():
    """encode_video streams [B,C,T,H,W], tracks skip stats, and keeps gradients finite."""
    torch.set_num_threads(2)
    torch.manual_seed(31)
    enc = VisionHiTEncoder(make_cfg((96, 160))).train()
    base = torch.rand(1, 3, 96, 160)
    # T=4: move, pause, move, pause
    f0 = base
    f1 = base.clone()
    f2 = base.clone()
    f2[:, :, 32:64, 64:96] = (f2[:, :, 32:64, 64:96] + 0.4).clamp(0.0, 1.0)
    f3 = f2.clone()
    video = torch.stack([f0, f1, f2, f3], dim=2)  # [1, 3, 4, 96, 160]

    pkts, state, stats = enc.encode_video(
        video, carry_alpha=0.8, frame_delta_tau=0.01, window_delta_tau=0.02, fps=20.0
    )
    assert len(pkts) == 4
    assert [p.frame_id for p in pkts] == [0, 1, 2, 3]
    assert pkts[2].capture_time == pytest.approx(0.1)
    assert stats["skip_ratio"] > 0.5
    assert state.prev_frame.shape == (1, 3, 96, 160)

    loss = sum(p.tokens.square().mean() for p in pkts)
    loss.backward()
    assert enc.patch_embed.proj.weight.grad is not None
    assert torch.isfinite(enc.patch_embed.proj.weight.grad).all()
    assert enc.patch_embed.proj.weight.grad.abs().sum() > 0


def test_stream_validation_rejects_bad_inputs():
    """Invalid thresholds, carry_alpha, shapes, or mismatched stream state raise ValueError."""
    torch.set_num_threads(2)
    enc = VisionHiTEncoder(make_cfg((96, 160))).eval()
    x = torch.rand(2, 3, 96, 160)
    _, st = enc.encode_stream_step(x, None)

    with pytest.raises(ValueError):
        enc.encode_stream_step(x, st, carry_alpha=1.5)
    with pytest.raises(ValueError):
        enc.encode_stream_step(x, st, frame_delta_tau=-0.01)
    with pytest.raises(ValueError):
        enc.encode_stream_step(x, st, window_delta_tau=float("nan"))
    with pytest.raises(ValueError):
        enc.encode_stream_step(torch.rand(1, 3, 96, 160), st)  # batch size mismatch
    with pytest.raises(ValueError):
        enc.encode_video(torch.rand(1, 3, 0, 96, 160))
    with pytest.raises(ValueError):
        enc.encode_video(torch.rand(1, 3, 2, 96, 160), fps=0.0)
