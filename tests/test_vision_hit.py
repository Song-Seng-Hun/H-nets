"""CPU-only verification suite for HiT v0.1 (`hnets/vision_hit.py`).

Tests all v0.1 & R11 gates without touching the GPU:
  1. Full-scale v0.1 shape, coordinate range, and parameter budget report.
  2. Attention normalization (A/P rows sum to 1.0, non-negative).
  3. Batch & padding independence (valid=False cannot leak into valid rows).
  4. Frozen-LM autograd gradient flow down to PatchEmbed3D first Conv3d.
  5. Exact Step-0 text-only parity (vision_packet=None -> max_diff == 0.0).
  6. Prefix vs Streaming Append parity (R11 B2-R11) on CentralHybridLM.
  7. 2-Frame Append causality (Image1 -> Text1 -> Image2 -> Text2; Image2 never affects Text1).
  8. Actual visual information transfer (image vs zero-prefix / shuffled image).
"""

from __future__ import annotations

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from hnets.model import (
    CenterSpec,
    HierarchicalHNetConfig,
    HierarchicalHNetLM,
    StageSpec,
)
from hnets.vision_hit import (
    CentralPrefixAdapter,
    VisionHiTAutoEncoder,
    VisionHiTConfig,
    VisionHiTEncoder,
    VisionHNetLM,
    VisionPacket,
)


def _tiny_lm(center_dim: int = 64) -> HierarchicalHNetLM:
    cfg = HierarchicalHNetConfig(
        name="tiny_test_2l",
        stages=(
            StageSpec(
                dim=32,
                enc_layers=1,
                dec_layers=1,
                target_ratio=0.5,
                head_dim=16,
                gdn_chunk_size=8,
                gate_rank=16,
                skip_dropout=0.0,
            ),
        ),
        center=CenterSpec(
            dim=center_dim,
            pattern="GGA",
            head_dim=16,
            kv_ratio=2,
            n_sinks=2,
            gdn_chunk_size=8,
            gate_rank=16,
            v_mode="vblend",
            attn_gate="elem",
            depth_mode="attnres",
            use_lattice=True,
            lattice_dim=16,
        ),
        n_depth_regs=2,
        attnres_dyn_rank=8,
        sigreg_num_slices=16,
    )
    return HierarchicalHNetLM(cfg)


def _tiny_vision_cfg(center_dim: int = 64, num_slots: int = 8) -> VisionHiTConfig:
    return VisionHiTConfig(
        img_size=64,
        patch_size=8,   # 8x8 -> Lv1=64, Lv2=4x4=16
        d_lv1=32,
        d_lv2=48,
        d_lv3=center_dim,
        heads_lv1=4,
        heads_lv2=4,
        heads_lv3=4,
        window_size=4,
        num_slots=num_slots,
        ffn_mult=2.0,
        gate_mode="elem",
        n_registers=2,
    )


def test_full_v01_budget_and_shapes() -> None:
    torch.manual_seed(0)
    cfg = VisionHiTConfig()  # Official v0.1: 256x256 -> 384 -> 768 -> 1024, K=32
    enc = VisionHiTEncoder(cfg).eval()
    adapter = CentralPrefixAdapter(center_dim=1024, init_scale=cfg.adapter_init_scale).eval()

    enc_params = sum(p.numel() for p in enc.parameters())
    adp_params = sum(p.numel() for p in adapter.parameters())
    img = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        pkt = enc(img, frame_id=7, capture_time=1.25, available_at=1.27)
        proj = adapter.project_vision(pkt)

    assert pkt.tokens.shape == (1, 32, 1024)
    assert pkt.valid.shape == (1, 32) and bool(pkt.valid.all())
    assert pkt.slot_coords.shape == (1, 32, 2)
    assert float(pkt.slot_coords.min()) >= 0.0 and float(pkt.slot_coords.max()) <= 1.0
    assert pkt.attn_weights.shape == (1, 32, 256)
    assert proj.shape == (1, 32, 1024)
    assert torch.isfinite(pkt.tokens).all() and torch.isfinite(proj).all()

    row_sums = pkt.attn_weights.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)
    assert float(pkt.attn_weights.min()) >= 0.0
    print(f"[PASS] v0.1 full budget: encoder={enc_params/1e6:.2f}M, adapter={adp_params/1e6:.2f}M, slots={tuple(pkt.tokens.shape)}")


def test_batch_and_padding_independence() -> None:
    torch.manual_seed(1)
    vcfg = _tiny_vision_cfg()
    enc = VisionHiTEncoder(vcfg).eval()
    img0 = torch.randn(1, 3, 64, 64)
    img1a = torch.randn(1, 3, 64, 64)
    img1b = torch.randn(1, 3, 64, 64) * 50.0

    with torch.no_grad():
        pa = enc(torch.cat([img0, img1a], dim=0))
        pb = enc(torch.cat([img0, img1b], dim=0))
    diff = (pa.tokens[0] - pb.tokens[0]).abs().max().item()
    assert diff < 1e-5, f"Batch leakage in encoder: {diff}"

    # Padding independence inside CentralPrefixAdapter.forward_center
    lm = _tiny_lm(center_dim=vcfg.d_lv3).eval()
    center = lm.body.inner
    adapter = CentralPrefixAdapter(center_dim=vcfg.d_lv3).eval()
    txt = torch.randn(2, 6, vcfg.d_lv3)
    txt_valid = torch.tensor([[True, True, True, True, False, False], [True, True, True, True, True, True]])
    vis_valid_a = torch.ones(2, vcfg.num_slots, dtype=torch.bool)
    vis_valid_a[0, -2:] = False
    pkt_a = VisionPacket(tokens=pa.tokens.clone(), valid=vis_valid_a, slot_coords=pa.slot_coords, attn_weights=pa.attn_weights)
    pkt_b_tok = pa.tokens.clone()
    pkt_b_tok[0, -2:] = 999.0  # masked vision slots
    pkt_b = VisionPacket(tokens=pkt_b_tok, valid=vis_valid_a, slot_coords=pa.slot_coords, attn_weights=pa.attn_weights)

    with torch.no_grad():
        out_a, _ = adapter.forward_center(center, pkt_a, txt, txt_valid)
        out_b, _ = adapter.forward_center(center, pkt_b, txt, txt_valid)
    pad_diff = (out_a[0, :4] - out_b[0, :4]).abs().max().item()
    assert pad_diff < 1e-5, f"Masked vision slot leaked: {pad_diff}"
    assert (out_a[0, 4:] == 0).all()
    print(f"[PASS] batch & padding independence: batch_diff={diff:.2e}, pad_diff={pad_diff:.2e}")


def test_text_only_step0_parity_and_frozen_gradient() -> None:
    torch.manual_seed(2)
    lm = _tiny_lm(center_dim=64).eval()
    vcfg = _tiny_vision_cfg(center_dim=64)
    vlm = VisionHNetLM(lm, vcfg).eval()

    x = torch.randint(32, 122, (2, 16))
    with torch.no_grad():
        ref = lm(x, compute_aux=False)["logits"]
        got = vlm(x, vision_packet=None, compute_aux=False)["logits"]
    parity_diff = (ref - got).abs().max().item()
    assert parity_diff == 0.0, f"Text-only Step-0 parity broken: {parity_diff}"

    # Phase-1 frozen LM gradient flow test (must NOT use no_grad inside forward)
    vlm.train()
    vlm.freeze_lm()
    images = torch.randn(2, 3, 64, 64)
    targets = torch.randint(32, 122, (2, 16))
    out = vlm(x, target_ids=targets, images=images, compute_aux=False)
    out["loss"].backward()

    conv_grad = vlm.vision_encoder.patch_embed.proj.weight.grad
    assert conv_grad is not None and torch.isfinite(conv_grad).all() and conv_grad.abs().sum().item() > 0.0
    scale_grad = vlm.prefix_adapter.vis_scale.grad
    assert scale_grad is not None and torch.isfinite(scale_grad).all() and scale_grad.abs().sum().item() > 0.0
    assert all(p.grad is None for p in vlm.lm.parameters())
    print(f"[PASS] Step-0 text parity={parity_diff:.1e}, frozen-LM vision grad={conv_grad.norm().item():.4e}")


def test_prefix_vs_append_parity_and_two_frame_causality() -> None:
    torch.manual_seed(3)
    vcfg = _tiny_vision_cfg(center_dim=64, num_slots=6)
    lm = _tiny_lm(center_dim=64).eval()
    center = lm.body.inner
    enc = VisionHiTEncoder(vcfg).eval()
    adapter = CentralPrefixAdapter(center_dim=64).eval()

    img1 = torch.randn(1, 3, 64, 64)
    img2a = torch.randn(1, 3, 64, 64)
    img2b = torch.randn(1, 3, 64, 64) * 5.0 + 3.0
    txt1 = torch.randn(1, 5, 64)
    txt2 = torch.randn(1, 4, 64)
    txt1_valid = torch.ones(1, 5, dtype=torch.bool)
    txt1_pos = torch.tensor([[0, 2, 5, 9, 12]], dtype=torch.long)

    with torch.no_grad():
        pkt1 = enc(img1, frame_id=1)
        # Path A: batch Prefix forward([Image1, Text1])
        batch_out, _ = adapter.forward_center(center, pkt1, txt1, txt1_valid, text_byte_pos=txt1_pos, cum_ratio=0.5)
        # Path B: streaming Append(Image1) -> Append(Text1)
        _, st1 = adapter.append_vision_to_center(center, pkt1, center_state=None, cum_ratio=0.5)
        stream_out1, st1_txt = adapter.append_text_to_center(center, txt1, center_state=st1, byte_pos=txt1_pos, cum_ratio=0.5)

    # Note: CausalAttnBlock v_mode="vblend" blends across the modal boundary in both paths identically
    # because both compute the exact same [Image1, Text1] sequence positions and dt_norm.
    pa_diff = (batch_out - stream_out1).abs().max().item()
    assert pa_diff < 1e-4, f"Prefix vs Append parity mismatch: {pa_diff}"

    # 2-Frame Append causality: Image1 -> Text1 -> Image2 -> Text2
    with torch.no_grad():
        pkt2a = enc(img2a, frame_id=2)
        pkt2b = enc(img2b, frame_id=2)
        _, st2a = adapter.append_vision_to_center(center, pkt2a, center_state=st1_txt, cum_ratio=0.5)
        out2a, _ = adapter.append_text_to_center(center, txt2, center_state=st2a, cum_ratio=0.5)

        _, st2b = adapter.append_vision_to_center(center, pkt2b, center_state=st1_txt, cum_ratio=0.5)
        out2b, _ = adapter.append_text_to_center(center, txt2, center_state=st2b, cum_ratio=0.5)

    frame2_effect = (out2a - out2b).abs().max().item()
    assert frame2_effect > 1e-4, f"Frame2 did not affect Text2 output: {frame2_effect}"
    print(f"[PASS] Prefix<->Append parity={pa_diff:.2e}, 2-frame append effect={frame2_effect:.4e}")


def test_visual_information_transfer_vs_zero_and_shuffle() -> None:
    torch.manual_seed(4)
    lm = _tiny_lm(center_dim=64).eval()
    vcfg = _tiny_vision_cfg(center_dim=64)
    vlm = VisionHNetLM(lm, vcfg).eval()

    x = torch.randint(32, 122, (2, 12))
    img_a = torch.randn(2, 3, 64, 64)
    img_shuf = img_a.flip(0)
    with torch.no_grad():
        logits_real = vlm(x, images=img_a, compute_aux=False)["logits"]
        logits_shuf = vlm(x, images=img_shuf, compute_aux=False)["logits"]
        pkt_zero = VisionPacket(
            tokens=torch.zeros(2, vcfg.num_slots, 64),
            valid=torch.ones(2, vcfg.num_slots, dtype=torch.bool),
            slot_coords=torch.full((2, vcfg.num_slots, 2), 0.5),
            attn_weights=torch.full((2, vcfg.num_slots, 16), 1.0 / 16.0),
        )
        logits_zero = vlm(x, vision_packet=pkt_zero, compute_aux=False)["logits"]

    diff_shuf = (logits_real - logits_shuf).abs().max().item()
    diff_zero = (logits_real - logits_zero).abs().max().item()
    assert diff_shuf > 1e-4 and diff_zero > 1e-4
    print(f"[PASS] visual signal transfer: vs_shuffle={diff_shuf:.4e}, vs_zero={diff_zero:.4e}")


def test_codex_p2_regressions() -> None:
    """Regression tests for all 3 P2 parity bugs found in Codex code review."""
    torch.manual_seed(17)
    vcfg = _tiny_vision_cfg(center_dim=64, num_slots=6)
    lm = _tiny_lm(center_dim=64).eval()
    center = lm.body.inner
    enc = VisionHiTEncoder(vcfg).eval()
    adapter = CentralPrefixAdapter(center_dim=64).eval()

    img = torch.randn(1, 3, 64, 64)
    txt = torch.randn(1, 5, 64)
    txt_valid = torch.ones(1, 5, dtype=torch.bool)
    pos_full = torch.tensor([[0, 2, 5, 9, 12]], dtype=torch.long)

    with torch.no_grad():
        pkt = enc(img, frame_id=1)

        # P2-1: Split Append [0, 2] + [5, 9, 12] must match single Append [0, 2, 5, 9, 12]
        _, st_vis = adapter.append_vision_to_center(center, pkt, center_state=None, cum_ratio=0.5)
        out_single, st_single = adapter.append_text_to_center(center, txt, center_state=st_vis, byte_pos=pos_full, cum_ratio=0.5)

        out_p1, st_p1 = adapter.append_text_to_center(center, txt[:, :2], center_state=st_vis, byte_pos=pos_full[:, :2], cum_ratio=0.5)
        out_p2, st_p2 = adapter.append_text_to_center(center, txt[:, 2:], center_state=st_p1, byte_pos=pos_full[:, 2:], cum_ratio=0.5)
        out_split = torch.cat([out_p1, out_p2], dim=1)
        split_diff = (out_single - out_split).abs().max().item()
        assert st_single["last_byte_pos"] == st_p2["last_byte_pos"]
        assert split_diff < 1e-5, f"P2-1 split append gap bug: {split_diff}"

        # P2-2: Padded vision packet (4 valid + 2 invalid) Prefix == compact Prefix == padded Append
        vis_valid = torch.tensor([[True, True, True, True, False, False]])
        pkt_padded = VisionPacket(tokens=pkt.tokens.clone(), valid=vis_valid, slot_coords=pkt.slot_coords, attn_weights=pkt.attn_weights)
        pkt_compact = VisionPacket(
            tokens=pkt.tokens[:, :4].clone(),
            valid=torch.ones(1, 4, dtype=torch.bool),
            slot_coords=pkt.slot_coords[:, :4],
            attn_weights=pkt.attn_weights[:, :4],
        )
        pref_pad, _ = adapter.forward_center(center, pkt_padded, txt, txt_valid, text_byte_pos=pos_full, cum_ratio=0.5)
        pref_cmp, _ = adapter.forward_center(center, pkt_compact, txt, txt_valid, text_byte_pos=pos_full, cum_ratio=0.5)
        _, st_pad = adapter.append_vision_to_center(center, pkt_padded, center_state=None, cum_ratio=0.5)
        app_pad, _ = adapter.append_text_to_center(center, txt, center_state=st_pad, byte_pos=pos_full, cum_ratio=0.5)

        pad_vs_cmp = (pref_pad - pref_cmp).abs().max().item()
        pad_vs_app = (pref_pad - app_pad).abs().max().item()
        assert pad_vs_cmp < 1e-5, f"P2-2 padded vs compact Prefix mismatch: {pad_vs_cmp}"
        assert pad_vs_app < 1e-4, f"P2-2 padded Prefix vs Append mismatch: {pad_vs_app}"

        # P2-3: After training text_w2 != 0, text-only batch == text-only Append, and vision+text batch == vision+text Append
        adapter.text_w2.weight.copy_(torch.randn_like(adapter.text_w2.weight) * 0.03)
        txt_batch_no_vis, _ = adapter.forward_center(center, None, txt, txt_valid, text_byte_pos=pos_full, cum_ratio=0.5)
        txt_app_no_vis, _ = adapter.append_text_to_center(center, txt, center_state=None, byte_pos=pos_full, cum_ratio=0.5)
        no_vis_diff = (txt_batch_no_vis - txt_app_no_vis).abs().max().item()
        assert no_vis_diff < 1e-4, f"P2-3 trained adapter text-only batch vs Append mismatch: {no_vis_diff}"

        vis_batch_trained, _ = adapter.forward_center(center, pkt, txt, txt_valid, text_byte_pos=pos_full, cum_ratio=0.5)
        _, st_vt = adapter.append_vision_to_center(center, pkt, center_state=None, cum_ratio=0.5)
        vis_app_trained, _ = adapter.append_text_to_center(center, txt, center_state=st_vt, byte_pos=pos_full, cum_ratio=0.5)
        vis_trained_diff = (vis_batch_trained - vis_app_trained).abs().max().item()
        assert vis_trained_diff < 1e-4, f"P2-3 trained adapter vision batch vs Append mismatch: {vis_trained_diff}"

    print(
        f"[PASS] Codex P2 regressions: split={split_diff:.2e}, "
        f"pad_cmp={pad_vs_cmp:.2e}, pad_app={pad_vs_app:.2e}, "
        f"trained_txt={no_vis_diff:.2e}, trained_vis={vis_trained_diff:.2e}"
    )


def test_vision_hit_decoder_and_flow_generation() -> None:
    torch.manual_seed(11)
    # 1. Full v0.1 parameter budget with symmetric VAE-Free pixel decoder
    full_ae = VisionHiTAutoEncoder(VisionHiTConfig(with_decoder=True)).eval()
    dec_params = sum(p.numel() for p in full_ae.decoder.parameters())

    # 2. Tiny U-Net reconstruction, skip-off bottleneck check, Flow loss + pixel sampling
    vcfg = _tiny_vision_cfg(center_dim=64, num_slots=8)
    ae = VisionHiTAutoEncoder(vcfg)
    img = torch.randn(2, 3, 64, 64)

    ae.eval()
    with torch.no_grad():
        rec_id, _ = ae.reconstruct(img, allow_skip=False)
        rec_zero_z, _ = ae.reconstruct(img, center_fn=lambda pkt: torch.zeros_like(pkt.tokens), allow_skip=False)
    assert rec_id.shape == img.shape and torch.isfinite(rec_id).all()
    z_effect = (rec_id - rec_zero_z).abs().max().item()
    assert z_effect > 1e-4, f"Vision decoder ignored lv3 bottleneck: {z_effect}"

    # 3. VAE-Free pixel Flow Matching loss + end-to-end gradient to encoder Conv3d & decoder pixel_head
    ae.train()
    loss = ae.flow_loss(img)
    assert torch.isfinite(loss)
    loss.backward()
    enc_g = ae.encoder.patch_embed.proj.weight.grad
    dec_g = ae.decoder.pixel_head.weight.grad
    assert enc_g is not None and torch.isfinite(enc_g).all() and enc_g.abs().sum().item() > 0.0
    assert dec_g is not None and torch.isfinite(dec_g).all() and dec_g.abs().sum().item() > 0.0

    # 4. Pure-noise Euler pixel sampling
    ae.eval()
    gen = torch.Generator().manual_seed(7)
    sampled = ae.sample_images(batch_size=1, steps=4, generator=gen)
    assert sampled.shape == (1, 3, 64, 64) and torch.isfinite(sampled).all()
    print(
        f"[PASS] Vision HiT VAE-Free Decoder & Flow: full_dec={dec_params/1e6:.2f}M, "
        f"z_effect={z_effect:.3e}, flow_loss={loss.item():.4f}, sampled={tuple(sampled.shape)}"
    )


def test_codex_f5_f6_regressions() -> None:
    """Regression tests for F5 (Lv2 skip masking) and F6 (byte_pos=None pure-text Lattice dt parity)."""
    torch.manual_seed(29)
    vcfg = _tiny_vision_cfg(center_dim=64, num_slots=6)
    ae = VisionHiTAutoEncoder(vcfg).eval()
    img = torch.randn(1, 3, 64, 64)
    pkt, cache = ae.encoder.encode_with_cache(img)
    # F5: with skip_mask_lv1=all-False and z=0, cache.h2 must receive zero gradient (Lv2 skip also masked)
    h2_probe = cache.h2.detach().clone().requires_grad_(True)
    cache_probe = type(cache)(
        grid_lv1=cache.grid_lv1,
        grid_lv2=cache.grid_lv2,
        h1=cache.h1.detach(),
        h2=h2_probe,
        attn_weights=cache.attn_weights.detach(),
        lv1_assign=cache.lv1_assign.detach() if cache.lv1_assign is not None else None,
    )
    mask_none = torch.zeros(1, cache.h1.size(1), dtype=torch.bool)
    rec = ae.decoder(torch.zeros_like(pkt.tokens), cache_probe, allow_skip=True, skip_mask_lv1=mask_none)
    rec.pow(2).sum().backward()
    h2_grad_norm = 0.0 if h2_probe.grad is None else float(h2_probe.grad.norm().item())
    assert h2_grad_norm == 0.0, f"F5 Lv2 skip leaked gradient under all-False skip_mask_lv1: {h2_grad_norm}"

    # F6: pure-text byte_pos=None batch vs Append with cum_ratio=0.5 must match
    lm = _tiny_lm(center_dim=64).eval()
    center = lm.body.inner
    adapter = CentralPrefixAdapter(center_dim=64).eval()
    txt = torch.randn(1, 5, 64)
    txt_valid = torch.ones(1, 5, dtype=torch.bool)
    with torch.no_grad():
        out_batch, _ = adapter.forward_center(center, None, txt, txt_valid, text_byte_pos=None, cum_ratio=0.5)
        out_app, _ = adapter.append_text_to_center(center, txt, center_state=None, byte_pos=None, cum_ratio=0.5)
    f6_diff = (out_batch - out_app).abs().max().item()
    assert f6_diff < 1e-5, f"F6 byte_pos=None pure-text dt mismatch: {f6_diff}"
    print(f"[PASS] Codex F5/F6 regressions: h2_grad_norm={h2_grad_norm:.1e}, f6_dt_diff={f6_diff:.2e}")


if __name__ == "__main__":
    test_full_v01_budget_and_shapes()
    test_batch_and_padding_independence()
    test_text_only_step0_parity_and_frozen_gradient()
    test_prefix_vs_append_parity_and_two_frame_causality()
    test_visual_information_transfer_vs_zero_and_shuffle()
    test_codex_p2_regressions()
    test_vision_hit_decoder_and_flow_generation()
    test_codex_f5_f6_regressions()
    print("ALL_VISION_HIT_V01_CPU_TESTS_PASSED")
