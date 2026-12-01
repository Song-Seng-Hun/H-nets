"""CPU-only contract & causality tests for 1D Audio H-Net v0.1 (`hnets/audio_hnet.py`)."""

from __future__ import annotations

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from hnets.audio_hnet import (
    AudioCentralAdapter,
    AudioHNet,
    AudioHNetConfig,
    AudioHNetEncoder,
)
from hnets.model import CenterSpec, HierarchicalHNetConfig, HierarchicalHNetLM, StageSpec


def _tiny_audio_cfg(center_dim: int = 64) -> AudioHNetConfig:
    return AudioHNetConfig(
        n_mels=32,
        acoustic_dim=6,
        d_lv1=32,
        d_lv2=48,
        d_lv3=center_dim,
        enc_layers_lv1=1,
        enc_layers_lv2=1,
        head_dim=16,
        gdn_chunk_size=8,
        gate_rank=16,
        ffn_mult=2.0,
        max_chunk_frames_lv1=6,
        max_chunk_frames_lv2=4,
    )


def _tiny_center(center_dim: int = 64) -> HierarchicalHNetLM:
    cfg = HierarchicalHNetConfig(
        name="tiny_audio_center",
        stages=(StageSpec(dim=32, enc_layers=1, dec_layers=1, head_dim=16, gdn_chunk_size=8, gate_rank=16, skip_dropout=0.0),),
        center=CenterSpec(dim=center_dim, pattern="GGA", head_dim=16, kv_ratio=2, n_sinks=2, gdn_chunk_size=8, gate_rank=16, lattice_dim=16),
        n_depth_regs=2,
        attnres_dyn_rank=8,
        sigreg_num_slices=16,
    )
    return HierarchicalHNetLM(cfg)


def test_full_v01_budget_and_shapes() -> None:
    torch.manual_seed(0)
    cfg = AudioHNetConfig()  # Official v0.1: 80-mel -> 384 -> 768 -> 1024
    enc = AudioHNetEncoder(cfg).eval()
    adapter = AudioCentralAdapter(center_dim=cfg.d_lv3, acoustic_dim=cfg.acoustic_dim, init_scale=cfg.adapter_init_scale).eval()

    enc_params = sum(p.numel() for p in enc.parameters())
    adp_params = sum(p.numel() for p in adapter.parameters())

    mel = torch.randn(1, 100, cfg.n_mels)  # 1.0 sec at 10ms/frame -> 50 frontend frames
    ac = torch.randn(1, 100, cfg.acoustic_dim)
    with torch.no_grad():
        pkt, metrics = enc(mel, acoustic=ac, status="provisional")
        proj = adapter.project_audio(pkt)

    assert pkt.tokens.ndim == 3 and pkt.tokens.size(0) == 1 and pkt.tokens.size(2) == 1024
    assert pkt.valid.shape == pkt.tokens.shape[:2] and pkt.valid.any()
    assert metrics["lv1_hidden"].shape == (1, 50, 384)
    assert proj.shape == pkt.tokens.shape and torch.isfinite(proj).all()
    print(f"[PASS] Audio v0.1 budget: encoder={enc_params/1e6:.2f}M, adapter={adp_params/1e6:.2f}M, out={tuple(pkt.tokens.shape)}")


def test_strict_causality() -> None:
    torch.manual_seed(1)
    cfg = _tiny_audio_cfg()
    enc = AudioHNetEncoder(cfg).eval()
    mel_a = torch.randn(1, 40, cfg.n_mels)
    mel_b = mel_a.clone()
    mel_b[:, 20:] = 999.0  # Corrupt future half (frontend frames >= 10)
    ac_a = torch.randn(1, 40, cfg.acoustic_dim)
    ac_b = ac_a.clone()
    ac_b[:, 20:] = -999.0

    with torch.no_grad():
        _, m_a = enc(mel_a, acoustic=ac_a)
        _, m_b = enc(mel_b, acoustic=ac_b)

    past_diff = (m_a["lv1_hidden"][:, :10] - m_b["lv1_hidden"][:, :10]).abs().max().item()
    assert past_diff < 1e-5, f"Future audio leaked into past lv1_hidden: {past_diff}"
    print(f"[PASS] strict causality (past lv1 diff): {past_diff:.2e}")


def test_forced_flush_latency_cap() -> None:
    torch.manual_seed(2)
    cfg = _tiny_audio_cfg()
    enc = AudioHNetEncoder(cfg).eval()
    # Force router bias strongly negative so natural boundaries never fire after t=0
    with torch.no_grad():
        enc.lv1_router.hint_proj.bias.fill_(-50.0)
        enc.lv2_router.hint_proj.bias.fill_(-50.0)
    mel = torch.zeros(1, 60, cfg.n_mels)  # 30 frontend frames of silence
    with torch.no_grad():
        pkt, _ = enc(mel)
    assert bool(pkt.is_flush.any()), "Forced flush never fired on silent audio"
    valid_pos = pkt.frame_positions[0, pkt.valid[0]]
    max_gap = int((valid_pos[1:] - valid_pos[:-1]).max().item()) if valid_pos.numel() > 1 else int(valid_pos[0].item())
    assert max_gap <= cfg.max_chunk_frames_lv1 * cfg.max_chunk_frames_lv2
    print(f"[PASS] forced flush latency cap: tokens={int(pkt.valid.sum())}, max_frame_gap={max_gap}")


def test_content_and_acoustic_branches_and_central_append() -> None:
    torch.manual_seed(3)
    cfg = _tiny_audio_cfg(center_dim=64)
    enc = AudioHNetEncoder(cfg).eval()
    adapter = AudioCentralAdapter(center_dim=64, acoustic_dim=cfg.acoustic_dim).eval()
    lm = _tiny_center(center_dim=64).eval()
    center = lm.body.inner

    mel1 = torch.randn(1, 32, cfg.n_mels)
    mel2 = torch.randn(1, 32, cfg.n_mels) * 3.0
    ac1 = torch.randn(1, 32, cfg.acoustic_dim)
    ac2 = torch.randn(1, 32, cfg.acoustic_dim) * 3.0

    with torch.no_grad():
        pkt11, _ = enc(mel1, acoustic=ac1, status="final")
        pkt21, _ = enc(mel2, acoustic=ac1, status="final")
        pkt12, _ = enc(mel1, acoustic=ac2, status="final")

        out11, st = adapter.append_audio_to_center(center, pkt11, center_state=None)
        assert st["has_audio"] is True and st["last_raw_text_byte_pos"] is None
        assert torch.isfinite(out11).all()

    # Check both content (mel) and acoustic branches genuinely change output
    mel_diff = (pkt11.tokens[:, :1] - pkt21.tokens[:, :1]).abs().max().item()
    ac_diff = (pkt11.tokens[:, :1] - pkt12.tokens[:, :1]).abs().max().item()
    assert mel_diff > 1e-4 and ac_diff > 1e-4

    # Check gradient flow through frozen center back to mel_conv
    enc.train()
    adapter.train()
    for p in center.parameters():
        p.requires_grad_(False)
    pkt_g, metrics_g = enc(mel1, acoustic=ac1)
    out_g, _ = adapter.append_audio_to_center(center, pkt_g, center_state=None)
    loss = out_g.pow(2).mean() + metrics_g["L1_ratio_loss"] + metrics_g["L2_ratio_loss"]
    loss.backward()
    g = enc.frontend.mel_conv.weight.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum().item() > 0.0
    assert all(p.grad is None for p in center.parameters())
    print(f"[PASS] content/acoustic branches (mel={mel_diff:.2e}, ac={ac_diff:.2e}) + frozen-center grad={g.norm().item():.3e}")


def test_full_unet_decoder_causality_and_gradients() -> None:
    torch.manual_seed(4)
    # 1. Full v0.1 parameter budget with symmetric U-Net decoder
    full_cfg = AudioHNetConfig(with_decoder=True)
    full_net = AudioHNet(full_cfg).eval()
    enc_p = sum(p.numel() for p in full_net.encoder.parameters())
    dec_p = sum(p.numel() for p in full_net.decoder.parameters())

    # 2. Tiny U-Net: end-to-end causality (future corruption cannot leak to past mel_pred)
    cfg = _tiny_audio_cfg(center_dim=64)
    net = AudioHNet(cfg).eval()
    mel_a = torch.randn(1, 40, cfg.n_mels)
    mel_b = mel_a.clone()
    mel_b[:, 20:] = 999.0
    ac_a = torch.randn(1, 40, cfg.acoustic_dim)
    ac_b = ac_a.clone()
    ac_b[:, 20:] = -999.0

    with torch.no_grad():
        out_a = net(mel_a, acoustic=ac_a, allow_skip=True)
        out_b = net(mel_b, acoustic=ac_b, allow_skip=True)
    assert out_a["mel_pred"].shape == mel_a.shape
    assert out_a["acoustic_pred"].shape == ac_a.shape
    dec_causal_diff = (out_a["mel_pred"][:, :20] - out_b["mel_pred"][:, :20]).abs().max().item()
    assert dec_causal_diff < 1e-5, f"Future leaked through U-Net decoder: {dec_causal_diff}"

    # 3. Verify bottleneck dependency with allow_skip=False + end-to-end training gradient
    with torch.no_grad():
        out_id = net(mel_a, acoustic=ac_a, allow_skip=False)
        out_zero_z = net(mel_a, acoustic=ac_a, center_fn=lambda pkt: torch.zeros_like(pkt.tokens), allow_skip=False)
    z_effect = (out_id["mel_pred"] - out_zero_z["mel_pred"]).abs().max().item()
    assert z_effect > 1e-4, f"Decoder ignored lv3 bottleneck: {z_effect}"

    net.train()
    res = net(mel_a, acoustic=ac_a, allow_skip=True, compute_loss=True)
    res["loss"].backward()
    enc_g = net.encoder.frontend.mel_conv.weight.grad
    dec_g = net.decoder.mel_head.weight.grad
    assert enc_g is not None and torch.isfinite(enc_g).all() and enc_g.abs().sum().item() > 0.0
    assert dec_g is not None and torch.isfinite(dec_g).all() and dec_g.abs().sum().item() > 0.0
    print(
        f"[PASS] Full U-Net Audio H-Net: enc={enc_p/1e6:.2f}M, dec={dec_p/1e6:.2f}M, "
        f"dec_causal_diff={dec_causal_diff:.2e}, z_effect={z_effect:.3e}, mel_loss={res['mel_loss'].item():.4f}"
    )


def test_flow_matching_and_autoregressive_generation() -> None:
    torch.manual_seed(5)
    cfg = _tiny_audio_cfg(center_dim=64)
    net = AudioHNet(cfg)
    fm_params = sum(p.numel() for p in net.decoder.flow_head.parameters())

    # 1. Flow matching training loss + gradient to flow_head and encoder
    mel = torch.randn(2, 24, cfg.n_mels)
    ac = torch.randn(2, 24, cfg.acoustic_dim)
    res = net(mel, acoustic=ac, compute_loss=True, cond_drop_prob=0.1)
    assert "flow_loss" in res and torch.isfinite(res["flow_loss"])
    res["loss"].backward()
    fm_g = net.decoder.flow_head.v_out.weight.grad
    assert fm_g is not None and torch.isfinite(fm_g).all() and fm_g.abs().sum().item() > 0.0

    # 2. Autoregressive generation from central lv3_cond (no encoder cache needed)
    net.eval()
    lv3_cond_a = torch.randn(1, 4, cfg.d_lv3)
    lv3_cond_b = torch.randn(1, 4, cfg.d_lv3) * 5.0
    # Non-zero flow v_out so sampling reflects conditioning
    with torch.no_grad():
        net.decoder.flow_head.v_out.weight.normal_(std=0.05)

    g1 = torch.Generator().manual_seed(42)
    g2 = torch.Generator().manual_seed(42)
    dummy_vocoder = lambda m: m.mean(dim=-1)  # [B, T_gen] placeholder waveform
    gen_a = net.generate_audio(lv3_cond_a, max_patches=5, flow_steps=4, cfg_scale=1.5, vocoder=dummy_vocoder, generator=g1)
    gen_b = net.generate_audio(lv3_cond_b, max_patches=5, flow_steps=4, cfg_scale=1.5, vocoder=dummy_vocoder, generator=g2)

    assert gen_a["mel"].shape == (1, 10, cfg.n_mels) and torch.isfinite(gen_a["mel"]).all()
    assert gen_a["eos_probs"].shape == (1, 5)
    assert gen_a["waveform"].shape == (1, 10)
    cond_diff = (gen_a["mel"] - gen_b["mel"]).abs().max().item()
    assert cond_diff > 1e-4, f"Generated mel ignored lv3_cond: {cond_diff}"
    print(
        f"[PASS] Flow Matching & AR generate: flow_params={fm_params/1e6:.2f}M, "
        f"flow_loss={res['flow_loss'].item():.4f}, gen_mel={tuple(gen_a['mel'].shape)}, cond_diff={cond_diff:.3e}"
    )


def test_codex_f1_f2_f3_f4_f7_regressions() -> None:
    """Regression tests for F1 (unified AR cond), F2 (stop_head grad + B>1), F3 (padded no-NaN), F4 (split gap), F7 (session meta)."""
    torch.manual_seed(31)
    cfg = _tiny_audio_cfg(center_dim=64)
    net = AudioHNet(cfg)

    # F1 & F2: forward(..., compute_loss=True) trains BOS, stop_head, and flow_head via exact shared AR conditioning path
    mel = torch.randn(2, 24, cfg.n_mels)
    ac = torch.randn(2, 24, cfg.acoustic_dim)
    res = net(mel, acoustic=ac, compute_loss=True, cond_drop_prob=0.1)
    assert "stop_loss" in res and torch.isfinite(res["stop_loss"])
    res["loss"].backward()
    assert net.decoder.stop_head.weight.grad is not None and net.decoder.stop_head.weight.grad.abs().sum().item() > 0.0
    assert net.bos_mel_patch.grad is not None and net.bos_mel_patch.grad.abs().sum().item() > 0.0

    # F1 exact parity between teacher-forced conditioning and step-by-step generate_audio prefix conditioning
    net.eval()
    lv3_cond = torch.randn(1, 4, cfg.d_lv3)
    bos = net.bos_mel_patch.expand(1, -1, -1)
    prefix3 = torch.cat([bos, mel[:1, :4]], dim=1)  # BOS + 2 patches
    with torch.no_grad():
        cond_tf = net._compute_ar_conditioning(prefix3, lv3_cond)
        cond_step0 = net._compute_ar_conditioning(bos, lv3_cond)[:, -1:]
        cond_step1 = net._compute_ar_conditioning(torch.cat([bos, mel[:1, :2]], dim=1), lv3_cond)[:, -1:]
    f1_diff = max(
        (cond_tf[:, :1] - cond_step0).abs().max().item(),
        (cond_tf[:, 1:2] - cond_step1).abs().max().item(),
    )
    assert f1_diff < 1e-5, f"F1 AR conditioning mismatch: {f1_diff}"

    # F2 batch B=2 early stop tracking
    gen_b2 = net.generate_audio(torch.randn(2, 4, cfg.d_lv3), max_patches=4, flow_steps=2, stop_threshold=0.0)
    assert gen_b2["lengths"].tolist() == [1, 1] and gen_b2["mel"].shape == (2, 2, cfg.n_mels)

    # F3: padded input where valid[:, stride:] is all-False must NOT produce NaN
    short_valid = torch.zeros(1, 24, dtype=torch.bool)
    short_valid[0, 0] = True
    res_pad = net(mel[:1], acoustic=ac[:1], valid=short_valid, compute_loss=True)
    assert torch.isfinite(res_pad["mel_loss"]) and torch.isfinite(res_pad["loss"]), f"F3 NaN loss: {res_pad['loss']}"

    # F4: split AudioPacket Append preserves inter-packet frame gap [0, 2] + [5, 9, 12] == [0, 2, 5, 9, 12]
    lm = _tiny_center(center_dim=64).eval()
    center = lm.body.inner
    aud_adapter = AudioCentralAdapter(center_dim=64, acoustic_dim=cfg.acoustic_dim).eval()
    tok5 = torch.randn(1, 5, 64)
    ac5 = torch.randn(1, 5, cfg.acoustic_dim)
    pos5 = torch.tensor([[0, 2, 5, 9, 12]], dtype=torch.long)
    from hnets.audio_hnet import AudioPacket
    pkt_full = AudioPacket(tokens=tok5, valid=torch.ones(1, 5, dtype=torch.bool), frame_positions=pos5, acoustic_summary=ac5, is_flush=torch.zeros(1, 5, dtype=torch.bool), utterance_id=7)
    pkt_p1 = AudioPacket(tokens=tok5[:, :2], valid=torch.ones(1, 2, dtype=torch.bool), frame_positions=pos5[:, :2], acoustic_summary=ac5[:, :2], is_flush=torch.zeros(1, 2, dtype=torch.bool), utterance_id=7)
    pkt_p2 = AudioPacket(tokens=tok5[:, 2:], valid=torch.ones(1, 3, dtype=torch.bool), frame_positions=pos5[:, 2:], acoustic_summary=ac5[:, 2:], is_flush=torch.zeros(1, 3, dtype=torch.bool), utterance_id=7)
    with torch.no_grad():
        out_full, st_full = aud_adapter.append_audio_to_center(center, pkt_full, center_state=None, cum_ratio=0.5)
        out_a1, st_a1 = aud_adapter.append_audio_to_center(center, pkt_p1, center_state=None, cum_ratio=0.5)
        out_a2, st_a2 = aud_adapter.append_audio_to_center(center, pkt_p2, center_state=st_a1, cum_ratio=0.5)
    f4_diff = (out_full - torch.cat([out_a1, out_a2], dim=1)).abs().max().item()
    assert st_full["last_byte_pos"] == st_a2["last_byte_pos"]
    assert f4_diff < 1e-5, f"F4 split audio packet gap lost: {f4_diff}"

    # F7: Vision Append -> Audio Append -> Text Append must preserve has_vision=True
    from hnets.vision_hit import CentralPrefixAdapter, VisionPacket
    vis_adapter = CentralPrefixAdapter(center_dim=64).eval()
    with torch.no_grad():
        vis_adapter.text_w2.weight.copy_(torch.randn_like(vis_adapter.text_w2.weight) * 0.03)
        vpkt = VisionPacket(
            tokens=torch.randn(1, 3, 64),
            valid=torch.ones(1, 3, dtype=torch.bool),
            slot_coords=torch.full((1, 3, 2), 0.5),
            attn_weights=torch.full((1, 3, 4), 0.25),
        )
        _, st_v = vis_adapter.append_vision_to_center(center, vpkt, center_state=None, cum_ratio=0.5)
        _, st_va = aud_adapter.append_audio_to_center(center, pkt_p1, center_state=st_v, cum_ratio=0.5)
        assert st_va.get("has_vision") is True and st_va.get("has_audio") is True
        txt = torch.randn(1, 4, 64)
        out_preserved, _ = vis_adapter.append_text_to_center(center, txt, center_state=st_va, cum_ratio=0.5)
        out_explicit, _ = vis_adapter.append_text_to_center(center, txt, center_state=st_va, cum_ratio=0.5, use_text_adapter=True)
    f7_diff = (out_preserved - out_explicit).abs().max().item()
    assert f7_diff == 0.0, f"F7 has_vision lost after audio append: {f7_diff}"
    print(f"[PASS] Codex F1/F2/F3/F4/F7 regressions: f1={f1_diff:.2e}, f4={f4_diff:.2e}, f7={f7_diff:.1e}")


if __name__ == "__main__":
    test_full_v01_budget_and_shapes()
    test_strict_causality()
    test_forced_flush_latency_cap()
    test_content_and_acoustic_branches_and_central_append()
    test_full_unet_decoder_causality_and_gradients()
    test_flow_matching_and_autoregressive_generation()
    test_codex_f1_f2_f3_f4_f7_regressions()
    print("ALL_AUDIO_HNET_V01_CPU_TESTS_PASSED")
