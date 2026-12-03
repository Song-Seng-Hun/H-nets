"""1D Audio H-Net v0.1 (Encoder, U-Net Decoder, Flow Matching, and AR Generation) for H-nets.

Implements the causal log-mel + acoustic frontend, bounded-latency dynamic
chunking, symmetric U-Net decoder, and unified teacher-forced / autoregressive
Flow Matching generation (`Audio_IDEA_BACKLOG.md §2-§4`), reusing `GDN2Block`,
`HeadwiseDechunk`, `RMSNorm`, `OddResidualLift`, `pack_selected_chunks`,
`scatter_chunks_back`, and `_stream_center` from `hnets/model.py` without
touching `model.py`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from hnets.model import (
    CentralHybridLM,
    GDN2Block,
    HeadwiseDechunk,
    OddResidualLift,
    RMSNorm,
    _stream_center,
    pack_selected_chunks,
    ratio_balance_loss,
    scatter_chunks_back,
    softcap,
)


VALID_AUDIO_STATUSES = ("provisional", "final", "revised")


@dataclass(frozen=True)
class AudioHNetConfig:
    """Configuration for listening-only 1D Audio H-Net v0.1."""

    n_mels: int = 80
    acoustic_dim: int = 8  # voiced, pitch, pitch_conf, energy, rate, non-verbal events...
    frame_ms: float = 10.0
    conv_kernel: int = 5
    conv_stride: int = 2   # 10ms -> 20ms (50Hz) frontend frame rate
    d_lv1: int = 384
    d_lv2: int = 768
    d_lv3: int = 1024
    enc_layers_lv1: int = 2
    enc_layers_lv2: int = 2
    dec_layers_lv1: int = 2
    dec_layers_lv2: int = 2
    with_decoder: bool = True
    use_flow_head: bool = True
    flow_hidden_dim: int = 512
    flow_layers: int = 2
    skip_scale: float = 1.0
    skip_dropout: float = 0.0
    head_dim: int = 64
    gdn_chunk_size: int = 32
    gate_rank: int = 64
    ffn_mult: float = 8 / 3
    target_ratio_lv1: float = 0.25
    target_ratio_lv2: float = 0.35
    max_chunk_frames_lv1: int = 12  # Forced flush upper bound (12 * 20ms = 240ms)
    max_chunk_frames_lv2: int = 8
    router_softcap: float = 15.0
    adapter_init_scale: float = 0.1

    def __post_init__(self) -> None:
        if self.conv_stride < 1 or self.conv_kernel < 1:
            raise ValueError("conv_stride and conv_kernel must be >= 1")
        if self.max_chunk_frames_lv1 < 1 or self.max_chunk_frames_lv2 < 1:
            raise ValueError("max_chunk_frames must be >= 1")
        for dim in (self.d_lv1, self.d_lv2, self.d_lv3):
            if dim % self.head_dim != 0:
                raise ValueError(f"dim {dim} must be divisible by head_dim {self.head_dim}")


@dataclass(frozen=True)
class AudioPacket:
    """Typed 1D audio packet for central causal Append (status contract B1)."""

    tokens: torch.Tensor            # [B, M, d_lv3]
    valid: torch.Tensor             # [B, M] bool
    frame_positions: torch.Tensor   # [B, M] long (frontend frame indices)
    acoustic_summary: torch.Tensor  # [B, M, acoustic_dim]
    is_flush: torch.Tensor          # [B, M] bool (True if closed by latency cap)
    status: str = "provisional"     # "provisional" | "final" | "revised"
    frame_ms: float = 20.0
    utterance_id: int = 0
    capture_time: float = 0.0
    available_at: float = 0.0
    source_id: str = "mic"

    def __post_init__(self) -> None:
        if self.status not in VALID_AUDIO_STATUSES:
            raise ValueError(f"status must be one of {VALID_AUDIO_STATUSES}, got {self.status!r}")


@dataclass(frozen=True)
class AudioHierarchyCache:
    """Routing & skip state saved by encode() for symmetric H-Net U-Net decoding."""

    orig_len: int
    h1: torch.Tensor
    v1: torch.Tensor
    b1: torch.Tensor
    z1: torch.Tensor
    idx1: Tuple[torch.Tensor, torch.Tensor, int]
    h2: torch.Tensor
    v2: torch.Tensor
    b2: torch.Tensor
    z2: torch.Tensor
    idx2: Tuple[torch.Tensor, torch.Tensor, int]


class CausalAudioFrontend(nn.Module):
    """Strict causal Conv1d log-mel frontend + separate acoustic/prosody branch."""

    def __init__(self, cfg: AudioHNetConfig):
        super().__init__()
        self.cfg = cfg
        self.left_pad = cfg.conv_kernel - 1
        self.mel_conv = nn.Conv1d(
            cfg.n_mels,
            cfg.d_lv1,
            kernel_size=cfg.conv_kernel,
            stride=cfg.conv_stride,
            padding=0,
            bias=True,
        )
        self.content_norm = RMSNorm(cfg.d_lv1)
        self.acoustic_proj = nn.Linear(cfg.acoustic_dim, cfg.d_lv1, bias=True)
        self.acoustic_norm = RMSNorm(cfg.d_lv1)
        self.acoustic_scale = nn.Parameter(torch.full((cfg.d_lv1,), 0.25))
        self.out_norm = RMSNorm(cfg.d_lv1)

    def forward(
        self,
        log_mel: torch.Tensor,
        acoustic: Optional[torch.Tensor] = None,
        valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode [B, T, n_mels] + optional [B, T, acoustic_dim] strictly causally."""
        if log_mel.ndim != 3 or log_mel.size(-1) != self.cfg.n_mels:
            raise ValueError(f"Expected log_mel [B, T, {self.cfg.n_mels}], got {tuple(log_mel.shape)}")
        B, T, _ = log_mel.shape
        if valid is None:
            valid = torch.ones((B, T), device=log_mel.device, dtype=torch.bool)

        mel_masked = log_mel * valid.unsqueeze(-1).to(log_mel.dtype)
        mel_in = F.pad(mel_masked.transpose(1, 2), (self.left_pad, 0))  # left-only -> strict causal
        content = self.content_norm(self.mel_conv(mel_in).transpose(1, 2))
        T_out = content.size(1)

        # Downsample valid mask & acoustic aux features with matching causal stride
        idx = torch.arange(T_out, device=log_mel.device) * self.cfg.conv_stride
        valid_out = valid[:, idx]

        if acoustic is None:
            ac_ds = log_mel.new_zeros((B, T_out, self.cfg.acoustic_dim))
        else:
            if acoustic.shape != (B, T, self.cfg.acoustic_dim):
                raise ValueError(f"Expected acoustic {(B, T, self.cfg.acoustic_dim)}, got {tuple(acoustic.shape)}")
            ac_ds = acoustic[:, idx] * valid_out.unsqueeze(-1).to(acoustic.dtype)

        ac_feat = self.acoustic_norm(self.acoustic_proj(ac_ds)) * self.acoustic_scale.to(content.dtype)
        fused = self.out_norm(content + ac_feat) * valid_out.unsqueeze(-1).to(content.dtype)
        return fused, valid_out, ac_ds


class BoundedCausalRouter(nn.Module):
    """Audio-specific causal chunk router with hard max-latency forced flush."""

    def __init__(self, dim: int, max_chunk_frames: int = 12, logit_cap: float = 15.0):
        super().__init__()
        self.max_chunk_frames = max_chunk_frames
        self.logit_cap = logit_cap
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.hint_proj = nn.Linear(dim, 1, bias=True)
        nn.init.zeros_(self.hint_proj.weight)
        nn.init.zeros_(self.hint_proj.bias)
        self.cos_scale = nn.Parameter(torch.tensor(4.0))

    def forward(
        self,
        h: torch.Tensor,
        valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = h.shape
        q = F.normalize(self.q_proj(h).float(), dim=-1, eps=1e-6)
        k = F.normalize(self.k_proj(h).float(), dim=-1, eps=1e-6)
        prev_k = torch.cat([k[:, :1], k[:, :-1]], dim=1)
        dissim = 0.5 * (1.0 - (q * prev_k).sum(dim=-1))
        logit = self.cos_scale.float() * (dissim - 0.5) + self.hint_proj(h).float().squeeze(-1)
        p = torch.sigmoid(softcap(logit, self.logit_cap))
        p = torch.cat([torch.ones_like(p[:, :1]), p[:, 1:]], dim=1)
        p = p * valid.float()

        natural = (p >= 0.5) & valid
        chosen = natural.clone()
        forced = torch.zeros_like(natural)
        if self.max_chunk_frames > 0:
            # Causal bounded latency: force flush whenever streak reaches max_chunk_frames
            cap = self.max_chunk_frames
            for row in range(B):
                since_boundary = 0
                for t in range(T):
                    if not bool(valid[row, t]):
                        continue
                    if bool(natural[row, t]):
                        since_boundary = 1
                    else:
                        since_boundary += 1
                        if since_boundary > cap:
                            chosen[row, t] = True
                            forced[row, t] = True
                            since_boundary = 1

        b = p + (chosen.float() - p).detach()
        b = b * valid.float()
        return p, b, forced


class AudioHNetEncoder(nn.Module):
    """Listening-only 2-stage dynamic chunking Audio H-Net (d: 384 -> 768 -> 1024)."""

    def __init__(self, cfg: AudioHNetConfig):
        super().__init__()
        self.cfg = cfg
        self.frontend = CausalAudioFrontend(cfg)

        self.lv1_blocks = nn.ModuleList([
            GDN2Block(
                cfg.d_lv1,
                cfg.d_lv1 // cfg.head_dim,
                chunk_size=cfg.gdn_chunk_size,
                use_vres=(i > 0),
                k_shift_mode="none",
                gate_rank=cfg.gate_rank,
                ffn_mult=cfg.ffn_mult,
            )
            for i in range(cfg.enc_layers_lv1)
        ])
        self.lv1_norm = RMSNorm(cfg.d_lv1)
        self.lv1_router = BoundedCausalRouter(cfg.d_lv1, cfg.max_chunk_frames_lv1, cfg.router_softcap)
        self.lv1_up = nn.Linear(cfg.d_lv1, cfg.d_lv2, bias=False)
        self.lv1_lift = OddResidualLift(cfg.d_lv2)
        self.lv1_bn_norm = RMSNorm(cfg.d_lv2)

        self.lv2_blocks = nn.ModuleList([
            GDN2Block(
                cfg.d_lv2,
                cfg.d_lv2 // cfg.head_dim,
                chunk_size=cfg.gdn_chunk_size,
                use_vres=(i > 0),
                k_shift_mode="none",
                gate_rank=cfg.gate_rank,
                ffn_mult=cfg.ffn_mult,
            )
            for i in range(cfg.enc_layers_lv2)
        ])
        self.lv2_norm = RMSNorm(cfg.d_lv2)
        self.lv2_router = BoundedCausalRouter(cfg.d_lv2, cfg.max_chunk_frames_lv2, cfg.router_softcap)
        self.lv2_up = nn.Linear(cfg.d_lv2, cfg.d_lv3, bias=False)
        self.lv2_lift = OddResidualLift(cfg.d_lv3)
        self.lv2_bn_norm = RMSNorm(cfg.d_lv3)

    @staticmethod
    def _run_blocks(x: torch.Tensor, blocks: nn.ModuleList, valid: torch.Tensor) -> torch.Tensor:
        h = x
        v0 = None
        for blk in blocks:
            h, v_raw = blk.forward_with_v(h, v0, valid=valid)
            if v0 is None:
                v0 = v_raw
        return h

    @staticmethod
    def _gather_meta(src: torch.Tensor, indices: Tuple[torch.Tensor, torch.Tensor, int], inner_valid: torch.Tensor) -> torch.Tensor:
        pad_idx, counts, _ = indices
        last_valid = pad_idx.gather(1, (counts - 1).clamp(min=0).unsqueeze(1))
        safe_idx = torch.where(inner_valid, pad_idx, last_valid)
        if src.ndim == 2:
            return src.gather(1, safe_idx)
        return src.gather(1, safe_idx.unsqueeze(-1).expand(-1, -1, src.size(-1)))

    def forward(
        self,
        log_mel: torch.Tensor,
        *,
        acoustic: Optional[torch.Tensor] = None,
        valid: Optional[torch.Tensor] = None,
        status: str = "provisional",
        utterance_id: int = 0,
        capture_time: float = 0.0,
        available_at: float = 0.0,
        source_id: str = "mic",
    ) -> Tuple[AudioPacket, Dict[str, torch.Tensor]]:
        x1, v1, ac1 = self.frontend(log_mel, acoustic=acoustic, valid=valid)
        h1 = self.lv1_norm(self._run_blocks(x1, self.lv1_blocks, v1)) * v1.unsqueeze(-1).to(x1.dtype)
        p1, b1, flush1 = self.lv1_router(h1, v1)

        z1 = self.lv1_bn_norm(self.lv1_lift(self.lv1_up(h1)))
        packed1, _, idx1, v2 = pack_selected_chunks(z1, b1, v1)
        pos1 = torch.arange(h1.size(1), device=h1.device, dtype=torch.long).unsqueeze(0).expand(h1.size(0), -1)
        pos2 = self._gather_meta(pos1, idx1, v2)
        ac2 = self._gather_meta(ac1, idx1, v2)
        flush1_sel = self._gather_meta(flush1, idx1, v2)

        h2 = self.lv2_norm(self._run_blocks(packed1, self.lv2_blocks, v2)) * v2.unsqueeze(-1).to(packed1.dtype)
        p2, b2, flush2 = self.lv2_router(h2, v2)

        z2 = self.lv2_bn_norm(self.lv2_lift(self.lv2_up(h2)))
        packed2, _, idx2, v3 = pack_selected_chunks(z2, b2, v2)
        pos3 = self._gather_meta(pos2, idx2, v3)
        ac3 = self._gather_meta(ac2, idx2, v3)
        is_flush = (self._gather_meta(flush1_sel, idx2, v3) | self._gather_meta(flush2, idx2, v3)) & v3

        packet = AudioPacket(
            tokens=packed2 * v3.unsqueeze(-1).to(packed2.dtype),
            valid=v3,
            frame_positions=pos3,
            acoustic_summary=ac3 * v3.unsqueeze(-1).to(ac3.dtype),
            is_flush=is_flush,
            status=status,
            frame_ms=self.cfg.frame_ms * self.cfg.conv_stride,
            utterance_id=utterance_id,
            capture_time=capture_time,
            available_at=available_at,
            source_id=source_id,
        )
        metrics = {
            "lv1_hidden": h1,  # Dense lower-level features reserved for future CTC supervision (§3)
            "lv1_valid": v1,
            "L1_ratio": (b1.detach() * v1.float()).sum() / v1.float().sum().clamp(min=1.0),
            "L2_ratio": (b2.detach() * v2.float()).sum() / v2.float().sum().clamp(min=1.0),
            "L1_ratio_loss": ratio_balance_loss(p1, b1, self.cfg.target_ratio_lv1, v1),
            "L2_ratio_loss": ratio_balance_loss(p2, b2, self.cfg.target_ratio_lv2, v2),
        }
        cache = AudioHierarchyCache(
            orig_len=log_mel.size(1),
            h1=h1,
            v1=v1,
            b1=b1,
            z1=z1,
            idx1=idx1,
            h2=h2,
            v2=v2,
            b2=b2,
            z2=z2,
            idx2=idx2,
        )
        metrics["hierarchy_cache"] = cache  # type: ignore[assignment]
        return packet, metrics


class _FlowBlock(nn.Module):
    """AdaLN-conditioned MLP residual block for conditional Flow Matching."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.norm = RMSNorm(hidden_dim)
        self.mod = nn.Linear(hidden_dim, hidden_dim * 3, bias=True)
        nn.init.normal_(self.mod.weight, std=0.02)
        nn.init.zeros_(self.mod.bias)
        with torch.no_grad():
            self.mod.bias[hidden_dim * 2 :].fill_(0.5)  # non-zero gate so cond gradient flows at step 0
        self.fc1 = nn.Linear(hidden_dim, hidden_dim * 2, bias=False)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.mod(F.silu(c)).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        u, v = self.fc1(h).chunk(2, dim=-1)
        h = self.fc2(F.silu(u) * v)
        return x + torch.tanh(gate) * h


class AudioFlowMatchingHead(nn.Module):
    """Haru-style Rectified Flow Matching head predicting velocity v(x_t, t | cond)."""

    def __init__(self, cond_dim: int, patch_dim: int, hidden_dim: int = 512, n_layers: int = 2):
        super().__init__()
        self.cond_dim = cond_dim
        self.patch_dim = patch_dim
        self.hidden_dim = hidden_dim

        self.x_in = nn.Linear(patch_dim, hidden_dim, bias=True)
        self.cond_in = nn.Linear(cond_dim, hidden_dim, bias=True)
        self.time_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, bias=True),
        )
        self.blocks = nn.ModuleList([_FlowBlock(hidden_dim) for _ in range(n_layers)])
        self.out_norm = RMSNorm(hidden_dim)
        self.v_out = nn.Linear(hidden_dim, patch_dim, bias=True)
        nn.init.zeros_(self.v_out.weight)
        nn.init.zeros_(self.v_out.bias)

    def _time_embed(self, t: torch.Tensor) -> torch.Tensor:
        half = self.hidden_dim // 2
        freqs = torch.exp(
            torch.arange(half, device=t.device, dtype=torch.float32) * (-math.log(10000.0) / max(half - 1, 1))
        )
        ang = t.float().unsqueeze(-1) * freqs.view(*([1] * t.ndim), -1) * 2.0 * math.pi
        emb = torch.cat([ang.sin(), ang.cos()], dim=-1)
        return self.time_mlp(emb.to(self.x_in.weight.dtype))

    def predict_velocity(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.x_in(x_t)
        c = self.cond_in(cond) + self._time_embed(t)
        for blk in self.blocks:
            h = blk(h, c)
        return self.v_out(self.out_norm(h))

    def flow_loss(
        self,
        cond: torch.Tensor,
        target_patch: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
        cond_drop_prob: float = 0.0,
    ) -> torch.Tensor:
        """OT-CFM / Rectified Flow velocity matching loss on [B, T, patch_dim]."""
        B, T, _ = target_patch.shape
        x0 = torch.randn_like(target_patch)
        t = torch.rand((B, T), device=target_patch.device, dtype=target_patch.dtype)
        t_exp = t.unsqueeze(-1)
        x_t = (1.0 - t_exp) * x0 + t_exp * target_patch
        v_target = target_patch - x0

        if cond_drop_prob > 0.0 and self.training:
            keep = (torch.rand((B, 1, 1), device=cond.device) >= cond_drop_prob).to(cond.dtype)
            cond = cond * keep

        v_pred = self.predict_velocity(x_t, t, cond)
        if valid is not None:
            vm = valid.unsqueeze(-1).expand_as(v_pred)
            return F.mse_loss(v_pred[vm], v_target[vm]) if bool(valid.any()) else v_pred.sum() * 0.0
        return F.mse_loss(v_pred, v_target)

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        *,
        steps: int = 8,
        cfg_scale: float = 1.0,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Integrate x_0 ~ N(0, I) -> x_1 via Euler steps from t=0 to t=1."""
        if steps < 1:
            raise ValueError("steps must be >= 1")
        B, T, _ = cond.shape
        x = torch.randn((B, T, self.patch_dim), device=cond.device, dtype=cond.dtype, generator=generator)
        dt = 1.0 / steps
        uncond = torch.zeros_like(cond) if cfg_scale != 1.0 else None
        for s in range(steps):
            t = torch.full((B, T), s * dt, device=cond.device, dtype=cond.dtype)
            v = self.predict_velocity(x, t, cond)
            if uncond is not None:
                v_u = self.predict_velocity(x, t, uncond)
                v = v_u + cfg_scale * (v - v_u)
            x = x + dt * v
        return x


class AudioHNetDecoder(nn.Module):
    """Symmetric 2-stage H-Net U-Net audio decoder (1024 -> 768 -> 384 -> log-mel + acoustic)."""

    def __init__(self, cfg: AudioHNetConfig):
        super().__init__()
        self.cfg = cfg

        # Stage 2 decode: d_lv3 (1024) -> d_lv2 (768)
        self.lv2_down = nn.Linear(cfg.d_lv3, cfg.d_lv2, bias=False)
        self.lv2_dechunk = HeadwiseDechunk(n_heads=cfg.d_lv2 // cfg.head_dim)
        self.lv2_skip = nn.Linear(cfg.d_lv2, cfg.d_lv2, bias=False)
        self.lv2_skip_drop = nn.Dropout(cfg.skip_dropout)
        self.lv2_blocks = nn.ModuleList([
            GDN2Block(
                cfg.d_lv2,
                cfg.d_lv2 // cfg.head_dim,
                chunk_size=cfg.gdn_chunk_size,
                use_vres=(i > 0),
                k_shift_mode="none",
                gate_rank=cfg.gate_rank,
                ffn_mult=cfg.ffn_mult,
            )
            for i in range(cfg.dec_layers_lv2)
        ])
        self.lv2_norm = RMSNorm(cfg.d_lv2)

        # Stage 1 decode: d_lv2 (768) -> d_lv1 (384)
        self.lv1_down = nn.Linear(cfg.d_lv2, cfg.d_lv1, bias=False)
        self.lv1_dechunk = HeadwiseDechunk(n_heads=cfg.d_lv1 // cfg.head_dim)
        self.lv1_skip = nn.Linear(cfg.d_lv1, cfg.d_lv1, bias=False)
        self.lv1_skip_drop = nn.Dropout(cfg.skip_dropout)
        self.lv1_blocks = nn.ModuleList([
            GDN2Block(
                cfg.d_lv1,
                cfg.d_lv1 // cfg.head_dim,
                chunk_size=cfg.gdn_chunk_size,
                use_vres=(i > 0),
                k_shift_mode="none",
                gate_rank=cfg.gate_rank,
                ffn_mult=cfg.ffn_mult,
            )
            for i in range(cfg.dec_layers_lv1)
        ])
        self.lv1_norm = RMSNorm(cfg.d_lv1)

        # Continuous frame prediction heads (each frontend frame predicts `conv_stride` mel frames)
        self.mel_head = nn.Linear(cfg.d_lv1, cfg.conv_stride * cfg.n_mels, bias=True)
        self.acoustic_head = nn.Linear(cfg.d_lv1, cfg.conv_stride * cfg.acoustic_dim, bias=True)
        self.stop_head = nn.Linear(cfg.d_lv1, 1, bias=True)
        nn.init.normal_(self.stop_head.weight, std=0.01)
        nn.init.constant_(self.stop_head.bias, -2.0)  # low initial stop prob, non-zero Step-0 grad
        self.flow_head = (
            AudioFlowMatchingHead(
                cond_dim=cfg.d_lv1,
                patch_dim=cfg.conv_stride * cfg.n_mels,
                hidden_dim=cfg.flow_hidden_dim,
                n_layers=cfg.flow_layers,
            )
            if cfg.use_flow_head
            else None
        )

    def forward(
        self,
        lv3_out: torch.Tensor,
        cache: AudioHierarchyCache,
        *,
        allow_skip: bool = True,
    ) -> Dict[str, torch.Tensor]:
        # 1. Lv3 -> Lv2 scatter + dechunk + decoder stack
        scat2 = scatter_chunks_back(lv3_out, cache.idx2, outer_len=cache.h2.size(1))
        down2_in = torch.where(((cache.b2 > 0.5) & cache.v2).unsqueeze(-1), scat2, cache.z2)
        z2_down = self.lv2_down(down2_in) * cache.v2.unsqueeze(-1).to(lv3_out.dtype)
        h2_dec = self.lv2_dechunk(z2_down, cache.b2, valid=cache.v2)
        if allow_skip and self.cfg.skip_scale > 0.0:
            h2_dec = h2_dec + self.cfg.skip_scale * self.lv2_skip(self.lv2_skip_drop(cache.h2))
        h2_dec = h2_dec * cache.v2.unsqueeze(-1).to(h2_dec.dtype)
        h2_dec = self.lv2_norm(AudioHNetEncoder._run_blocks(h2_dec, self.lv2_blocks, cache.v2))
        h2_dec = h2_dec * cache.v2.unsqueeze(-1).to(h2_dec.dtype)

        # 2. Lv2 -> Lv1 scatter + dechunk + decoder stack
        scat1 = scatter_chunks_back(h2_dec, cache.idx1, outer_len=cache.h1.size(1))
        down1_in = torch.where(((cache.b1 > 0.5) & cache.v1).unsqueeze(-1), scat1, cache.z1)
        z1_down = self.lv1_down(down1_in) * cache.v1.unsqueeze(-1).to(h2_dec.dtype)
        h1_dec = self.lv1_dechunk(z1_down, cache.b1, valid=cache.v1)
        if allow_skip and self.cfg.skip_scale > 0.0:
            h1_dec = h1_dec + self.cfg.skip_scale * self.lv1_skip(self.lv1_skip_drop(cache.h1))
        h1_dec = h1_dec * cache.v1.unsqueeze(-1).to(h1_dec.dtype)
        h1_dec = self.lv1_norm(AudioHNetEncoder._run_blocks(h1_dec, self.lv1_blocks, cache.v1))
        h1_dec = h1_dec * cache.v1.unsqueeze(-1).to(h1_dec.dtype)

        # 3. Expand frontend frames back to input mel resolution (trim to orig_len)
        B, T1, _ = h1_dec.shape
        mel_pred = self.mel_head(h1_dec).view(B, T1 * self.cfg.conv_stride, self.cfg.n_mels)[:, : cache.orig_len]
        ac_pred = self.acoustic_head(h1_dec).view(B, T1 * self.cfg.conv_stride, self.cfg.acoustic_dim)[:, : cache.orig_len]
        stop_logits = self.stop_head(h1_dec).squeeze(-1)
        return {"mel_pred": mel_pred, "acoustic_pred": ac_pred, "stop_logits": stop_logits, "lv1_dec": h1_dec}


class AudioHNet(nn.Module):
    """Full symmetric 1D Audio H-Net (Encoder + optional Central fn + U-Net Decoder + Flow Gen)."""

    def __init__(self, cfg: AudioHNetConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = AudioHNetEncoder(cfg)
        self.decoder = AudioHNetDecoder(cfg) if cfg.with_decoder else None
        self.bos_mel_patch = nn.Parameter(torch.zeros(1, cfg.conv_stride, cfg.n_mels))

    def _pack_mel_patches(self, log_mel: torch.Tensor) -> torch.Tensor:
        """Group [B, T, n_mels] into [B, T // stride, stride * n_mels] patches."""
        B, T, M = log_mel.shape
        s = self.cfg.conv_stride
        n_patches = T // s
        return log_mel[:, : n_patches * s].reshape(B, n_patches, s * M)

    def _pack_patch_valid(self, valid: Optional[torch.Tensor], n_patches: int, B: int, device: torch.device) -> torch.Tensor:
        """A target patch is valid iff ALL `conv_stride` frames inside it are valid."""
        if valid is None:
            return torch.ones((B, n_patches), device=device, dtype=torch.bool)
        s = self.cfg.conv_stride
        return valid[:, : n_patches * s].reshape(B, n_patches, s).all(dim=-1)

    def _compute_ar_conditioning(
        self,
        mel_prefix: torch.Tensor,
        lv3_cond: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Single shared causal conditioning path used by BOTH AR Flow training and `generate_audio`."""
        if self.decoder is None:
            raise RuntimeError("AR conditioning requires with_decoder=True")
        x1, v1, _ = self.encoder.frontend(mel_prefix, valid=valid)
        cond_lv1_base = self.decoder.lv1_down(self.decoder.lv2_down(lv3_cond.mean(dim=1, keepdim=True)))
        h_ctx = (x1 + cond_lv1_base) * v1.unsqueeze(-1).to(x1.dtype)
        h_dec = self.decoder.lv1_norm(AudioHNetEncoder._run_blocks(h_ctx, self.decoder.lv1_blocks, v1))
        return h_dec * v1.unsqueeze(-1).to(h_dec.dtype)

    def compute_ar_losses(
        self,
        target_mel: torch.Tensor,
        lv3_cond: torch.Tensor,
        *,
        valid: Optional[torch.Tensor] = None,
        cond_drop_prob: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """Teacher-forced BOS-shifted AR Flow + Stop losses sharing the exact `generate_audio` path."""
        if self.decoder is None or self.decoder.flow_head is None:
            raise RuntimeError("compute_ar_losses requires with_decoder=True and use_flow_head=True")
        B, T, _ = target_mel.shape
        s = self.cfg.conv_stride
        n_patches = T // s
        if n_patches == 0:
            zero = target_mel.sum() * 0.0
            return {"flow_loss": zero, "stop_loss": zero, "ar_loss": zero}

        tgt_patches = self._pack_mel_patches(target_mel)  # [B, n_patches, s * n_mels]
        patch_valid = self._pack_patch_valid(valid, n_patches, B, target_mel.device)

        bos = self.bos_mel_patch.expand(B, -1, -1).to(target_mel.dtype)
        if n_patches > 1:
            shifted_mel = torch.cat([bos, target_mel[:, : (n_patches - 1) * s]], dim=1)
        else:
            shifted_mel = bos
        if valid is not None:
            bos_v = torch.ones((B, s), device=target_mel.device, dtype=torch.bool)
            shifted_v = torch.cat([bos_v, valid[:, : (n_patches - 1) * s]], dim=1) if n_patches > 1 else bos_v
        else:
            shifted_v = None

        cond = self._compute_ar_conditioning(shifted_mel, lv3_cond, valid=shifted_v)  # [B, n_patches, d_lv1]
        flow_loss = self.decoder.flow_head.flow_loss(
            cond, tgt_patches, valid=patch_valid, cond_drop_prob=cond_drop_prob
        )

        # Masked stop-head supervision: 1.0 on the last valid patch of each row, 0.0 on earlier valid patches
        stop_logits = self.decoder.stop_head(cond).squeeze(-1)  # [B, n_patches]
        stop_targets = torch.zeros_like(stop_logits)
        for row in range(B):
            idx = patch_valid[row].nonzero(as_tuple=True)[0]
            if idx.numel() > 0:
                stop_targets[row, idx[-1]] = 1.0
        if bool(patch_valid.any()):
            stop_loss = F.binary_cross_entropy_with_logits(stop_logits[patch_valid], stop_targets[patch_valid])
        else:
            stop_loss = stop_logits.sum() * 0.0

        return {"flow_loss": flow_loss, "stop_loss": stop_loss, "ar_loss": flow_loss + stop_loss}

    def forward(
        self,
        log_mel: torch.Tensor,
        *,
        acoustic: Optional[torch.Tensor] = None,
        valid: Optional[torch.Tensor] = None,
        center_fn: Optional[Any] = None,
        allow_skip: bool = True,
        compute_loss: bool = False,
        cond_drop_prob: float = 0.0,
        status: str = "provisional",
    ) -> Dict[str, Any]:
        packet, metrics = self.encoder(log_mel, acoustic=acoustic, valid=valid, status=status)
        cache: AudioHierarchyCache = metrics["hierarchy_cache"]  # type: ignore[assignment]
        lv3_out = center_fn(packet) if center_fn is not None else packet.tokens
        result: Dict[str, Any] = {"packet": packet, "lv3_out": lv3_out, "metrics": metrics}

        if self.decoder is not None:
            dec = self.decoder(lv3_out, cache, allow_skip=allow_skip)
            result.update(dec)
            if compute_loss:
                stride = self.cfg.conv_stride
                if log_mel.size(1) > stride:
                    pred_m = dec["mel_pred"][:, :-stride]
                    tgt_m = log_mel[:, stride:]
                    if valid is not None:
                        vm = valid[:, stride:]
                        if bool(vm.any()):
                            vm_exp = vm.unsqueeze(-1).expand_as(pred_m)
                            mel_loss = F.smooth_l1_loss(pred_m[vm_exp], tgt_m[vm_exp])
                        else:
                            mel_loss = pred_m.sum() * 0.0
                    else:
                        mel_loss = F.smooth_l1_loss(pred_m, tgt_m)
                else:
                    mel_loss = dec["mel_pred"].sum() * 0.0

                total = mel_loss + metrics["L1_ratio_loss"] + metrics["L2_ratio_loss"]
                result["mel_loss"] = mel_loss

                if self.decoder.flow_head is not None:
                    ar = self.compute_ar_losses(log_mel, lv3_out, valid=valid, cond_drop_prob=cond_drop_prob)
                    result["flow_loss"] = ar["flow_loss"]
                    result["stop_loss"] = ar["stop_loss"]
                    total = total + ar["ar_loss"]

                result["loss"] = total
        return result

    @torch.no_grad()
    def generate_audio(
        self,
        lv3_cond: torch.Tensor,
        *,
        max_patches: int = 25,
        flow_steps: int = 8,
        cfg_scale: float = 1.0,
        stop_threshold: float = 0.85,
        vocoder: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, torch.Tensor]:
        """Autoregressively generate log-mel patches using the exact shared `_compute_ar_conditioning` path."""
        if self.decoder is None or self.decoder.flow_head is None:
            raise RuntimeError("generate_audio requires with_decoder=True and use_flow_head=True")
        if lv3_cond.ndim != 3 or lv3_cond.size(-1) != self.cfg.d_lv3:
            raise ValueError(f"Expected lv3_cond [B, K, {self.cfg.d_lv3}], got {tuple(lv3_cond.shape)}")

        B = lv3_cond.size(0)
        generated = [self.bos_mel_patch.expand(B, -1, -1).to(lv3_cond.dtype)]
        eos_probs = []
        finished = torch.zeros((B,), device=lv3_cond.device, dtype=torch.bool)
        lengths = torch.full((B,), max_patches, device=lv3_cond.device, dtype=torch.long)

        for step_idx in range(max_patches):
            mel_so_far = torch.cat(generated, dim=1)
            cond_seq = self._compute_ar_conditioning(mel_so_far, lv3_cond)
            cond_t = cond_seq[:, -1:]  # [B, 1, d_lv1]

            next_patch = self.decoder.flow_head.sample(
                cond_t, steps=flow_steps, cfg_scale=cfg_scale, generator=generator
            )
            next_mel = next_patch.view(B, self.cfg.conv_stride, self.cfg.n_mels)
            next_mel = torch.where(finished.view(B, 1, 1), torch.zeros_like(next_mel), next_mel)
            generated.append(next_mel)

            p_stop = torch.sigmoid(self.decoder.stop_head(cond_t).squeeze(-1))  # [B, 1]
            eos_probs.append(p_stop)
            newly_done = (~finished) & (p_stop.squeeze(-1) >= stop_threshold)
            if bool(newly_done.any()):
                lengths = torch.where(newly_done, torch.full_like(lengths, step_idx + 1), lengths)
                finished = finished | newly_done
            if bool(finished.all()):
                break

        mel_out = torch.cat(generated[1:], dim=1)  # exclude BOS seed patch
        out: Dict[str, torch.Tensor] = {
            "mel": mel_out,
            "eos_probs": torch.cat(eos_probs, dim=1),
            "lengths": lengths,
        }
        if vocoder is not None:
            out["waveform"] = vocoder(mel_out)
        return out


class AudioCentralAdapter(nn.Module):
    """Appends AudioPacket into CentralHybridLM via streaming Append (d=1024)."""

    def __init__(self, center_dim: int = 1024, acoustic_dim: int = 8, init_scale: float = 0.1):
        super().__init__()
        self.norm = RMSNorm(center_dim)
        self.proj = nn.Linear(center_dim, center_dim, bias=False)
        self.acoustic_proj = nn.Linear(acoustic_dim, center_dim, bias=True)
        nn.init.zeros_(self.acoustic_proj.bias)
        self.scale = nn.Parameter(torch.full((center_dim,), float(init_scale)))

    def project_audio(self, packet: AudioPacket) -> torch.Tensor:
        h = self.proj(self.norm(packet.tokens)) + self.acoustic_proj(packet.acoustic_summary.to(packet.tokens.dtype))
        y = h * self.scale.to(h.dtype)
        return y * packet.valid.unsqueeze(-1).to(y.dtype)

    def append_audio_to_center(
        self,
        center: CentralHybridLM,
        packet: AudioPacket,
        center_state: Optional[Dict[str, Any]] = None,
        cum_ratio: float = 0.1,
        *, graph_runner=None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Append a single-row (B=1) AudioPacket, preserving inter-packet frame gaps and session metadata."""
        if packet.tokens.size(0) != 1:
            raise ValueError("Streaming append expects batch size 1")
        base_state = dict(center_state) if center_state else {}
        valid_idx = packet.valid[0].nonzero(as_tuple=True)[0]
        if valid_idx.numel() == 0:
            return packet.tokens[:, :0], {**base_state, "has_audio": True, "last_raw_text_byte_pos": None}

        aud_in = self.project_audio(packet)[:, valid_idx]
        raw_pos = packet.frame_positions[:, valid_idx]
        first_raw = int(raw_pos[0, 0].item())
        last_raw = int(raw_pos[0, -1].item())

        prev_audio = base_state.get("last_raw_audio_meta")
        same_utt = (
            isinstance(prev_audio, dict)
            and prev_audio.get("source_id") == packet.source_id
            and prev_audio.get("utterance_id") == packet.utterance_id
            and prev_audio.get("frame_ms") == packet.frame_ms
        )
        if "last_byte_pos" not in base_state:
            start = first_raw
        elif same_utt and prev_audio.get("last_raw_frame_pos") is not None:
            gap = max(1, first_raw - int(prev_audio["last_raw_frame_pos"]))
            start = int(base_state["last_byte_pos"]) + gap
        else:
            start = int(base_state["last_byte_pos"]) + 1

        rel_pos = raw_pos - raw_pos[:, :1]
        aud_pos = start + rel_pos

        out, core_state = _stream_center(center, aud_in, center_state, aud_pos, cum_ratio, graph_runner=graph_runner)
        new_state = {
            **base_state,
            **core_state,
            "has_audio": True,
            "last_raw_text_byte_pos": None,
            "last_raw_audio_meta": {
                "source_id": packet.source_id,
                "utterance_id": packet.utterance_id,
                "frame_ms": packet.frame_ms,
                "last_raw_frame_pos": last_raw,
            },
        }
        return out, new_state
