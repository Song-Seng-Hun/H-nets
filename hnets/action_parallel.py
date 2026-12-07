"""GRU-free Haru-style parallel action trajectory decoder (S16 3-seed validated).

Replaces the sequential GRUCell rollout with a single parallel causal pass over
H step queries, supporting:
- Multi-token central input [B, N, D] (e.g. Vision-in-context + Brain prefix)
  with optional bool central_mask [B, N], plus single-token [B, 1, D] parity.
- Polar (angle x speed) motion with Straight-Through Executable (STE) motion
  conditioning into button heads (exact discrete landing forward, smooth soft
  gradients backward).
- Dedicated immediate (t=0) readout head separated from auxiliary future
  (t=1..H-1) readout heads, preserving both 20Hz (c1) and 5Hz (c4) quality.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from hnets.action_codec import ActionState, MODIFIERS, MOTION, ZERO
from hnets.model import RMSNorm


class ParallelCausalBlock(nn.Module):
    """Lightweight causal self-attention + SiLU MLP block over H action queries."""

    def __init__(self, h: int, n_heads: int = 4):
        super().__init__()
        if h % n_heads != 0:
            raise ValueError(f"hidden_dim ({h}) must be divisible by parallel_heads ({n_heads})")
        self.n_heads = n_heads
        self.head_dim = h // n_heads
        self.norm1 = RMSNorm(h)
        self.qkv = nn.Linear(h, 3 * h, bias=False)
        self.proj = nn.Linear(h, h, bias=False)
        self.norm2 = RMSNorm(h)
        self.mlp = nn.Sequential(
            nn.Linear(h, 2 * h),
            nn.SiLU(),
            nn.Linear(2 * h, h),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, H, h = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, H, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(b, H, h)
        x = x + self.proj(y)
        x = x + self.mlp(self.norm2(x))
        return x


class MultiTokenReadout(nn.Module):
    """State-conditioned single-query cross-attention readout over [B, N, D] brain tokens."""

    def __init__(self, d_center: int, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads if d_center % n_heads == 0 else 1
        self.head_dim = d_center // self.n_heads
        self.q_norm = RMSNorm(d_center)
        self.kv_norm = RMSNorm(d_center)
        self.q_proj = nn.Linear(d_center, d_center, bias=False)
        self.k_proj = nn.Linear(d_center, d_center, bias=False)
        self.v_proj = nn.Linear(d_center, d_center, bias=False)
        self.out_proj = nn.Linear(d_center, d_center, bias=False)

    def forward(
        self,
        central: torch.Tensor,
        state_token: torch.Tensor,
        central_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, n, d = central.shape
        if n == 1 and central_mask is None:
            return central[:, 0]
        if central_mask is not None:
            if central_mask.shape != (b, n) or central_mask.dtype != torch.bool:
                raise ValueError("central_mask must be bool [B, N]")
            if not central_mask.any(dim=-1).all():
                raise ValueError("each batch row must have at least one valid central token")
        q = self.q_proj(self.q_norm(state_token)).view(b, 1, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_norm(central)
        k = self.k_proj(kv).view(b, n, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv).view(b, n, self.n_heads, self.head_dim).transpose(1, 2)
        attn_mask = None
        if central_mask is not None:
            attn_mask = central_mask.view(b, 1, 1, n)
        pooled = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        pooled = pooled.transpose(1, 2).contiguous().view(b, d)
        return self.out_proj(pooled)


class ParallelActionTrajectoryDecoder(nn.Module):
    """Stateless GRU-free parallel action trajectory decoder (S16).

    Matches ActionTrajectoryDecoder's public output dictionary contract while
    removing all sequential RNN loops and accepting multi-token [B, N, D]
    brain/vision-prefix representations.
    """

    SPEED_VALUES = (
        0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0,
        24.0, 32.0, 48.0, 64.0, 96.0, 128.0, 192.0, 256.0,
    )

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d, h = cfg.d_center, cfg.hidden_dim
        self.token_pool = MultiTokenReadout(d, n_heads=cfg.parallel_heads)
        self.condition = nn.Linear(2 * d, h)
        if cfg.hands_direct:
            self.hands_ctx_proj = nn.Linear(126, h, bias=False)
        if cfg.use_waypoint:
            self.wp_head = nn.Sequential(nn.Linear(h, max(h // 2, 1)), nn.SiLU(), nn.Linear(max(h // 2, 1), 2))
            self.init_feat_proj = nn.Linear(136, h)
        else:
            self.init_feat_proj = nn.Linear(131, h)
        self.step_embedding = nn.Embedding(cfg.horizon, h)
        self.blocks = nn.ModuleList(
            [ParallelCausalBlock(h, n_heads=cfg.parallel_heads) for _ in range(cfg.parallel_layers)]
        )
        self.norm = RMSNorm(h)

        # Future (or shared when split_t0_head=False) output heads
        self.angle_head = nn.Linear(h, cfg.polar_n_angles)
        self.angle_to_speed = nn.Linear(cfg.polar_n_angles, h, bias=False)
        self.speed_head = nn.Linear(h, len(self.SPEED_VALUES))
        if cfg.motion_to_button:
            self.motion_to_btn = nn.Sequential(nn.Linear(6, h), nn.SiLU(), nn.Linear(h, h))
        if cfg.hands_direct:
            self.hands_btn_proj = nn.Linear(126, h, bias=False)
            self.local_ch_state = nn.Linear(2, 4)
        self.channel_head = nn.Linear(h, 63 * 4)
        self.wheel_head = nn.Linear(h, 3)
        self.text_head = nn.Linear(h, 1)

        if cfg.split_t0_head:
            self.t0_angle_head = nn.Linear(h, cfg.polar_n_angles)
            self.t0_angle_to_speed = nn.Linear(cfg.polar_n_angles, h, bias=False)
            self.t0_speed_head = nn.Linear(h, len(self.SPEED_VALUES))
            if cfg.motion_to_button:
                self.t0_motion_to_btn = nn.Sequential(nn.Linear(6, h), nn.SiLU(), nn.Linear(h, h))
            if cfg.hands_direct:
                self.t0_hands_btn_proj = nn.Linear(126, h, bias=False)
                self.t0_local_ch_state = nn.Linear(2, 4)
            self.t0_channel_head = nn.Linear(h, 63 * 4)
            self.t0_wheel_head = nn.Linear(h, 3)
            self.t0_text_head = nn.Linear(h, 1)

        self.register_buffer("motion_values", torch.tensor(MOTION.values, dtype=torch.float32))
        self.register_buffer("speed_values", torch.tensor(self.SPEED_VALUES, dtype=torch.float32))
        angles = torch.arange(cfg.polar_n_angles, dtype=torch.float32) * (2.0 * math.pi / cfg.polar_n_angles)
        self.register_buffer("cos_bins", torch.cos(angles))
        self.register_buffer("sin_bins", torch.sin(angles))
        self.register_buffer('_modifier_indices',torch.tensor(MODIFIERS,dtype=torch.long),persistent=False)
        self.register_buffer('_ordinary_indices',torch.tensor([i for i in range(63) if i not in MODIFIERS],dtype=torch.long),persistent=False)

    def _quantize_to_motion_id(self, val: torch.Tensor) -> torch.Tensor:
        return (val.unsqueeze(-1) - self.motion_values).abs().argmin(dim=-1)

    def dxdy_to_polar_targets(self, dx_ids: torch.Tensor, dy_ids: torch.Tensor):
        vx = self.motion_values[dx_ids.long()]
        vy = self.motion_values[dy_ids.long()]
        mag = torch.hypot(vx, vy)
        speed_id = (mag.unsqueeze(-1) - self.speed_values).abs().argmin(dim=-1)
        theta = torch.atan2(vy, vx)
        step = 2.0 * math.pi / self.cfg.polar_n_angles
        angle_id = torch.round(theta / step).long() % self.cfg.polar_n_angles
        return speed_id, angle_id

    def _decode_motion_logits(self, h_seq: torch.Tensor):
        H = h_seq.size(1)
        if not self.cfg.split_t0_head:
            ang = self.angle_head(h_seq)
            ang_p = F.softmax(ang, dim=-1)
            spd = self.speed_head(h_seq + self.angle_to_speed(ang_p))
            return ang, ang_p, spd
        h0 = h_seq[:, :1]
        ang0 = self.t0_angle_head(h0)
        ang0_p = F.softmax(ang0, dim=-1)
        spd0 = self.t0_speed_head(h0 + self.t0_angle_to_speed(ang0_p))
        if H == 1:
            return ang0, ang0_p, spd0
        hf = h_seq[:, 1:]
        angf = self.angle_head(hf)
        angf_p = F.softmax(angf, dim=-1)
        spdf = self.speed_head(hf + self.angle_to_speed(angf_p))
        return (
            torch.cat([ang0, angf], dim=1),
            torch.cat([ang0_p, angf_p], dim=1),
            torch.cat([spd0, spdf], dim=1),
        )

    def _decode_button_logits(self, h_seq, m_feat, init_hands, scale0, ch_local0):
        b, H, _ = h_seq.shape
        cfg = self.cfg
        if not cfg.split_t0_head:
            h_btn = h_seq
            if cfg.motion_to_button:
                h_btn = h_btn + self.motion_to_btn(m_feat)
            if cfg.hands_direct:
                h_btn = h_btn + self.hands_btn_proj(init_hands * scale0).unsqueeze(1)
            raw_ch = self.channel_head(h_btn).view(b, H, 63, 4)
            if cfg.hands_direct:
                raw_ch = raw_ch + self.local_ch_state(ch_local0)
            return raw_ch, self.wheel_head(h_btn), self.text_head(h_btn).squeeze(-1)

        h0_btn = h_seq[:, :1]
        if cfg.motion_to_button:
            h0_btn = h0_btn + self.t0_motion_to_btn(m_feat[:, :1])
        if cfg.hands_direct:
            h0_btn = h0_btn + self.t0_hands_btn_proj(init_hands * scale0).unsqueeze(1)
        ch0 = self.t0_channel_head(h0_btn).view(b, 1, 63, 4)
        if cfg.hands_direct:
            ch0 = ch0 + self.t0_local_ch_state(ch_local0)
        w0 = self.t0_wheel_head(h0_btn)
        tx0 = self.t0_text_head(h0_btn).squeeze(-1)
        if H == 1:
            return ch0, w0, tx0

        hf_btn = h_seq[:, 1:]
        if cfg.motion_to_button:
            hf_btn = hf_btn + self.motion_to_btn(m_feat[:, 1:])
        if cfg.hands_direct:
            hf_btn = hf_btn + self.hands_btn_proj(init_hands * scale0).unsqueeze(1)
        chf = self.channel_head(hf_btn).view(b, H - 1, 63, 4)
        if cfg.hands_direct:
            chf = chf + self.local_ch_state(ch_local0)
        return (
            torch.cat([ch0, chf], dim=1),
            torch.cat([w0, self.wheel_head(hf_btn)], dim=1),
            torch.cat([tx0, self.text_head(hf_btn).squeeze(-1)], dim=1),
        )

    def pack_states(self,states,dev,dtype):
        if any(getattr(s,'action_format','action-v1')!='action-v1' for s in states):raise ValueError('v1 S16 decoder cannot consume action-v2; Step B head required')
        return (torch.tensor([s.held for s in states],device=dev,dtype=torch.bool),
                torch.tensor([s.owned for s in states],device=dev,dtype=torch.bool),
                torch.tensor([s.pending_tap for s in states],device=dev,dtype=torch.bool),
                torch.tensor([s.supported for s in states],device=dev,dtype=torch.bool),
                torch.tensor([s.cursor_uv if s.cursor_position_valid else (0.,0.) for s in states],device=dev,dtype=dtype),
                torch.tensor([(s.width-1,s.height-1) for s in states],device=dev,dtype=dtype),
                torch.tensor([s.cursor_position_valid for s in states],device=dev,dtype=torch.bool),
                torch.tensor([s.text_ready and s.text_focus and not s.ime_preedit for s in states],device=dev,dtype=torch.bool),
                torch.tensor([s.last_executed for s in states],device=dev,dtype=dtype),
                torch.tensor([256.,256.,1.],device=dev,dtype=dtype))

    def forward(
        self,
        central: torch.Tensor,
        state_token: torch.Tensor,
        states: Sequence[ActionState],
        valid_steps: Optional[torch.Tensor] = None,
        *,
        decode_steps: Optional[int] = None,
        central_mask: Optional[torch.Tensor] = None,
        _packed_state=None,
    ):
        b = central.size(0)
        cfg = self.cfg
        H = cfg.horizon
        if central.ndim != 3 or central.size(1) < 1 or central.size(2) != cfg.d_center:
            raise ValueError("central must be [B, N>=1, d_center]")
        if state_token.shape != (b, 1, cfg.d_center) or (_packed_state is None and len(states) != b):
            raise ValueError("one state_token [B,1,d_center] and ActionState per batch row required")
        dev, dtype = central.device, central.dtype
        if valid_steps is None:
            valid_steps = torch.ones(b, H, device=dev, dtype=torch.bool)
        if valid_steps.shape != (b, H) or valid_steps.dtype != torch.bool:
            raise ValueError("valid_steps must be bool [B,H]")
        if decode_steps is not None:
            if type(decode_steps) is not int or not 1 <= decode_steps <= H:
                raise ValueError("invalid decode prefix")
            H = decode_steps
            valid_steps = valid_steps[:, :H]

        held0,owned0,pending0,supported,uv0,geom,uv_valid,ready0,last0,motion_scale = self.pack_states(states,dev,dtype) if _packed_state is None else _packed_state

        # 1) Pool [B, N, D] brain representation + build context and waypoint
        pooled_central = self.token_pool(central, state_token, central_mask=central_mask)
        raw_ctx = self.condition(torch.cat([pooled_central, state_token[:, 0]], -1))
        init_hands = torch.cat([held0.to(dtype), pending0.to(dtype)], -1)
        scale0 = init_hands.sum(-1, keepdim=True).clamp_min(1.0).rsqrt()
        if cfg.hands_direct:
            raw_ctx = raw_ctx + self.hands_ctx_proj(init_hands * scale0)
        context = torch.tanh(raw_ctx)

        wp_uv = None
        if cfg.use_waypoint:
            wp_uv = (uv0 + torch.tanh(self.wp_head(context))).clamp(0.0, 1.0)
            err0 = wp_uv - uv0
            dist0 = err0.norm(dim=-1, keepdim=True)
            feat0 = torch.cat(
                [uv0, held0.to(dtype), pending0.to(dtype),
                 last0 / motion_scale, wp_uv, err0, dist0],
                -1,
            )
        else:
            feat0 = torch.cat(
                [uv0, held0.to(dtype), pending0.to(dtype), last0 / motion_scale],
                -1,
            )

        # 2) Parallel H-step query expansion (no RNN loop)
        q = (
            context.unsqueeze(1)
            + self.init_feat_proj(feat0).unsqueeze(1)
            + self.step_embedding.weight[:H].unsqueeze(0)
        )
        for blk in self.blocks:
            q = blk(q)
        h_seq = self.norm(q)

        # 3) Parallel polar motion + optional STE executable-motion conditioning
        ang, ang_p, spd = self._decode_motion_logits(h_seq)
        spd_p = F.softmax(spd, dim=-1)
        exp_r = (spd_p * self.speed_values.to(dtype)).sum(-1)
        exp_cos = (ang_p * self.cos_bins.to(dtype)).sum(-1)
        exp_sin = (ang_p * self.sin_bins.to(dtype)).sum(-1)
        exp_motion = torch.stack([exp_r * exp_cos, exp_r * exp_sin], -1)

        with torch.no_grad():
            ai = ang.argmax(-1)
            si = spd.argmax(-1)
            r = self.speed_values[si]
            zero_m = si == 0
            dx_pred = torch.where(zero_m, torch.zeros_like(r), r * self.cos_bins[ai])
            dy_pred = torch.where(zero_m, torch.zeros_like(r), r * self.sin_bins[ai])
            xi_raw = self._quantize_to_motion_id(dx_pred)
            yi_raw = self._quantize_to_motion_id(dy_pred)
            hard_motion = torch.stack(
                [self.motion_values[xi_raw], self.motion_values[yi_raw]], -1
            ).to(dtype)

        cond_motion = hard_motion + (exp_motion - exp_motion.detach()) if cfg.ste_motion else exp_motion
        cum_motion = cond_motion.cumsum(dim=1)
        landed_uv = (uv0.unsqueeze(1) + cum_motion / geom.unsqueeze(1)).clamp(0.0, 1.0)
        landed_uv = torch.where(uv_valid.view(b, 1, 1), landed_uv, uv0.unsqueeze(1).expand(b, H, 2))
        before_uv = torch.cat([uv0.unsqueeze(1), landed_uv[:, :-1]], dim=1)

        # 4) Parallel button/wheel/text heads
        m_feat = torch.cat([cond_motion / 256.0, before_uv, landed_uv], -1)
        ch_local0 = torch.stack([held0.to(dtype), pending0.to(dtype)], -1).unsqueeze(1)
        raw_channels, wheel_logits, raw_text = self._decode_button_logits(
            h_seq, m_feat, init_hands, scale0, ch_local0
        )

        # 5) Deterministic codec feasibility & discrete state scan (no gradients)
        ordinary,modifiers = self._ordinary_indices,self._modifier_indices
        held, owned, pending, ready = held0, owned0, pending0, ready0
        uv = uv0
        feas_list, text_ok_list, cmd_list, tx_sel_list = [], [], [], []
        before_list, after_list, motion_list = [], [], []
        xi_list, yi_list, wi_list = [], [], []
        for t in range(H):
            active = valid_steps[:, t]
            feasible = torch.ones(b, 63, 4, device=dev, dtype=torch.bool)
            feasible[:, :, 3] = ~held & ~pending
            feasible[:, :, 1] = ~pending
            feasible[:, :, 2] = ~held | owned
            feasible[:, :, 1:] &= supported.unsqueeze(-1)
            feas_list.append(feasible)

            text_ok = ready & ~held[:, modifiers].any(-1)
            text_ok_list.append(text_ok)

            with torch.no_grad():
                ch_t = raw_channels[:, t].masked_fill(~feasible, -1e4)
                choice = ch_t.argmax(-1)
                ordinary_tap = (choice[:, ordinary] == 3).any(-1)
                modifier_taps = choice[:, modifiers] == 3
                first = modifier_taps.long().argmax(-1)
                allow = (
                    (torch.arange(len(MODIFIERS), device=dev).unsqueeze(0) == first.unsqueeze(-1))
                    & ~ordinary_tap.unsqueeze(-1)
                )
                decode_feasible = feasible.clone()
                decode_feasible[:, modifiers, 3] &= allow | (
                    ~modifier_taps.any(-1, keepdim=True) & ~ordinary_tap.unsqueeze(-1)
                )
                decode_ch = ch_t.masked_fill(~decode_feasible, -1e4)
                tx_t = raw_text[:, t].masked_fill(~text_ok, -1e4)
                text_choice = (tx_t > 0) & active
                ready = ready & ~text_choice
                cmd = decode_ch.argmax(-1)
                cmd = torch.where((active & ~text_choice).unsqueeze(-1), cmd, torch.zeros_like(cmd))
                active_phys = active & ~text_choice
                xi_t = torch.where(active_phys, xi_raw[:, t], torch.full_like(xi_raw[:, t], ZERO))
                yi_t = torch.where(active_phys, yi_raw[:, t], torch.full_like(yi_raw[:, t], ZERO))
                wi_t = torch.where(active_phys, wheel_logits[:, t].argmax(-1) - 1, torch.zeros_like(xi_t))
                mot_t = torch.stack([self.motion_values[xi_t], self.motion_values[yi_t]], -1).to(dtype)
                bef_t = uv.clone()
                aft_t = (uv + mot_t / geom).clamp(0.0, 1.0)
                uv = torch.where(uv_valid.unsqueeze(-1), aft_t, uv)
                next_held = torch.where(cmd == 1, True, torch.where(cmd == 2, False, held))
                next_held = torch.where(pending, False, next_held)
                next_owned = torch.where(cmd == 1, True, torch.where((cmd == 2) | pending, False, owned))
                held = torch.where(active.unsqueeze(-1), next_held, held & ~pending)
                owned = torch.where(active.unsqueeze(-1), next_owned, owned & ~pending)
                pending = torch.zeros_like(pending)
                cmd_list.append(cmd)
                tx_sel_list.append(text_choice)
                xi_list.append(xi_t)
                yi_list.append(yi_t)
                wi_list.append(wi_t)
                motion_list.append(mot_t)
                before_list.append(bef_t)
                after_list.append(uv.clone())

        feasible_all = torch.stack(feas_list, dim=1)
        text_ok_all = torch.stack(text_ok_list, dim=1)
        result = {
            "angle_logits": ang,
            "speed_logits": spd,
            "channel_logits": raw_channels.masked_fill(~feasible_all, -1e4),
            "wheel_logits": wheel_logits,
            "text_commit_gate": raw_text.masked_fill(~text_ok_all, -1e4),
            "commands": torch.stack(cmd_list, dim=1),
            "dx_ids": torch.stack(xi_list, dim=1),
            "dy_ids": torch.stack(yi_list, dim=1),
            "wheel": torch.stack(wi_list, dim=1),
            "text_selected": torch.stack(tx_sel_list, dim=1),
            "motion": torch.stack(motion_list, dim=1),
            "cursor_before": torch.stack(before_list, dim=1),
            "cursor_after": torch.stack(after_list, dim=1),
            "feasible": feasible_all,
            "text_feasible": text_ok_all,
            "valid_steps": valid_steps,
            "cursor_kind": "predicted",
            "cursor_position_valid": uv_valid,
        }
        if cfg.use_waypoint:
            result["wp_uv"] = wp_uv
        return result
