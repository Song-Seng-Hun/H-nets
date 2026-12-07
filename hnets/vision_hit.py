"""HiT v0.1 Vision Frontend and CentralPrefixAdapter for H-nets.

Implements the fixed-budget image prefix pipeline (`Vision_IDEA_BACKLOG.md §4`)
and the Prefix -> Append central connection contract (`Multimodal_v2 §9`, R11):
  256x256 RGB -> PatchEmbed3D (d=384, N=256)
              -> VisionStage (4x4 window attn)
              -> 2x2 cell pool (d=768, N=64)
              -> VisionStage (4x4 window attn)
              -> Fixed K=32 query resampler (d=1024) + 2D slot coords
              -> Lv3 bidirectional Full Attn (+ optional elem gate)
              -> VisionPacket -> CentralPrefixAdapter -> CentralHybridLM

"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from typing import Any, ClassVar, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from hnets.stream_accel import StreamingGraphMixin

from hnets.model import (
    CentralHybridLM,
    HNetStage,
    HierarchicalHNetLM,
    RMSNorm,
    SwiGLU,
    _stream_center,
)


@dataclass(frozen=True)
class VisionHiTConfig:
    """Configuration for HiT v0.1 fixed-budget vision frontend."""

    in_chans: int = 3
    img_size: Union[int, Tuple[int, int]] = 256
    patch_size: int = 16
    t_patch: int = 1
    d_lv1: int = 384
    d_lv2: int = 768
    d_lv3: int = 1024
    heads_lv1: int = 6
    heads_lv2: int = 12
    heads_lv3: int = 16
    window_size: int = 4
    num_slots: int = 32
    ffn_mult: float = 2.667
    gate_mode: str = "elem"  # "elem" or "none"
    n_registers: int = 4
    dropout: float = 0.0
    adapter_init_scale: float = 0.1
    with_decoder: bool = False
    skip_scale: float = 1.0
    grouping_mode: str = "dynamic_merge"
    grouping_temperature: float = 1.0
    grouping_spatial_scale: float = 2.0
    grouping_spatial_decay: float = 0.25
    encoder_downsample: str = "pixelunshuffle"
    decoder_upsample: str = "pixelshuffle"
    decoder_shifted_window: bool = True
    decoder_pixel_refine: bool = True
    decoder_group_rel_pos: bool = False
    grouping_bg_sink: bool = False
    grouping_dc_residual: Optional[bool] = None

    allow_partial_windows: ClassVar[bool] = False

    def __post_init__(self) -> None:
        if type(self.grouping_bg_sink) is not bool:
            raise ValueError("grouping_bg_sink must be bool")
        if self.grouping_dc_residual is None:
            auto_dc = (
                self.grouping_mode == "dynamic_merge"
                and not self.grouping_bg_sink
                and type(self.num_slots) is int
                and self.num_slots >= 2
            )
            object.__setattr__(self, "grouping_dc_residual", auto_dc)
        elif type(self.grouping_dc_residual) is not bool:
            raise ValueError("grouping_dc_residual must be bool")
        if self.grouping_bg_sink and self.grouping_dc_residual:
            raise ValueError("grouping_bg_sink and grouping_dc_residual are mutually exclusive")
        if (self.grouping_bg_sink or self.grouping_dc_residual) and (
            self.grouping_mode != "dynamic_merge" or type(self.num_slots) is not int or self.num_slots < 2
        ):
            raise ValueError("background summary / DC-residual requires dynamic_merge and at least two slots")
        if self.grouping_mode not in ("fixed", "dynamic_merge"):
            raise ValueError("grouping_mode must be fixed or dynamic_merge")
        if isinstance(self.grouping_temperature, bool) or not isinstance(self.grouping_temperature, (int, float)) or not math.isfinite(self.grouping_temperature) or self.grouping_temperature <= 0:
            raise ValueError("grouping_temperature must be finite and positive")
        if isinstance(self.grouping_spatial_scale, bool) or not isinstance(self.grouping_spatial_scale, (int, float)) or not math.isfinite(self.grouping_spatial_scale) or self.grouping_spatial_scale < 0:
            raise ValueError("grouping_spatial_scale must be finite and non-negative")
        if isinstance(self.grouping_spatial_decay, bool) or not isinstance(self.grouping_spatial_decay, (int, float)) or not math.isfinite(self.grouping_spatial_decay) or not (0.0 <= self.grouping_spatial_decay <= 1.0):
            raise ValueError("grouping_spatial_decay must be finite in [0, 1]")
        if self.grouping_mode == "dynamic_merge" and (type(self.num_slots) is not int or self.num_slots < 1):
            raise ValueError("dynamic grouping requires positive num_slots")
        if self.encoder_downsample not in ("avgpool", "pixelunshuffle"):
            raise ValueError("encoder_downsample must be avgpool or pixelunshuffle")
        if self.decoder_upsample not in ("repeat", "pixelshuffle"):
            raise ValueError("decoder_upsample must be repeat or pixelshuffle")
        if type(self.decoder_shifted_window) is not bool or type(self.decoder_pixel_refine) is not bool or type(self.decoder_group_rel_pos) is not bool:
            raise ValueError("decoder feature flags must be bool")
        if type(self.img_size) is not int and (not isinstance(self.img_size, tuple) or len(self.img_size) != 2):
            raise ValueError("img_size must be a positive int or (height,width) tuple")
        if any(type(n) is not int or n < 1 for n in self.img_hw):
            raise ValueError("image dimensions must be positive integers")
        if type(self.patch_size) is not int or self.patch_size < 1 or type(self.window_size) is not int or self.window_size < 1:
            raise ValueError("patch_size and window_size must be positive integers")
        if any(n % self.patch_size for n in self.img_hw):
            raise ValueError("image dimensions must be divisible by patch_size")
        grids = tuple(n // self.patch_size for n in self.img_hw)
        if any(n % 2 or n % self.window_size for n in grids):
            raise ValueError("Lv1 grids must be even and divisible by window_size")
        if self.allow_partial_windows and self.with_decoder:
            raise ValueError("partial windows are encoder-only")
        if (self.grouping_mode == "fixed" or self.with_decoder) and not self.allow_partial_windows and any((n // 2) % self.window_size for n in grids):
            raise ValueError("fixed grouping or decoder requires Lv2 grids divisible by window_size")
        if self.gate_mode not in ("elem", "none"):
            raise ValueError(f"Unsupported gate_mode: {self.gate_mode}")
        if self.d_lv1 % self.heads_lv1 or self.d_lv2 % self.heads_lv2 or self.d_lv3 % self.heads_lv3:
            raise ValueError("Stage dims must be divisible by their head counts")


    @property
    def img_hw(self) -> Tuple[int, int]:
        """Normalized (height,width); retain legacy scalar img_size unchanged."""
        return (self.img_size, self.img_size) if type(self.img_size) is int else self.img_size


@dataclass(frozen=True)
class PartialWindowVisionHiTConfig(VisionHiTConfig):
    """Explicit encoder-only partial-window route; legacy config schema unchanged."""
    allow_partial_windows: ClassVar[bool] = True

    def to_dict(self):
        """Versioned new-route recipe; legacy asdict schema remains unchanged."""
        return dict(format='vision-hit-partial-v1', config=asdict(self))


def vision_config_from_dict(value):
    """Load the explicit versioned recipe used by new Unified runtime metadata."""
    if set(value) != {'format', 'config'} or value['format'] != 'vision-hit-partial-v1':
        raise ValueError('explicit vision-hit-partial-v1 recipe required')
    config = dict(value['config'])
    if isinstance(config.get('img_size'), list):
        config['img_size'] = tuple(config['img_size'])
    return PartialWindowVisionHiTConfig(**config)


@dataclass(frozen=True)
class VisionPacket:
    """Typed spatial vision packet for Prefix or time-ordered Append."""

    tokens: torch.Tensor       # [B, K, d_lv3]
    valid: torch.Tensor        # [B, K] bool
    slot_coords: torch.Tensor  # [B, K, 2] normalized (u, v) in [0, 1]
    attn_weights: Optional[torch.Tensor] # [B,K,Nsource]; None for incompatible merged source grids
    frame_id: int = 0
    capture_time: float = 0.0
    available_at: float = 0.0
    source_id: str = "screen"
    dt_policy: str = "logical_unit"
    view_id: int = 0  # 0 global, 1..M ROI, -1 merged views
    crop_box: Union[Tuple[float, float, float, float], torch.Tensor] = (0.0, 0.0, 1.0, 1.0)


@dataclass(frozen=True)
class VisionHierarchyCache:
    """Encoder spatial states saved for symmetric VAE-Free U-Net decoding."""

    grid_lv1: Tuple[int, int]
    grid_lv2: Tuple[int, int]
    h1: torch.Tensor
    h2: Optional[torch.Tensor]  # None only for dynamic encoder-only incompatible Lv2 grids
    attn_weights: torch.Tensor  # [B, K, N_lv2], coarse unpool weights
    lv1_assign: Optional[torch.Tensor] = None  # [B,K,N1], columns sum to one
    group_ids: Optional[torch.Tensor] = None   # [B,N1], hard visualization only
    aux_loss: Optional[torch.Tensor] = None    # differentiable soft load balance


@dataclass(frozen=True)
class VisionStreamState:
    """Detached streaming state for temporal slot carry-over and delta compute skip."""

    grid_lv1: Tuple[int, int]
    prev_frame: torch.Tensor
    prev_h1: torch.Tensor
    prev_packet: VisionPacket
    slot_queries: Optional[torch.Tensor] = None
    slot_centers: Optional[torch.Tensor] = None
    skipped_windows: int = 0
    total_windows: int = 0


def make_2d_sincos_pos_embed(grid_h: int, grid_w: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Build deterministic 2D sin-cos positional embeddings [1, grid_h * grid_w, dim]."""
    if dim % 4 != 0:
        raise ValueError("dim must be divisible by 4 for 2D sin-cos embeddings")
    half = dim // 2
    quarter = dim // 4
    ys = torch.arange(grid_h, device=device, dtype=torch.float32) / max(grid_h, 1)
    xs = torch.arange(grid_w, device=device, dtype=torch.float32) / max(grid_w, 1)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    omega = torch.exp(torch.arange(quarter, device=device, dtype=torch.float32) * (-math.log(10000.0) / quarter))
    out_y = gy.reshape(-1, 1) * omega.view(1, -1) * 2.0 * math.pi
    out_x = gx.reshape(-1, 1) * omega.view(1, -1) * 2.0 * math.pi
    emb = torch.cat([out_y.sin(), out_y.cos(), out_x.sin(), out_x.cos()], dim=-1)
    return emb.unsqueeze(0).to(dtype=dtype)


def make_grid_coords(grid_h: int, grid_w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Cell-center normalized (u, v) coordinates in [0, 1], shape [1, grid_h * grid_w, 2]."""
    ys = (torch.arange(grid_h, device=device, dtype=torch.float32) + 0.5) / grid_h
    xs = (torch.arange(grid_w, device=device, dtype=torch.float32) + 0.5) / grid_w
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
    return coords.unsqueeze(0).to(dtype=dtype)


class PatchEmbed3D(nn.Module):
    """Conv3d patchifier shared by images (T=1) and future video clips (T>1)."""

    def __init__(self, in_chans: int, dim: int, patch_size: int = 16, t_patch: int = 1):
        super().__init__()
        self.patch_size = patch_size
        self.t_patch = t_patch
        self.proj = nn.Conv3d(
            in_chans,
            dim,
            kernel_size=(t_patch, patch_size, patch_size),
            stride=(t_patch, patch_size, patch_size),
            bias=True,
        )
        self.norm = RMSNorm(dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int, int]]:
        if x.ndim == 4:
            x = x.unsqueeze(2).expand(-1,-1,self.t_patch,-1,-1)
        if x.ndim != 5:
            raise ValueError(f"Expected 4D or 5D image/video tensor, got shape {tuple(x.shape)}")
        feat = self.proj(x)  # [B, D, T', H', W']
        B, D, Tp, Hp, Wp = feat.shape
        tokens = feat.permute(0, 2, 3, 4, 1).reshape(B, Tp * Hp * Wp, D)
        return self.norm(tokens), (Tp, Hp, Wp)


class BidirectionalAttnBlock(nn.Module):
    """Bidirectional multi-head self-attention + SwiGLU with optional elem output gate."""

    def __init__(self, dim: int, n_heads: int, ffn_mult: float = 2.667, gate_mode: str = "elem"):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.gate_mode = gate_mode

        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.gate_proj = nn.Linear(dim, dim, bias=True) if gate_mode == "elem" else None
        if self.gate_proj is not None:
            nn.init.zeros_(self.gate_proj.weight)
            nn.init.constant_(self.gate_proj.bias, 2.0)  # sigmoid(2.0) ~ 0.88 open

        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, hidden_mult=ffn_mult)

    def forward(self, x: torch.Tensor, valid: Optional[torch.Tensor] = None,
                *, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)

        if valid is not None and not bool(valid.all()):
            # SDPA bool mask: True = allowed to attend. Prevent all-False rows from producing NaN.
            key_ok = valid[:, None, None, :]  # [B, 1, 1, N]
            query_ok = valid[:, None, :, None]
            eye = torch.eye(N, device=x.device, dtype=torch.bool).view(1, 1, N, N)
            valid_attn_mask = torch.where(query_ok, key_ok, eye)
            attn_mask = valid_attn_mask if attn_mask is None else attn_mask & valid_attn_mask

        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        y = y.transpose(1, 2).contiguous().view(B, N, D)
        if self.gate_proj is not None:
            y = y * torch.sigmoid(self.gate_proj(h))
        x = x + self.out_proj(y)
        x = x + self.ffn(self.norm2(x))
        if valid is not None:
            x = x * valid.unsqueeze(-1).to(x.dtype)
        return x


class WindowVisionStage(nn.Module):
    """Local window attention, optionally shifted with non-wrapping Swin masks."""

    def __init__(self, dim: int, n_heads: int, window_size: int = 4, ffn_mult: float = 2.667,
                 gate_mode: str = "elem", shift_size: int = 0, allow_partial_windows: bool = False):
        super().__init__()
        if type(window_size) is not int or window_size < 1 or type(shift_size) is not int or not 0 <= shift_size < window_size:
            raise ValueError("require positive window_size and 0 <= shift_size < window_size")
        self.allow_partial_windows = allow_partial_windows
        self.window_size = window_size
        self.shift_size = shift_size
        self.block = BidirectionalAttnBlock(dim, n_heads, ffn_mult=ffn_mult, gate_mode=gate_mode)

    def forward(self, x: torch.Tensor, grid_hw: Tuple[int, int]) -> torch.Tensor:
        B, N, D = x.shape
        H, W = grid_hw
        ws = self.window_size
        if self.allow_partial_windows and (H % ws or W % ws):
            return self.forward_partial(x, grid_hw)
        if H * W != N or H % ws != 0 or W % ws != 0:
            raise ValueError(f"Grid ({H}, {W}) incompatible with N={N} and window_size={ws}")
        shift = self.shift_size if H >= ws and W >= ws else 0
        mask = None
        if shift:
            x = torch.roll(x.reshape(B, H, W, D), (-shift, -shift), dims=(1, 2)).reshape(B, N, D)
            # Region labels live in shifted-window coordinates. Distinct wrapped
            # edge strips cannot attend, while interior old seams can mix.
            labels = torch.zeros((1, H, W, 1), device=x.device, dtype=torch.long)
            label = 0
            for hs in (slice(0, -ws), slice(-ws, -shift), slice(-shift, None)):
                for xs in (slice(0, -ws), slice(-ws, -shift), slice(-shift, None)):
                    labels[:, hs, xs] = label; label += 1
            regions = labels.view(1, H // ws, ws, W // ws, ws, 1).permute(0, 1, 3, 2, 4, 5).reshape(-1, ws * ws)
            allowed = regions[:, :, None] == regions[:, None, :]
            mask = allowed[None, :, None].expand(B, -1, -1, -1, -1).reshape(-1, 1, ws * ws, ws * ws)
        x_win = x.view(B, H // ws, ws, W // ws, ws, D).permute(0, 1, 3, 2, 4, 5).reshape(-1, ws * ws, D)
        y_win = self.block(x_win, attn_mask=mask) if shift else self.block(x_win)
        y = y_win.view(B, H // ws, W // ws, ws, ws, D).permute(0, 1, 3, 2, 4, 5).reshape(B, N, D)
        if shift: y = torch.roll(y.reshape(B, H, W, D), (shift, shift), dims=(1, 2)).reshape(B, N, D)
        return y

    def forward_partial(self, x: torch.Tensor, grid_hw: Tuple[int, int],
                        valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Static masked padding, with no device-to-host condition or compaction."""
        B, N, D = x.shape
        H, W = grid_hw
        ws = self.window_size
        if H * W != N or self.shift_size:
            raise ValueError("partial windows require matching nonshifted grid")
        if valid is None and H % ws == 0 and W % ws == 0:
            return self.forward(x, grid_hw)  # Preserve original divisible math bit-for-bit.
        if valid is not None and (valid.shape != (B, N) or valid.dtype != torch.bool or valid.device != x.device):
            raise ValueError("valid must be bool [B,N] on x device")
        ph, pw = (-H) % ws, (-W) % ws
        mask = torch.ones((B, H, W), dtype=torch.bool, device=x.device) if valid is None else valid.reshape(B, H, W)
        x = torch.where(mask[..., None], x.reshape(B, H, W, D), 0.)
        x = F.pad(x, (0, 0, 0, pw, 0, ph))
        mask = F.pad(mask, (0, pw, 0, ph), value=False)
        gh, gw = (H + ph) // ws, (W + pw) // ws
        xw = x.reshape(B, gh, ws, gw, ws, D).permute(0, 1, 3, 2, 4, 5).reshape(-1, ws * ws, D)
        mw = mask.reshape(B, gh, ws, gw, ws).permute(0, 1, 3, 2, 4).reshape(-1, ws * ws)
        eye = torch.eye(ws * ws, dtype=torch.bool, device=x.device)[None, None]
        allowed = torch.where(mw[:, None, :, None], mw[:, None, None, :], eye)
        y = self.block(xw, attn_mask=allowed)
        y = torch.where(mw[..., None], y, 0.)
        return y.reshape(B, gh, gw, ws, ws, D).permute(0, 1, 3, 2, 4, 5).reshape(B, H + ph, W + pw, D)[:, :H, :W].reshape(B, N, D)

    def forward_masked(
        self,
        x: torch.Tensor,
        grid_hw: Tuple[int, int],
        prev_h: torch.Tensor,
        active_win_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute window attention only on active windows; reuse prev_h on static windows."""
        if self.shift_size != 0:
            raise ValueError("forward_masked requires shift_size=0")
        B, N, D = x.shape
        H, W = grid_hw
        ws = self.window_size
        if H * W != N or H % ws != 0 or W % ws != 0:
            raise ValueError(f"Grid ({H}, {W}) incompatible with N={N} and window_size={ws}")
        gh, gw = H // ws, W // ws
        if prev_h.shape != x.shape or prev_h.device != x.device:
            raise ValueError("prev_h must match x shape and device")
        if active_win_mask.shape != (B, gh, gw) or active_win_mask.dtype != torch.bool or active_win_mask.device != x.device:
            raise ValueError("active_win_mask must be bool [B, H//ws, W//ws] on x device")
        if bool(active_win_mask.all()):
            return self.forward(x, grid_hw)
        if not bool(active_win_mask.any()):
            return prev_h.to(dtype=x.dtype)
        x_win = x.view(B, gh, ws, gw, ws, D).permute(0, 1, 3, 2, 4, 5).reshape(B * gh * gw, ws * ws, D)
        prev_win = prev_h.to(dtype=x.dtype).view(B, gh, ws, gw, ws, D).permute(0, 1, 3, 2, 4, 5).reshape(B * gh * gw, ws * ws, D)
        flat_mask = active_win_mask.reshape(-1)
        out_win = prev_win.clone()
        out_win[flat_mask] = self.block(x_win[flat_mask])
        return out_win.view(B, gh, gw, ws, ws, D).permute(0, 1, 3, 2, 4, 5).reshape(B, N, D)


class FixedQueryResampler(nn.Module):
    """Fixed-K cross-attention resampler preserving normalized 2D slot coordinates."""

    def __init__(self, in_dim: int, out_dim: int, num_slots: int, n_heads: int):
        super().__init__()
        self.num_slots = num_slots
        self.out_dim = out_dim
        self.n_heads = n_heads
        self.head_dim = out_dim // n_heads

        self.in_proj = nn.Linear(in_dim, out_dim, bias=False)
        self.in_norm = RMSNorm(out_dim)
        self.coord_proj = nn.Linear(2, out_dim, bias=True)
        self.queries = nn.Parameter(torch.randn(1, num_slots, out_dim) * 0.02)
        self.q_norm = RMSNorm(out_dim)
        self.k_proj = nn.Linear(out_dim, out_dim, bias=False)
        self.v_proj = nn.Linear(out_dim, out_dim, bias=False)
        self.out_proj = nn.Linear(out_dim, out_dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        coords: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, N, _ = x.shape
        kv_in = self.in_norm(self.in_proj(x) + self.coord_proj(coords.to(x.dtype)))
        q = self.q_norm(self.queries.expand(B, -1, -1))
        k = self.k_proj(kv_in)
        v = self.v_proj(kv_in)

        qh = q.view(B, self.num_slots, self.n_heads, self.head_dim).transpose(1, 2)
        kh = k.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        vh = v.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(qh.float(), kh.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        if valid is not None and not bool(valid.all()):
            scores = scores.masked_fill(~valid[:, None, None, :], -1e9)
        attn_heads = F.softmax(scores, dim=-1)  # [B, H, K, N]
        y = torch.matmul(attn_heads.to(vh.dtype), vh)
        y = y.transpose(1, 2).contiguous().view(B, self.num_slots, self.out_dim)
        out = q + self.out_proj(y)

        # Head-averaged attention weights for interpretable normalized 2D slot coordinates
        attn_mean = attn_heads.mean(dim=1)  # [B, K, N], rows sum to 1.0
        slot_coords = torch.matmul(attn_mean, coords.float()).to(x.dtype)  # [B, K, 2]
        return out, slot_coords, attn_mean


class DynamicHiTGrouper(nn.Module):
    """Two tensor-only spatial/content clustering updates over Lv1 patches.

    Assignment columns sum to one over K; group means/centroids normalize by
    each group's soft mass. Spatial bias favors locality, not hard connectivity.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_slots: int,
        temperature: float = 1.0,
        spatial_scale: float = 16.0,
        spatial_decay: float = 1.0,
        bg_sink: bool = False,
        dc_residual: bool = False,
    ):
        super().__init__()
        if type(num_slots) is not int or num_slots < 1 or isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("positive num_slots and finite positive temperature required")
        if isinstance(spatial_scale, bool) or not isinstance(spatial_scale, (int, float)) or not math.isfinite(spatial_scale) or spatial_scale < 0:
            raise ValueError("non-negative finite spatial_scale required")
        if isinstance(spatial_decay, bool) or not isinstance(spatial_decay, (int, float)) or not math.isfinite(spatial_decay) or not (0.0 <= spatial_decay <= 1.0):
            raise ValueError("spatial_decay must be finite in [0, 1]")
        if type(bg_sink) is not bool or type(dc_residual) is not bool:
            raise ValueError("bg_sink and dc_residual must be bool")
        if bg_sink and dc_residual:
            raise ValueError("bg_sink and dc_residual are mutually exclusive")
        if (bg_sink or dc_residual) and num_slots < 2:
            raise ValueError("bg_sink and dc_residual require at least two slots")
        self.bg_sink = bg_sink
        self.dc_residual = dc_residual
        self.num_slots = num_slots
        self.temperature = float(temperature)
        self.spatial_decay = float(spatial_decay)
        key_dim = min(64, in_dim)
        self.in_norm = RMSNorm(in_dim)
        self.key_proj = nn.Linear(in_dim, key_dim, bias=False)
        self.value_proj = nn.Linear(in_dim, out_dim, bias=False)
        active_slots = num_slots - 1 if dc_residual else num_slots
        self.slot_queries = nn.Parameter(torch.randn(active_slots, key_dim) * 0.02)
        self.log_content_scale = nn.Parameter(torch.tensor(4.0))
        sp_init = math.log(math.expm1(max(float(spatial_scale), 1e-4))) if spatial_scale < 20.0 else float(spatial_scale)
        self.log_spatial_scale = nn.Parameter(torch.tensor(sp_init))
        rows = math.isqrt(active_slots)
        while active_slots % rows: rows -= 1
        cols = active_slots // rows
        self.register_buffer("anchors", make_grid_coords(rows, cols, torch.device('cpu'), torch.float32)[0])

    def _forward_dc_residual(
        self,
        h1: torch.Tensor,
        coords1: torch.Tensor,
        *,
        prev_queries: Optional[torch.Tensor] = None,
        prev_centers: Optional[torch.Tensor] = None,
        carry_alpha: float = 0.0,
        query_bias: Optional[torch.Tensor] = None,
        query_strength: float = 0.0,
        return_state: bool = False,
    ):
        """Slot 0 = global DC mean; slots 1..K-1 = dynamic detail clusters over residuals."""
        with torch.autocast(device_type=h1.device.type, enabled=False):
            features = self.in_norm(h1).float()
            B, N, _ = features.shape
            F_slots = self.num_slots - 1
            feat_resid = features - features.mean(dim=1, keepdim=True)
            keys_resid = F.normalize(F.linear(feat_resid, self.key_proj.weight.float()), dim=-1, eps=1e-6)
            values_full = F.linear(features, self.value_proj.weight.float())
            dc_slot = values_full.mean(dim=1, keepdim=True)
            values_resid = values_full - dc_slot

            coords = coords1.float()
            anchors = self.anchors.float()[None].expand(B, -1, -1)
            spatial_scale = F.softplus(self.log_spatial_scale.float()).clamp(0.0, 64.0)
            content_scale = F.softplus(self.log_content_scale.float()).clamp(0.1, 32.0)
            prototypes_fg = F.normalize(self.slot_queries.float(), dim=-1, eps=1e-6)[None]
            has_qbias = query_bias is not None and query_strength > 0.0
            rel_bias = (query_strength * query_bias.float().unsqueeze(1)) if has_qbias else None
            patch_w = (
                torch.exp((query_strength * query_bias.float()).clamp(-4.0, 4.0)).unsqueeze(1)
                if has_qbias
                else None
            )
            if prev_queries is not None and prev_centers is not None and carry_alpha > 0.0:
                centers_fg = carry_alpha * prev_centers.float() + (1.0 - carry_alpha) * anchors
                distance = (centers_fg[:, :, None] - coords[:, None]).square().sum(-1)
                seed_logits = -spatial_scale * distance if rel_bias is None else -spatial_scale * distance + rel_bias
                seed_w = torch.softmax(seed_logits, dim=-1)
                if has_qbias:
                    centers_fg = seed_w @ coords
                seeds_fg = seed_w @ keys_resid
                queries_fg = F.normalize(
                    carry_alpha * prev_queries.float() + (1.0 - carry_alpha) * seeds_fg + 0.1 * prototypes_fg,
                    dim=-1,
                    eps=1e-6,
                )
            else:
                centers_fg = anchors
                distance = (centers_fg[:, :, None] - coords[:, None]).square().sum(-1)
                seed_logits = -spatial_scale * distance if rel_bias is None else -spatial_scale * distance + rel_bias
                seed_w = torch.softmax(seed_logits, dim=-1)
                if has_qbias:
                    centers_fg = seed_w @ coords
                seeds_fg = seed_w @ keys_resid
                queries_fg = F.normalize(seeds_fg + 0.1 * prototypes_fg, dim=-1, eps=1e-6)
            temperature = min(max(self.temperature, torch.finfo(torch.float32).tiny), torch.finfo(torch.float32).max)

            for iteration in range(2):
                step_spatial = spatial_scale * (self.spatial_decay ** iteration)
                distance = (centers_fg[:, :, None] - coords[:, None]).square().sum(-1)
                scores_fg = content_scale * (queries_fg @ keys_resid.transpose(1, 2)) - step_spatial * distance
                assign_fg = torch.softmax((scores_fg - scores_fg.amax(dim=1, keepdim=True)) / temperature, dim=1)
                weighted_fg = assign_fg if patch_w is None else assign_fg * patch_w
                mass_fg = weighted_fg.sum(-1, keepdim=True)
                means_fg = weighted_fg / mass_fg.clamp_min(1e-6)
                centers_fg = means_fg @ coords
                if iteration == 0:
                    queries_fg = F.normalize(means_fg @ keys_resid + 0.1 * prototypes_fg, dim=-1, eps=1e-6)

            groups_fg = means_fg @ values_resid
            groups = torch.cat([dc_slot, groups_fg], dim=1)
            centers = torch.cat([coords.mean(dim=1, keepdim=True), centers_fg], dim=1)
            # Column-sum = 1: half weight on slot 0 (global DC), half on detail residual slots.
            assign_dc = torch.full((B, 1, N), 0.5, device=h1.device, dtype=assign_fg.dtype)
            assignment = torch.cat([assign_dc, 0.5 * assign_fg], dim=1)
            group_ids = 1 + assign_fg.argmax(dim=1)
            usage_fg = mass_fg.squeeze(-1) / N
            balance_loss = (usage_fg * F_slots - 1.0).square().mean()
            if return_state:
                next_q = F.normalize(means_fg @ keys_resid, dim=-1, eps=1e-6).detach()
                next_c = centers_fg.detach()
                return groups.to(h1.dtype), centers.to(h1.dtype), assignment, group_ids, balance_loss, next_q, next_c
        return groups.to(h1.dtype), centers.to(h1.dtype), assignment, group_ids, balance_loss

    def forward_with_state(
        self,
        h1: torch.Tensor,
        coords1: torch.Tensor,
        *,
        prev_queries: Optional[torch.Tensor] = None,
        prev_centers: Optional[torch.Tensor] = None,
        carry_alpha: float = 0.8,
    ):
        """Run dynamic grouping with optional temporal carry-over state from t-1."""
        if h1.ndim != 3 or h1.size(0) < 1 or h1.size(1) < 1 or not h1.is_floating_point():
            raise ValueError("grouper requires floating [B,N1,D1]")
        if coords1.shape != (h1.size(0), h1.size(1), 2) or coords1.device != h1.device or not coords1.is_floating_point():
            raise ValueError("normalized floating coords1 must match [B,N1,2] and device")
        if isinstance(carry_alpha, bool) or not isinstance(carry_alpha, (int, float)) or not math.isfinite(carry_alpha) or not (0.0 <= carry_alpha <= 1.0):
            raise ValueError("carry_alpha must be finite in [0, 1]")
        if (prev_queries is None) != (prev_centers is None):
            raise ValueError("prev_queries and prev_centers must both be provided or both be None")
        active_slots = self.num_slots - 1 if self.dc_residual else self.num_slots
        if prev_queries is not None:
            expected_q = (h1.size(0), active_slots, self.slot_queries.size(1))
            expected_c = (h1.size(0), active_slots, 2)
            if prev_queries.shape != expected_q or prev_queries.device != h1.device or not prev_queries.is_floating_point():
                raise ValueError(f"prev_queries must match {expected_q} on h1 device")
            if prev_centers.shape != expected_c or prev_centers.device != h1.device or not prev_centers.is_floating_point():
                raise ValueError(f"prev_centers must match {expected_c} on h1 device")
        if self.dc_residual:
            return self._forward_dc_residual(
                h1, coords1, prev_queries=prev_queries, prev_centers=prev_centers,
                carry_alpha=float(carry_alpha), return_state=True,
            )
        groups, centers, assignment, group_ids, balance_loss = self.forward(h1, coords1)
        with torch.autocast(device_type=h1.device.type, enabled=False):
            features = self.in_norm(h1).float()
            keys = F.normalize(F.linear(features, self.key_proj.weight.float()), dim=-1, eps=1e-6)
            means = assignment / assignment.sum(-1, keepdim=True).clamp_min(1e-6)
            next_q = F.normalize(means @ keys, dim=-1, eps=1e-6).detach()
            next_c = centers.float().detach()
        return groups, centers, assignment, group_ids, balance_loss, next_q, next_c

    def forward(self, h1: torch.Tensor, coords1: torch.Tensor):
        if h1.ndim != 3 or h1.size(0) < 1 or h1.size(1) < 1 or not h1.is_floating_point():
            raise ValueError("grouper requires floating [B,N1,D1]")
        if coords1.shape != (h1.size(0), h1.size(1), 2) or coords1.device != h1.device or not coords1.is_floating_point():
            raise ValueError("normalized floating coords1 must match [B,N1,2] and device")
        if self.dc_residual:
            return self._forward_dc_residual(h1, coords1)
        with torch.autocast(device_type=h1.device.type, enabled=False):
            features = self.in_norm(h1).float()
            keys = F.normalize(F.linear(features, self.key_proj.weight.float()), dim=-1, eps=1e-6)
            values = F.linear(features, self.value_proj.weight.float())
            coords = coords1.float()
            centers = self.anchors.float()[None].expand(h1.size(0), -1, -1)
            spatial_scale = F.softplus(self.log_spatial_scale.float()).clamp(0.0, 64.)
            content_scale = F.softplus(self.log_content_scale.float()).clamp(.1, 32.)
            distance = (centers[:, :, None] - coords[:, None]).square().sum(-1)
            seeds = torch.softmax(-spatial_scale * distance, dim=-1) @ keys
            if self.bg_sink:
                seeds = torch.cat([seeds[:, :-1], keys.mean(dim=1, keepdim=True)], dim=1)
            prototypes = F.normalize(self.slot_queries.float(), dim=-1, eps=1e-6)[None]
            queries = F.normalize(seeds + .1 * prototypes, dim=-1, eps=1e-6)
            temperature = min(max(self.temperature, torch.finfo(torch.float32).tiny), torch.finfo(torch.float32).max)
            for iteration in range(2):
                step_spatial = spatial_scale * (self.spatial_decay ** iteration)
                distance = (centers[:, :, None] - coords[:, None]).square().sum(-1)
                spatial_penalty = step_spatial * distance
                if self.bg_sink:
                    spatial_penalty = torch.cat([spatial_penalty[:, :-1], torch.zeros_like(spatial_penalty[:, -1:])], dim=1)
                scores = content_scale * (queries @ keys.transpose(1, 2)) - spatial_penalty
                assignment = torch.softmax((scores - scores.amax(dim=1, keepdim=True)) / temperature, dim=1)
                mass = assignment.sum(-1, keepdim=True)
                means = assignment / mass.clamp_min(1e-6)
                centers = means @ coords
                if iteration == 0:
                    queries = F.normalize(means @ keys + .1 * prototypes, dim=-1, eps=1e-6)
            groups = means @ values
            usage = mass.squeeze(-1) / h1.size(1)
            if self.bg_sink:
                # All-patch denominator retained: equalize only foreground mass,
                # without imposing a fixed foreground/background share.
                foreground_mass = usage[:, :-1].sum(dim=1, keepdim=True)
                balance_loss = (usage[:, :-1] * (self.num_slots - 1) - foreground_mass).square().mean()
                balance_loss = balance_loss + F.relu(usage[:, -1] - .85).square().mean()
            else:
                balance_loss = (usage * self.num_slots - 1.).square().mean()
        return groups.to(h1.dtype), centers.to(h1.dtype), assignment, assignment.argmax(dim=1), balance_loss


def _roi_input(full_images, boxes, out_size):
    if not isinstance(full_images, torch.Tensor) or full_images.ndim != 4 or not full_images.is_floating_point() or any(n < 1 for n in full_images.shape):
        raise ValueError("full_images must be nonempty floating [B,C,H,W]")
    if type(out_size) is int:
        out_size = (out_size, out_size)
    if not isinstance(out_size, (tuple, list)) or len(out_size) != 2 or any(type(n) is not int or n < 1 for n in out_size):
        raise ValueError("out_size must be a positive int or (height,width)")
    dtype = torch.float64 if full_images.dtype == torch.float64 else torch.float32
    boxes = torch.as_tensor(boxes, device=full_images.device)
    if boxes.dtype == torch.bool or boxes.is_complex():
        raise ValueError("boxes must contain real coordinates")
    # Flat empty sequence is the unambiguous shared zero-ROI case.
    if boxes.ndim == 1 and boxes.numel() == 0:
        boxes = boxes.reshape(0, 4)
    if boxes.ndim == 2 and boxes.shape[-1] == 4:
        boxes = boxes.unsqueeze(0).expand(full_images.size(0), -1, -1)
    if boxes.ndim != 3 or boxes.size(0) != full_images.size(0) or boxes.size(-1) != 4:
        raise ValueError("boxes must be shared [M,4] or per-image [B,M,4]")
    boxes = boxes.to(dtype=dtype)
    if not bool(torch.isfinite(boxes).all()) or not bool(((boxes >= 0) & (boxes <= 1)).all()) or not bool((boxes[..., 2:] > boxes[..., :2]).all()):
        raise ValueError("boxes require finite 0<=x0<x1<=1 and 0<=y0<y1<=1")
    return boxes, tuple(out_size)


def _sample_rois(full_images, boxes, out_size):
    b, c = full_images.shape[:2]
    oh, ow = out_size
    if boxes.size(1) == 0:
        return full_images.new_empty((b, 0, c, oh, ow))
    # Pixel centers under align_corners=False; normalized boxes describe edges.
    dtype = boxes.dtype
    y = (torch.arange(oh, device=full_images.device, dtype=dtype) + .5) / oh
    x = (torch.arange(ow, device=full_images.device, dtype=dtype) + .5) / ow
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    uv = torch.stack([xx, yy], dim=-1)[None]
    source = full_images.to(dtype=dtype)
    crops = []
    # One original-frame batch per call avoids B*M copies of high-res images.
    for m in range(boxes.size(1)):
        box = boxes[:, m]
        grid = box[:, None, None, :2] + uv * (box[:, None, None, 2:] - box[:, None, None, :2])
        crop = F.grid_sample(source, grid * 2 - 1, mode='bilinear', padding_mode='border', align_corners=False)
        crops.append(crop.to(full_images.dtype))
    return torch.stack(crops, dim=1)


def crop_and_resize_rois(full_images, boxes, out_size):
    """Original-frame edge boxes -> differentiable [B,M,C,Hout,Wout] crops.

    Shared [M,4] and per-image [B,M,4] boxes are supported. CPU half/bfloat16
    sample in FP32 then cast back. No pixels from another batch row are read.
    """
    boxes, size = _roi_input(full_images, boxes, out_size)
    return _sample_rois(full_images, boxes, size)


def merge_vision_packets(packets: Sequence[VisionPacket]) -> VisionPacket:
    """Concatenate ordered views of one frame; attention remains view-local.

    view_id=-1 marks multiple views; incompatible source grids yield None
    attention weights. Keep the original list for per-view crop provenance.
    """
    packets = list(packets)
    if not packets:
        raise ValueError("at least one VisionPacket required")
    first = packets[0]
    if not isinstance(first, VisionPacket) or first.tokens.ndim != 3:
        raise ValueError("VisionPacket tokens must be [B,K,D]")
    b, _, d = first.tokens.shape
    for p in packets:
        if not isinstance(p, VisionPacket) or p.tokens.ndim != 3 or p.tokens.size(0) != b or p.tokens.size(2) != d or p.tokens.device != first.tokens.device or p.tokens.dtype != first.tokens.dtype:
            raise ValueError("packets require matching batch, embedding dimension, device and dtype")
        if p.valid.shape != p.tokens.shape[:2] or p.valid.dtype != torch.bool or p.valid.device != p.tokens.device or p.slot_coords.shape != (*p.tokens.shape[:2], 2) or p.slot_coords.device != p.tokens.device or p.slot_coords.dtype != first.slot_coords.dtype:
            raise ValueError("packet mask/coordinate shape, dtype or device mismatch")
        if (p.frame_id, p.source_id, p.capture_time, p.dt_policy) != (first.frame_id, first.source_id, first.capture_time, first.dt_policy):
            raise ValueError("packets must refer to the same frame, source, capture time and dt policy")
        if p.attn_weights is not None and (p.attn_weights.ndim != 3 or p.attn_weights.shape[:2] != p.tokens.shape[:2] or p.attn_weights.device != p.tokens.device):
            raise ValueError("attention must be [B,K,Nsource] on token device")
    if len(packets) == 1:
        return first
    attention = None
    if all(p.attn_weights is not None and p.attn_weights.size(2) == first.attn_weights.size(2) and p.attn_weights.dtype == first.attn_weights.dtype for p in packets):
        attention = torch.cat([p.attn_weights for p in packets], dim=1)
    return replace(first, tokens=torch.cat([p.tokens for p in packets], dim=1),
                   valid=torch.cat([p.valid for p in packets], dim=1),
                   slot_coords=torch.cat([p.slot_coords for p in packets], dim=1),
                   attn_weights=attention, view_id=-1, crop_box=(0., 0., 1., 1.),
                   available_at=max(p.available_at for p in packets))


def _morton_2d_key(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Interleave 8-bit quantized (u, v) in [0, 1] into a 16-bit Morton Z-order key."""
    x = (u.clamp(0.0, 1.0) * 255.0).round().to(torch.long)
    y = (v.clamp(0.0, 1.0) * 255.0).round().to(torch.long)
    code = torch.zeros_like(x)
    for bit in range(8):
        code = code | (((x >> bit) & 1) << (2 * bit)) | (((y >> bit) & 1) << (2 * bit + 1))
    return code


def order_vision_packet(
    packet: VisionPacket,
    mode: str = "row_major",
    *,
    keep_first: bool = True,
    row_bins: int = 16,
) -> VisionPacket:
    """Sort VisionPacket slots into a consistent 2D spatial order for causal LMs (0 params).

    When keep_first=True (default for DC-residual packets), slot 0 (global DC mean) stays
    at index 0 while detail slots 1..K-1 are ordered spatially. Invalid slots sort last.
    """
    if mode not in ("none", "row_major", "morton"):
        raise ValueError(f"Unsupported slot order mode: {mode}")
    if type(keep_first) is not bool:
        raise ValueError("keep_first must be bool")
    if type(row_bins) is not int or row_bins < 1:
        raise ValueError("row_bins must be a positive integer")
    if mode == "none":
        return packet
    B, K, D = packet.tokens.shape
    start = 1 if (keep_first and K > 1) else 0
    if K - start <= 1:
        return packet

    coords = packet.slot_coords[:, start:].float()
    valid_sub = packet.valid[:, start:]
    u = coords[..., 0].clamp(0.0, 1.0)
    v = coords[..., 1].clamp(0.0, 1.0)
    if mode == "row_major":
        y_bin = (v * row_bins).floor().clamp(0, row_bins - 1)
        spatial_key = y_bin + u * 0.9999
    else:
        spatial_key = _morton_2d_key(u, v).float()
    invalid_offset = (~valid_sub).float() * 1e9
    sub_order = torch.argsort(spatial_key + invalid_offset, dim=1, stable=True) + start
    if start == 1:
        first_idx = torch.zeros((B, 1), device=packet.tokens.device, dtype=torch.long)
        perm = torch.cat([first_idx, sub_order], dim=1)
    else:
        perm = sub_order

    tokens = torch.gather(packet.tokens, 1, perm.unsqueeze(-1).expand(-1, -1, D))
    valid = torch.gather(packet.valid, 1, perm)
    slot_coords = torch.gather(packet.slot_coords, 1, perm.unsqueeze(-1).expand(-1, -1, 2))
    attn = None
    if packet.attn_weights is not None:
        attn = torch.gather(
            packet.attn_weights,
            1,
            perm.unsqueeze(-1).expand(-1, -1, packet.attn_weights.size(2)),
        )
    return replace(packet, tokens=tokens, valid=valid, slot_coords=slot_coords, attn_weights=attn)


class VisionHiTEncoder(StreamingGraphMixin,nn.Module):
    """HiT v0.1 fixed-budget encoder: 256x256 RGB -> VisionPacket(K=32, d=1024)."""

    def __init__(self, cfg: VisionHiTConfig):
        super().__init__()
        self.cfg = cfg
        self.patch_embed = PatchEmbed3D(cfg.in_chans, cfg.d_lv1, cfg.patch_size, cfg.t_patch)
        self.lv1_stage = WindowVisionStage(cfg.d_lv1, cfg.heads_lv1, cfg.window_size, cfg.ffn_mult, cfg.gate_mode)
        down_in_dim = cfg.d_lv1 * (4 if cfg.encoder_downsample == "pixelunshuffle" else 1)
        self.lv1_to_lv2 = nn.Sequential(RMSNorm(down_in_dim), nn.Linear(down_in_dim, cfg.d_lv2, bias=False))
        self.lv2_stage = WindowVisionStage(cfg.d_lv2, cfg.heads_lv2, cfg.window_size, cfg.ffn_mult, cfg.gate_mode, allow_partial_windows=cfg.allow_partial_windows)
        self.resampler = (FixedQueryResampler(cfg.d_lv2, cfg.d_lv3, cfg.num_slots, cfg.heads_lv3)
                          if cfg.grouping_mode == "fixed" else None)
        self.grouper = (
            DynamicHiTGrouper(
                cfg.d_lv1,
                cfg.d_lv3,
                cfg.num_slots,
                cfg.grouping_temperature,
                cfg.grouping_spatial_scale,
                cfg.grouping_spatial_decay,
                cfg.grouping_bg_sink,
                cfg.grouping_dc_residual,
            )
            if cfg.grouping_mode == "dynamic_merge"
            else None
        )
        self.lv3_block = BidirectionalAttnBlock(cfg.d_lv3, cfg.heads_lv3, cfg.ffn_mult, cfg.gate_mode)
        self.lv3_registers = (
            nn.Parameter(torch.randn(1, cfg.n_registers, cfg.d_lv3) * 0.02)
            if cfg.n_registers > 0
            else None
        )
        self.out_norm = RMSNorm(cfg.d_lv3)

    def _downsample_lv1(self, h1: torch.Tensor, Hp: int, Wp: int) -> Tuple[torch.Tensor, int, int]:
        B = h1.size(0)
        H2, W2 = Hp // 2, Wp // 2
        if self.cfg.encoder_downsample == "pixelunshuffle":
            h1_2d = h1.view(B, H2, 2, W2, 2, self.cfg.d_lv1).permute(0, 1, 3, 2, 4, 5)
            h2 = self.lv1_to_lv2(h1_2d.reshape(B, H2 * W2, 4 * self.cfg.d_lv1))
        else:
            h1_2d = h1.view(B, H2, 2, W2, 2, self.cfg.d_lv1).mean(dim=(2, 4))
            h2 = self.lv1_to_lv2(h1_2d.reshape(B, H2 * W2, self.cfg.d_lv1))
        return h2, H2, W2

    def _group_lv1(self, h1: torch.Tensor, Hp: int, Wp: int):
        coords = make_grid_coords(Hp, Wp, h1.device, h1.dtype).expand(h1.size(0), -1, -1)
        slots, slot_coords, assignment, group_ids, aux = self.grouper(h1, coords)
        # Preserve coarse decoder's [K,N2] row-normalized unpool contract using
        # pooled memberships only, never raw Lv1 features through this map.
        coarse = assignment.view(h1.size(0), self.cfg.num_slots, Hp // 2, 2, Wp // 2, 2).mean(dim=(3, 5))
        coarse = coarse.reshape(h1.size(0), self.cfg.num_slots, -1)
        coarse = coarse / coarse.sum(-1, keepdim=True).clamp_min(1e-6)
        weights = assignment / assignment.sum(-1, keepdim=True).clamp_min(1e-6)
        return slots, slot_coords, weights, assignment, group_ids, aux, coarse

    def forward(
        self,
        images: torch.Tensor,
        *,
        frame_id: int = 0,
        capture_time: float = 0.0,
        available_at: float = 0.0,
        source_id: str = "screen",
    ) -> VisionPacket:
        tokens, (Tp, Hp, Wp) = self.patch_embed(images)
        if Tp != 1:
            raise ValueError(f"HiT v0.1 expects T'=1 single-frame images, got T'={Tp}")
        B = tokens.size(0)
        pos1 = make_2d_sincos_pos_embed(Hp, Wp, self.cfg.d_lv1, tokens.device, tokens.dtype)
        h1 = self.lv1_stage(tokens + pos1, (Hp, Wp))

        if self.grouper is None:
            # Fixed route retains its exact original downsampling/attention math.
            h2, H2, W2 = self._downsample_lv1(h1, Hp, Wp)
            pos2 = make_2d_sincos_pos_embed(H2, W2, self.cfg.d_lv2, h2.device, h2.dtype)
            h2 = self.lv2_stage(h2 + pos2, (H2, W2))
            coords2 = make_grid_coords(H2, W2, h2.device, h2.dtype).expand(B, -1, -1)
            slots, slot_coords, attn_weights = self.resampler(h2, coords2)
        else:
            slots, slot_coords, attn_weights, _, _, _, _ = self._group_lv1(h1, Hp, Wp)

        if self.lv3_registers is not None:
            regs = self.lv3_registers.expand(B, -1, -1).to(slots.dtype)
            lv3_in = torch.cat([regs, slots], dim=1)
            lv3_out = self.lv3_block(lv3_in)[:, self.cfg.n_registers :]
        else:
            lv3_out = self.lv3_block(slots)

        out_tokens = self.out_norm(lv3_out)
        valid = torch.ones((B, self.cfg.num_slots), device=out_tokens.device, dtype=torch.bool)
        return VisionPacket(
            tokens=out_tokens,
            valid=valid,
            slot_coords=slot_coords,
            attn_weights=attn_weights,
            frame_id=frame_id,
            capture_time=capture_time,
            available_at=available_at,
            source_id=source_id,
        )

    def encode_with_rois(self, full_images, roi_boxes=None, *, max_rois: int = 4,
                         frame_id=0, capture_time=0.0, available_at=0.0,
                         source_id="screen") -> List[VisionPacket]:
        """Global view plus original-frame crops, with full-frame slot coordinates.

        Shared ROI metadata is a tuple; distinct per-row boxes use [B,4] Tensor
        metadata. Caller controls ROI selection/budget; no automatic detector.
        """
        if type(max_rois) is not int or max_rois < 0:
            raise ValueError("max_rois must be a non-negative integer")
        boxes, size = _roi_input(full_images, [] if roi_boxes is None else roi_boxes, self.cfg.img_hw)
        if boxes.size(1) > max_rois:
            raise ValueError("ROI count exceeds max_rois")
        if full_images.size(1) != self.cfg.in_chans:
            raise ValueError("full_images channels must match encoder config")
        global_images = full_images
        if full_images.shape[-2:] != size:
            global_images = F.interpolate(full_images, size=size, mode='bilinear', align_corners=False)
        metadata = dict(frame_id=frame_id, capture_time=capture_time, available_at=available_at, source_id=source_id)
        num_rois = boxes.size(1)
        if num_rois == 0:
            return [self(global_images, **metadata)]
        crops = _sample_rois(full_images, boxes, size)
        B = full_images.size(0)
        # Batch global + ROI views into one encoder pass to avoid M+1 small GPU launches
        # while keeping _sample_rois memory-light (no B*M copies of original high-res frames).
        all_views = torch.cat(
            [global_images.unsqueeze(0), crops.transpose(0, 1)], dim=0
        ).reshape((num_rois + 1) * B, self.cfg.in_chans, size[0], size[1])
        batched = self(all_views, **metadata)

        def _slice_view(idx: int) -> VisionPacket:
            s, e = idx * B, (idx + 1) * B
            return replace(
                batched,
                tokens=batched.tokens[s:e],
                valid=batched.valid[s:e],
                slot_coords=batched.slot_coords[s:e],
                attn_weights=None if batched.attn_weights is None else batched.attn_weights[s:e],
            )

        packets = [_slice_view(0)]
        for m in range(num_rois):
            local = _slice_view(m + 1)
            box = boxes[:, m]
            mapped = box[:, None, :2] + local.slot_coords.to(box.dtype) * (box[:, None, 2:] - box[:, None, :2])
            shared = bool((box == box[:1]).all())
            crop_meta = tuple(box[0].detach().cpu().tolist()) if shared else box.detach().clone()
            packets.append(replace(local, view_id=m+1, crop_box=crop_meta, slot_coords=mapped.to(local.slot_coords.dtype)))
        return packets


    def encode_with_cache(
        self,
        images: torch.Tensor,
        *,
        time_emb: Optional[torch.Tensor] = None,
        frame_id: int = 0,
        capture_time: float = 0.0,
        available_at: float = 0.0,
        source_id: str = "screen",
    ) -> Tuple[VisionPacket, VisionHierarchyCache]:
        """Encode image and return spatial skip cache for U-Net decoding / Flow Matching."""
        tokens, (Tp, Hp, Wp) = self.patch_embed(images)
        if Tp != 1:
            raise ValueError(f"HiT v0.1 expects T'=1 single-frame images, got T'={Tp}")
        B = tokens.size(0)
        pos1 = make_2d_sincos_pos_embed(Hp, Wp, self.cfg.d_lv1, tokens.device, tokens.dtype)
        t_in = tokens + pos1
        if time_emb is not None:
            t_in = t_in + time_emb[:, None, :].to(t_in.dtype)
        h1 = self.lv1_stage(t_in, (Hp, Wp))

        H2, W2 = Hp // 2, Wp // 2
        lv2_compatible = H2 % self.cfg.window_size == 0 and W2 % self.cfg.window_size == 0
        if not lv2_compatible and not self.cfg.allow_partial_windows and (self.grouper is None or self.cfg.with_decoder):
            raise ValueError("fixed grouping or decoder requires window-compatible Lv2 cache")
        h2 = None
        if lv2_compatible or self.cfg.allow_partial_windows:
            # Preserve existing square/compatible cache math and parameter shapes.
            h2, H2, W2 = self._downsample_lv1(h1, Hp, Wp)
            pos2 = make_2d_sincos_pos_embed(H2, W2, self.cfg.d_lv2, h2.device, h2.dtype)
            h2 = self.lv2_stage(h2 + pos2, (H2, W2))

        assignment = group_ids = aux_loss = None
        if self.grouper is None:
            coords2 = make_grid_coords(H2, W2, h2.device, h2.dtype).expand(B, -1, -1)
            slots, slot_coords, attn_weights = self.resampler(h2, coords2)
            coarse_weights = attn_weights
        else:
            slots, slot_coords, attn_weights, assignment, group_ids, aux_loss, coarse_weights = self._group_lv1(h1, Hp, Wp)

        if self.lv3_registers is not None:
            regs = self.lv3_registers.expand(B, -1, -1).to(slots.dtype)
            lv3_out = self.lv3_block(torch.cat([regs, slots], dim=1))[:, self.cfg.n_registers :]
        else:
            lv3_out = self.lv3_block(slots)

        out_tokens = self.out_norm(lv3_out)
        valid = torch.ones((B, self.cfg.num_slots), device=out_tokens.device, dtype=torch.bool)
        pkt = VisionPacket(
            tokens=out_tokens,
            valid=valid,
            slot_coords=slot_coords,
            attn_weights=attn_weights,
            frame_id=frame_id,
            capture_time=capture_time,
            available_at=available_at,
            source_id=source_id,
        )
        cache = VisionHierarchyCache(
            grid_lv1=(Hp, Wp),
            grid_lv2=(H2, W2),
            h1=h1,
            h2=h2,
            attn_weights=coarse_weights,
            lv1_assign=assignment,
            group_ids=group_ids,
            aux_loss=aux_loss,
        )
        return pkt, cache

    def _stream_frame_tensors(self,frame,prev_h1,prev_queries,prev_centers,active_win_mask,carry_alpha):
        B=frame.size(0);H,W=frame.shape[-2:]
        Hp,Wp=H//self.cfg.patch_size,W//self.cfg.patch_size
        tokens,(Tp,_,_)=self.patch_embed(frame)
        if Tp!=1:raise ValueError(f"encode_stream_step expects T'=1, got T'={Tp}")
        pos1=make_2d_sincos_pos_embed(Hp,Wp,self.cfg.d_lv1,tokens.device,tokens.dtype)
        t_in=tokens+pos1
        if active_win_mask is not None:
            h1=self.lv1_stage.forward_masked(t_in,(Hp,Wp),prev_h1,active_win_mask)
        else:h1=self.lv1_stage(t_in,(Hp,Wp))
        next_q=next_c=None
        if self.grouper is None:
            h2,H2,W2=self._downsample_lv1(h1,Hp,Wp)
            pos2=make_2d_sincos_pos_embed(H2,W2,self.cfg.d_lv2,h2.device,h2.dtype)
            h2=self.lv2_stage(h2+pos2,(H2,W2))
            coords2=make_grid_coords(H2,W2,h2.device,h2.dtype).expand(B,-1,-1)
            slots,slot_coords,attn_weights=self.resampler(h2,coords2)
        else:
            coords=make_grid_coords(Hp,Wp,h1.device,h1.dtype).expand(B,-1,-1)
            slots,slot_coords,assignment,_,_,next_q,next_c=self.grouper.forward_with_state(
                h1,coords,prev_queries=prev_queries,prev_centers=prev_centers,carry_alpha=carry_alpha)
            attn_weights=assignment/assignment.sum(-1,keepdim=True).clamp_min(1e-6)
        if self.lv3_registers is not None:
            regs=self.lv3_registers.expand(B,-1,-1).to(slots.dtype)
            lv3_out=self.lv3_block(torch.cat([regs,slots],dim=1))[:,self.cfg.n_registers:]
        else:lv3_out=self.lv3_block(slots)
        return self.out_norm(lv3_out),slot_coords,attn_weights,h1,next_q,next_c

    def encode_stream_step(
        self,
        image: torch.Tensor,
        state: Optional[VisionStreamState] = None,
        *,
        carry_alpha: float = 0.8,
        frame_delta_tau: float = 0.0,
        window_delta_tau: float = 0.0,
        frame_id: int = 0,
        capture_time: float = 0.0,
        available_at: float = 0.0,
        source_id: str = "screen",
        use_cuda_graph: Optional[bool] = None,
    ) -> Tuple[VisionPacket, VisionStreamState]:
        """Encode one video frame with temporal slot carry-over and optional delta skip.

        Passing state=None matches forward() bit-for-bit on frame 0.
        frame_delta_tau / window_delta_tau compare mean L1 pixel change against state.prev_frame.
        """
        self._check_stream_graph()
        if image.ndim == 5 and image.size(2) == self.cfg.t_patch:
            frame = image.squeeze(2) if self.cfg.t_patch==1 else image
        elif image.ndim == 4:
            frame = image if self.cfg.t_patch==1 else image.unsqueeze(2).expand(-1,-1,self.cfg.t_patch,-1,-1)
        else:
            raise ValueError(f"encode_stream_step expects [B,C,H,W] or exactly {self.cfg.t_patch} temporal frames, got {tuple(image.shape)}")
        for name, val in (("frame_delta_tau", frame_delta_tau), ("window_delta_tau", window_delta_tau)):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if isinstance(carry_alpha, bool) or not isinstance(carry_alpha, (int, float)) or not math.isfinite(carry_alpha) or not (0.0 <= carry_alpha <= 1.0):
            raise ValueError("carry_alpha must be finite in [0, 1]")

        B,C=frame.shape[:2];H,W=frame.shape[-2:]
        if C != self.cfg.in_chans or (H, W) != self.cfg.img_hw:
            raise ValueError(f"Expected frame channels={self.cfg.in_chans} and hw={self.cfg.img_hw}, got {(C, H, W)}")
        Hp, Wp = H // self.cfg.patch_size, W // self.cfg.patch_size
        ws = self.cfg.window_size
        gh, gw = Hp // ws, Wp // ws
        total_wins = B * gh * gw

        if state is not None:
            if not isinstance(state, VisionStreamState):
                raise ValueError("state must be a VisionStreamState or None")
            if state.prev_frame.shape != frame.shape or state.prev_frame.device != frame.device:
                raise ValueError("state.prev_frame must match frame shape and device")
            if state.grid_lv1 != (Hp, Wp):
                raise ValueError("state.grid_lv1 does not match frame grid")

        # 1. Optional full-frame delta skip for static/pause frames
        active_win_mask: Optional[torch.Tensor] = None
        skipped_wins = 0
        if state is not None and (frame_delta_tau > 0.0 or window_delta_tau > 0.0):
            diff = (frame.float() - state.prev_frame.float()).abs().mean(dim=1)  # [B, H, W]
            if diff.ndim==4:diff=diff.mean(dim=1)
            if frame_delta_tau > 0.0 and bool((diff.mean(dim=(1, 2)) < frame_delta_tau).all()):
                reused_pkt = replace(
                    state.prev_packet,
                    frame_id=frame_id,
                    capture_time=capture_time,
                    available_at=available_at,
                    source_id=source_id,
                )
                next_state = VisionStreamState(
                    grid_lv1=(Hp, Wp),
                    prev_frame=frame.detach(),
                    prev_h1=state.prev_h1,
                    prev_packet=reused_pkt,
                    slot_queries=state.slot_queries,
                    slot_centers=state.slot_centers,
                    skipped_windows=total_wins,
                    total_windows=total_wins,
                )
                return reused_pkt, next_state
            if window_delta_tau > 0.0:
                win_h, win_w = ws * self.cfg.patch_size, ws * self.cfg.patch_size
                win_delta = diff.view(B, gh, win_h, gw, win_w).mean(dim=(2, 4))
                active_win_mask = win_delta >= window_delta_tau
                skipped_wins = int((~active_win_mask).sum().item())

        args=(frame,None if active_win_mask is None else state.prev_h1,
              None if state is None else state.slot_queries,None if state is None else state.slot_centers,
              active_win_mask,carry_alpha)
        # Changed-window compaction remains native; fixed full-frame math is captured.
        mode=False if active_win_mask is not None else use_cuda_graph
        out_tokens,slot_coords,attn_weights,h1,next_q,next_c=self._run_stream_graph('vision_frame',self._stream_frame_tensors,args,mode)
        valid = torch.ones((B, self.cfg.num_slots), device=out_tokens.device, dtype=torch.bool)
        pkt = VisionPacket(
            tokens=out_tokens,
            valid=valid,
            slot_coords=slot_coords,
            attn_weights=attn_weights,
            frame_id=frame_id,
            capture_time=capture_time,
            available_at=available_at,
            source_id=source_id,
        )
        next_state = VisionStreamState(
            grid_lv1=(Hp, Wp),
            prev_frame=frame.detach(),
            prev_h1=h1.detach(),
            prev_packet=replace(
                pkt,
                tokens=pkt.tokens.detach(),
                slot_coords=pkt.slot_coords.detach(),
                attn_weights=None if pkt.attn_weights is None else pkt.attn_weights.detach(),
            ),
            slot_queries=next_q,
            slot_centers=next_c,
            skipped_windows=skipped_wins,
            total_windows=total_wins,
        )
        return pkt, next_state

    def encode_video(
        self,
        video: torch.Tensor,
        *,
        carry_alpha: float = 0.8,
        frame_delta_tau: float = 0.0,
        window_delta_tau: float = 0.0,
        start_frame_id: int = 0,
        fps: float = 30.0,
        source_id: str = "screen",
        state: Optional[VisionStreamState] = None,
    ) -> Tuple[List[VisionPacket], VisionStreamState, Dict[str, float]]:
        """Stream a [B, C, T, H, W] video clip through encode_stream_step."""
        if video.ndim != 5 or video.size(2) < 1:
            raise ValueError(f"encode_video expects nonempty [B,C,T,H,W], got {tuple(video.shape)}")
        if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0.0:
            raise ValueError("fps must be finite and positive")
        packets: List[VisionPacket] = []
        cur_state = state
        tot_skip = 0
        tot_wins = 0
        T = video.size(2)
        for t in range(T):
            ts = float(start_frame_id + t) / float(fps)
            current=video[:,:,t]
            if self.cfg.t_patch>1:
                current=video[:,:,max(0,t-self.cfg.t_patch+1):t+1]
                if current.size(2)<self.cfg.t_patch:
                    current=torch.cat([current[:,:,:1].expand(-1,-1,self.cfg.t_patch-current.size(2),-1,-1),current],dim=2)
            pkt, cur_state = self.encode_stream_step(
                current,
                cur_state,
                carry_alpha=carry_alpha,
                frame_delta_tau=frame_delta_tau,
                window_delta_tau=window_delta_tau,
                frame_id=start_frame_id + t,
                capture_time=ts,
                available_at=ts,
                source_id=source_id,
            )
            packets.append(pkt)
            tot_skip += cur_state.skipped_windows
            tot_wins += cur_state.total_windows
        assert cur_state is not None
        stats = {
            "skip_ratio": float(tot_skip) / max(tot_wins, 1),
            "skipped_windows": float(tot_skip),
            "total_windows": float(tot_wins),
        }
        return packets, cur_state, stats

    def regroup_from_cache(
        self,
        cache: VisionHierarchyCache,
        *,
        query_vec: Optional[torch.Tensor] = None,
        patch_bias: Optional[torch.Tensor] = None,
        query_strength: float = 2.0,
        frame_id: int = 0,
        capture_time: float = 0.0,
        available_at: float = 0.0,
        source_id: str = "screen",
    ) -> Tuple[VisionPacket, VisionHierarchyCache]:
        """Re-run only DynamicHiTGrouper + Lv3 on cached Lv1 features with an optional query bias.

        Skips PatchEmbed3D and WindowVisionStage completely. Slot 0 (global DC mean) stays
        unbiased while detail slots 1..K-1 shift toward high-relevance patches.
        """
        if self.grouper is None or not self.cfg.grouping_dc_residual:
            raise ValueError("regroup_from_cache requires dynamic_merge with grouping_dc_residual=True")
        if query_vec is not None and patch_bias is not None:
            raise ValueError("Pass either query_vec or patch_bias, not both")
        if isinstance(query_strength, bool) or not isinstance(query_strength, (int, float)) or not math.isfinite(query_strength) or query_strength < 0.0:
            raise ValueError("query_strength must be finite and non-negative")

        h1 = cache.h1
        B, N1, D1 = h1.shape
        Hp, Wp = cache.grid_lv1
        if Hp * Wp != N1 or D1 != self.cfg.d_lv1:
            raise ValueError("cache.h1 shape does not match cache.grid_lv1 or cfg.d_lv1")

        bias: Optional[torch.Tensor] = None
        if query_vec is not None:
            if query_vec.ndim != 2 or query_vec.shape != (B, D1) or query_vec.device != h1.device or not query_vec.is_floating_point():
                raise ValueError(f"query_vec must be floating [{B}, {D1}] on cache.h1 device")
            with torch.autocast(device_type=h1.device.type, enabled=False):
                h_in = self.grouper.in_norm(h1).float()
                h_resid = h_in - h_in.mean(dim=1, keepdim=True)
                h_norm = F.normalize(h_resid, dim=-1, eps=1e-6)
                q_norm = F.normalize(query_vec.float(), dim=-1, eps=1e-6)
                sim = torch.bmm(h_norm, q_norm.unsqueeze(-1)).squeeze(-1)
                bias = (sim - sim.mean(dim=-1, keepdim=True)) / sim.std(dim=-1, keepdim=True).clamp_min(1e-4)
        elif patch_bias is not None:
            if patch_bias.shape != (B, N1) or patch_bias.device != h1.device or not patch_bias.is_floating_point():
                raise ValueError(f"patch_bias must be floating [{B}, {N1}] on cache.h1 device")
            bias = patch_bias

        coords = make_grid_coords(Hp, Wp, h1.device, h1.dtype).expand(B, -1, -1)
        slots, slot_coords, assignment, group_ids, aux_loss = self.grouper._forward_dc_residual(
            h1, coords, query_bias=bias, query_strength=float(query_strength), return_state=False
        )
        coarse = assignment.view(B, self.cfg.num_slots, Hp // 2, 2, Wp // 2, 2).mean(dim=(3, 5))
        coarse = coarse.reshape(B, self.cfg.num_slots, -1)
        coarse = coarse / coarse.sum(-1, keepdim=True).clamp_min(1e-6)
        attn_weights = assignment / assignment.sum(-1, keepdim=True).clamp_min(1e-6)

        if self.lv3_registers is not None:
            regs = self.lv3_registers.expand(B, -1, -1).to(slots.dtype)
            lv3_out = self.lv3_block(torch.cat([regs, slots], dim=1))[:, self.cfg.n_registers :]
        else:
            lv3_out = self.lv3_block(slots)

        out_tokens = self.out_norm(lv3_out)
        valid = torch.ones((B, self.cfg.num_slots), device=out_tokens.device, dtype=torch.bool)
        pkt = VisionPacket(
            tokens=out_tokens,
            valid=valid,
            slot_coords=slot_coords,
            attn_weights=attn_weights,
            frame_id=frame_id,
            capture_time=capture_time,
            available_at=available_at,
            source_id=source_id,
        )
        new_cache = replace(
            cache,
            attn_weights=coarse,
            lv1_assign=assignment,
            group_ids=group_ids,
            aux_loss=aux_loss,
        )
        return pkt, new_cache


class VisionHiTDecoder(nn.Module):
    """Symmetric VAE-Free HiT U-Net pixel decoder (K=32, 1024 -> 64, 768 -> 256, 384 -> RGB)."""

    def __init__(self, cfg: VisionHiTConfig):
        super().__init__()
        if any((n // cfg.patch_size // 2) % cfg.window_size for n in cfg.img_hw):
            raise ValueError("VisionHiTDecoder requires window-compatible Lv2 grids")
        self.cfg = cfg
        self.lv3_to_lv2 = nn.Sequential(RMSNorm(cfg.d_lv3), nn.Linear(cfg.d_lv3, cfg.d_lv2, bias=False))
        self.lv2_skip = nn.Linear(cfg.d_lv2, cfg.d_lv2, bias=False)
        self.lv2_stage = WindowVisionStage(cfg.d_lv2, cfg.heads_lv2, cfg.window_size, cfg.ffn_mult, cfg.gate_mode)

        child_dim = cfg.d_lv1 * (4 if cfg.decoder_upsample == "pixelshuffle" else 1)
        self.lv2_to_lv1 = nn.Sequential(RMSNorm(cfg.d_lv2), nn.Linear(cfg.d_lv2, child_dim, bias=False))
        self.lv1_skip = nn.Linear(cfg.d_lv1, cfg.d_lv1, bias=False)
        self.lv1_stage = WindowVisionStage(cfg.d_lv1, cfg.heads_lv1, cfg.window_size, cfg.ffn_mult, cfg.gate_mode)

        self.out_norm = RMSNorm(cfg.d_lv1)
        self.pixel_head = nn.Linear(cfg.d_lv1, cfg.in_chans * cfg.patch_size * cfg.patch_size, bias=True)
        self.lv2_shifted_stage = (WindowVisionStage(cfg.d_lv2, cfg.heads_lv2, cfg.window_size,
            cfg.ffn_mult, cfg.gate_mode, shift_size=cfg.window_size // 2) if cfg.decoder_shifted_window and cfg.window_size // 2 > 0 else None)
        self.lv1_shifted_stage = (WindowVisionStage(cfg.d_lv1, cfg.heads_lv1, cfg.window_size,
            cfg.ffn_mult, cfg.gate_mode, shift_size=cfg.window_size // 2) if cfg.decoder_shifted_window and cfg.window_size // 2 > 0 else None)
        self.pixel_refine = None
        if cfg.decoder_pixel_refine:
            self.pixel_refine = nn.Sequential(nn.Conv2d(cfg.in_chans, 32, 3, padding=1), nn.SiLU(),
                                             nn.Conv2d(32, cfg.in_chans, 3, padding=1))
            nn.init.zeros_(self.pixel_refine[-1].weight)
            nn.init.zeros_(self.pixel_refine[-1].bias)
        self.lv3_to_lv1 = (nn.Sequential(RMSNorm(cfg.d_lv3), nn.Linear(cfg.d_lv3, cfg.d_lv1, bias=False))
                           if cfg.grouping_mode == "dynamic_merge" else None)
        self.group_rel_pos = None
        if cfg.grouping_mode == "dynamic_merge" and cfg.decoder_group_rel_pos:
            self.group_rel_pos = nn.Sequential(nn.Linear(2, cfg.d_lv1), nn.SiLU(), nn.Linear(cfg.d_lv1, cfg.d_lv1))
            nn.init.zeros_(self.group_rel_pos[-1].weight)
            nn.init.zeros_(self.group_rel_pos[-1].bias)

    def forward(
        self,
        lv3_tokens: torch.Tensor,
        cache: VisionHierarchyCache,
        *,
        allow_skip: bool = True,
        skip_mask_lv1: Optional[torch.Tensor] = None,
        return_features: bool = False,
    ) -> Any:
        """Decode [B, K, d_lv3] back to [B, C, H, W] pixel / velocity map.

        Use `allow_skip=False` for bottleneck-only checks. When `skip_mask_lv1`
        is provided (False on masked patches), both Lv1 and corresponding Lv2
        skip paths are masked consistently; full masked SSL still requires
        masking the encoder input as well.
        """
        B = lv3_tokens.size(0)
        H2, W2 = cache.grid_lv2
        H1, W1 = cache.grid_lv1
        if H2 % self.cfg.window_size or W2 % self.cfg.window_size:
            raise ValueError("decoder cannot consume an encoder-only incompatible Lv2 cache")
        if allow_skip and self.cfg.skip_scale > 0.0 and cache.h2 is None:
            raise ValueError("decoder skip path requires Lv2 cache states")

        if (cache.lv1_assign is None) != (self.lv3_to_lv1 is None):
            raise ValueError("decoder grouping mode and cache assignment do not match")

        # 1. Soft unpool K=32 -> 8x8=64 using normalized transpose of resampler attention
        a_t = cache.attn_weights.transpose(1, 2)  # [B, N_lv2, K]
        a_t = a_t / a_t.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        u2 = torch.matmul(a_t.to(lv3_tokens.dtype), lv3_tokens)  # [B, 64, 1024]
        h2 = self.lv3_to_lv2(u2)
        if allow_skip and self.cfg.skip_scale > 0.0:
            skip2 = self.lv2_skip(cache.h2)
            if skip_mask_lv1 is not None:
                # Mask Lv2 cell if ANY of its 2x2 Lv1 child patches is masked
                mask2 = skip_mask_lv1.view(B, H2, 2, W2, 2).all(dim=(2, 4)).reshape(B, H2 * W2)
                skip2 = skip2 * mask2.unsqueeze(-1).to(skip2.dtype)
            h2 = h2 + self.cfg.skip_scale * skip2
        pos2 = make_2d_sincos_pos_embed(H2, W2, self.cfg.d_lv2, h2.device, h2.dtype)
        h2 = self.lv2_stage(h2 + pos2, (H2, W2))
        if self.lv2_shifted_stage is not None: h2 = self.lv2_shifted_stage(h2, (H2, W2))

        # 2. Learned distinct child slots or the unchanged v0.1 repeat path.
        if self.cfg.decoder_upsample == "pixelshuffle":
            children = self.lv2_to_lv1(h2).view(B, H2, W2, 4 * self.cfg.d_lv1).permute(0, 3, 1, 2)
            u1 = F.pixel_shuffle(children, 2).permute(0, 2, 3, 1).reshape(B, H1 * W1, self.cfg.d_lv1)
        else:
            u1 = self.lv2_to_lv1(h2).view(B, H2, W2, self.cfg.d_lv1)
            u1 = u1.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2).reshape(B, H1 * W1, self.cfg.d_lv1)
        if cache.lv1_assign is not None:
            if cache.lv1_assign.shape != (B, lv3_tokens.size(1), H1 * W1):
                raise ValueError("Lv1 assignment must match batch, slots and grid")
            direct = cache.lv1_assign.transpose(1, 2)
            direct = direct / direct.sum(-1, keepdim=True).clamp_min(1e-6)
            # Project K slots before spatial expansion, avoiding an N1*D3
            # intermediate and repeating the D3->D1 projection N1 times.
            projected = self.lv3_to_lv1(lv3_tokens)
            u1 = u1 + torch.matmul(direct.to(projected.dtype), projected)
            if self.group_rel_pos is not None:
                coords1 = make_grid_coords(H1, W1, u1.device, torch.float32)
                assign_f = cache.lv1_assign.float()
                centroids = torch.matmul(assign_f / assign_f.sum(-1, keepdim=True).clamp_min(1e-6), coords1)
                rel_xy = coords1 - torch.matmul(direct.float(), centroids)
                u1 = u1 + self.group_rel_pos(rel_xy.to(u1.dtype))
        if allow_skip and self.cfg.skip_scale > 0.0:
            skip1 = self.lv1_skip(cache.h1)
            if skip_mask_lv1 is not None:
                skip1 = skip1 * skip_mask_lv1.unsqueeze(-1).to(skip1.dtype)
            u1 = u1 + self.cfg.skip_scale * skip1
        pos1 = make_2d_sincos_pos_embed(H1, W1, self.cfg.d_lv1, u1.device, u1.dtype)
        h1 = self.lv1_stage(u1 + pos1, (H1, W1))
        if self.lv1_shifted_stage is not None: h1 = self.lv1_shifted_stage(h1, (H1, W1))

        # 3. Unpatchify to [B, C, H, W]
        p = self.cfg.patch_size
        C = self.cfg.in_chans
        patches = self.pixel_head(self.out_norm(h1))  # [B, H1*W1, C*p*p]
        img = patches.view(B, H1, W1, C, p, p).permute(0, 3, 1, 4, 2, 5).reshape(B, C, H1 * p, W1 * p)
        if self.pixel_refine is not None: img = img + self.pixel_refine(img)
        return (img, h1) if return_features else img


class VisionHiTAutoEncoder(nn.Module):
    """Full VAE-Free HiT U-Net supporting pixel reconstruction and Rectified Flow generation."""

    def __init__(self, cfg: VisionHiTConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = VisionHiTEncoder(cfg)
        self.decoder = VisionHiTDecoder(cfg)
        self.time_mlp = nn.Sequential(
            nn.Linear(cfg.d_lv1, cfg.d_lv1, bias=True),
            nn.SiLU(),
            nn.Linear(cfg.d_lv1, cfg.d_lv1, bias=True),
        )

    def _time_embed(self, t: torch.Tensor) -> torch.Tensor:
        half = self.cfg.d_lv1 // 2
        freqs = torch.exp(
            torch.arange(half, device=t.device, dtype=torch.float32) * (-math.log(10000.0) / max(half - 1, 1))
        )
        ang = t.float().unsqueeze(-1) * freqs.view(1, -1) * 2.0 * math.pi
        emb = torch.cat([ang.sin(), ang.cos()], dim=-1)
        return self.time_mlp(emb.to(self.time_mlp[0].weight.dtype))

    def reconstruct(
        self,
        images: torch.Tensor,
        *,
        center_fn: Optional[Any] = None,
        allow_skip: bool = True,
        skip_mask_lv1: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, VisionPacket]:
        pkt, cache = self.encoder.encode_with_cache(images)
        z = center_fn(pkt) if center_fn is not None else pkt.tokens
        rec = self.decoder(z, cache, allow_skip=allow_skip, skip_mask_lv1=skip_mask_lv1)
        return rec, pkt

    def masked_reconstruct(self, images: torch.Tensor, *, mask_ratio: float = 0.5,
                           generator: Optional[torch.Generator] = None, center_fn=None):
        """Mask floor(ratio*N) patches per row in both input and skip pathways.

        A supplied generator is sampled on its own device, then indices move to
        the image device; CPU seeded generators therefore work for CUDA images.
        """
        if not isinstance(mask_ratio, (int, float)) or not math.isfinite(mask_ratio) or not 0 <= mask_ratio < 1:
            raise ValueError("mask_ratio must be finite in [0,1)")
        if images.ndim != 4 or not images.is_floating_point() or images.size(0) < 1 or images.size(1) != self.cfg.in_chans or self.cfg.t_patch != 1:
            raise ValueError("masked reconstruction needs floating [B,C,H,W] single-frame images")
        B, _, H, W = images.shape; p = self.cfg.patch_size
        if H < p or W < p or H % p or W % p: raise ValueError("image dimensions must be positive patch multiples")
        gh, gw = H // p, W // p
        count = int(gh * gw * mask_ratio)
        sample_device = images.device if generator is None else generator.device
        order = torch.rand((B, gh * gw), device=sample_device, generator=generator).argsort(dim=1)
        patch_mask = torch.zeros((B, gh * gw), device=images.device, dtype=torch.bool)
        patch_mask.scatter_(1, order[:, :count].to(images.device), True)
        hidden_pixels = patch_mask.view(B, gh, gw).repeat_interleave(p, dim=1).repeat_interleave(p, dim=2)
        masked_images = images.masked_fill(hidden_pixels[:, None], 0.)
        pkt, cache = self.encoder.encode_with_cache(masked_images)
        z = center_fn(pkt) if center_fn is not None else pkt.tokens
        rec = self.decoder(z, cache, skip_mask_lv1=~patch_mask)
        return rec, pkt, patch_mask

    def flow_loss(self, target_images: torch.Tensor, *, center_fn: Optional[Any] = None) -> torch.Tensor:
        """VAE-Free Rectified Flow velocity loss directly in pixel space (x_0 -> x_1)."""
        B = target_images.size(0)
        x0 = torch.randn_like(target_images)
        t = torch.rand((B,), device=target_images.device, dtype=target_images.dtype)
        t_view = t.view(B, 1, 1, 1)
        x_t = (1.0 - t_view) * x0 + t_view * target_images
        v_target = target_images - x0

        pkt, cache = self.encoder.encode_with_cache(x_t, time_emb=self._time_embed(t))
        z = center_fn(pkt) if center_fn is not None else pkt.tokens
        v_pred = self.decoder(z, cache, allow_skip=True)
        return F.mse_loss(v_pred, v_target)

    @torch.no_grad()
    def sample_images(
        self,
        batch_size: int,
        *,
        steps: int = 8,
        center_fn: Optional[Any] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Generate [B, C, H, W] images from Gaussian noise via Euler Flow steps."""
        if steps < 1:
            raise ValueError("steps must be >= 1")
        dev = device or next(self.parameters()).device
        x = torch.randn(
            (batch_size, self.cfg.in_chans, *self.cfg.img_hw),
            device=dev,
            dtype=dtype,
            generator=generator,
        )
        dt = 1.0 / steps
        for s in range(steps):
            t = torch.full((batch_size,), s * dt, device=dev, dtype=dtype)
            pkt, cache = self.encoder.encode_with_cache(x, time_emb=self._time_embed(t))
            z = center_fn(pkt) if center_fn is not None else pkt.tokens
            v = self.decoder(z, cache, allow_skip=True)
            x = x + dt * v
        return x


class CentralPrefixAdapter(nn.Module):
    """Connects VisionPacket into CentralHybridLM via Prefix or streaming Append.

    Contract:
      - Text-only path (packet=None): exact Step-0 identity (calls center directly).
      - Vision projection + non-zero scale gate: avoids dead zero*zero gradients while
        keeping initial perturbation small (`adapter_init_scale`).
      - Output ownership: only text positions are returned to text dechunk/decoder.
      - Clock/dt: vision slots use logical dt=1 steps (`0..K-1` for prefix, or
        `last_pos + 1..K` for append), preventing dt=0 no-update bugs in Lattice.
    """

    def __init__(
        self,
        center_dim: int = 1024,
        init_scale: float = 0.1,
        *,
        slot_order: str = "none",
        keep_first_slot: bool = True,
    ):
        super().__init__()
        if slot_order not in ("none", "row_major", "morton"):
            raise ValueError(f"Unsupported slot_order: {slot_order}")
        self.center_dim = center_dim
        self.slot_order = slot_order
        self.keep_first_slot = bool(keep_first_slot)
        self.vis_norm = RMSNorm(center_dim)
        self.vis_proj = nn.Linear(center_dim, center_dim, bias=False)
        self.coord_embed = nn.Linear(2, center_dim, bias=True)
        nn.init.zeros_(self.coord_embed.bias)
        self.vis_scale = nn.Parameter(torch.full((center_dim,), float(init_scale)))
        # Optional exact-identity text adapter (W_out=0 at Step-0)
        self.text_norm = RMSNorm(center_dim)
        self.text_w1 = nn.Linear(center_dim, center_dim // 4, bias=False)
        self.text_w2 = nn.Linear(center_dim // 4, center_dim, bias=False)
        nn.init.zeros_(self.text_w2.weight)

    def _prepare_packet(self, packet: VisionPacket) -> VisionPacket:
        if self.slot_order == "none":
            return packet
        return order_vision_packet(packet, mode=self.slot_order, keep_first=self.keep_first_slot)

    def project_vision(self, packet: VisionPacket) -> torch.Tensor:
        h = self.vis_proj(self.vis_norm(packet.tokens)) + self.coord_embed(packet.slot_coords.to(packet.tokens.dtype))
        y = h * self.vis_scale.to(h.dtype)
        return y * packet.valid.unsqueeze(-1).to(y.dtype)

    def adapt_text(self, text_tokens: torch.Tensor) -> torch.Tensor:
        return text_tokens + self.text_w2(F.silu(self.text_w1(self.text_norm(text_tokens))))

    def forward_center(
        self,
        center: CentralHybridLM,
        vision_packet: Optional[VisionPacket],
        text_tokens: torch.Tensor,
        text_valid: torch.Tensor,
        text_byte_pos: Optional[torch.Tensor] = None,
        cum_ratio: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if vision_packet is None:
            B, M, _ = text_tokens.shape
            pos = (
                text_byte_pos
                if text_byte_pos is not None
                else torch.arange(M, device=text_tokens.device, dtype=torch.long).unsqueeze(0).expand(B, -1)
            )
            return center(text_tokens, valid=text_valid, observed_ids=None, byte_pos=pos, cum_ratio=cum_ratio)

        vision_packet = self._prepare_packet(vision_packet)
        B, M, D = text_tokens.shape
        K = vision_packet.tokens.size(1)
        vis_in = self.project_vision(vision_packet).to(text_tokens.dtype)
        txt_in = self.adapt_text(text_tokens)

        # Fast path when all vision slots are valid (no invalid slots to compact)
        if bool(vision_packet.valid.all()):
            combined = torch.cat([vis_in, txt_in], dim=1)
            combined_valid = torch.cat([vision_packet.valid, text_valid], dim=1)
            vis_pos = torch.arange(K, device=text_tokens.device, dtype=torch.long).unsqueeze(0).expand(B, -1)
            if text_byte_pos is None:
                txt_pos = torch.arange(K, K + M, device=text_tokens.device, dtype=torch.long).unsqueeze(0).expand(B, -1)
            else:
                txt_rel = text_byte_pos - text_byte_pos[:, :1]
                txt_pos = K + txt_rel
            combined_pos = torch.cat([vis_pos, txt_pos], dim=1)
            out, metrics = center(
                combined,
                valid=combined_valid,
                observed_ids=None,
                byte_pos=combined_pos,
                cum_ratio=cum_ratio,
            )
            text_out = out[:, K:] * text_valid.unsqueeze(-1).to(out.dtype)
            return text_out, metrics

        # Compact path: drop invalid vision slots per row so conv/V-blend/RoPE match streaming Append exactly
        outputs = []
        last_metrics: Dict[str, torch.Tensor] = {}
        for row in range(B):
            v_idx = vision_packet.valid[row].nonzero(as_tuple=True)[0]
            t_idx = text_valid[row].nonzero(as_tuple=True)[0]
            row_out = text_tokens.new_zeros(1, M, D)
            if t_idx.numel() == 0:
                outputs.append(row_out)
                continue
            v_row = vis_in[row : row + 1, v_idx]
            t_row = txt_in[row : row + 1, t_idx]
            kv = v_row.size(1)
            mt = t_row.size(1)
            comb = torch.cat([v_row, t_row], dim=1)
            comb_valid = torch.ones((1, kv + mt), device=text_tokens.device, dtype=torch.bool)
            v_pos = torch.arange(kv, device=text_tokens.device, dtype=torch.long).unsqueeze(0)
            if text_byte_pos is None:
                t_pos = torch.arange(kv, kv + mt, device=text_tokens.device, dtype=torch.long).unsqueeze(0)
            else:
                row_bp = text_byte_pos[row : row + 1, t_idx]
                t_pos = kv + (row_bp - row_bp[:, :1])
            comb_pos = torch.cat([v_pos, t_pos], dim=1)
            out_r, last_metrics = center(
                comb,
                valid=comb_valid,
                observed_ids=None,
                byte_pos=comb_pos,
                cum_ratio=cum_ratio,
            )
            row_out = row_out.index_copy(1, t_idx, out_r[:, kv:].to(row_out.dtype))
            outputs.append(row_out)
        return torch.cat(outputs, dim=0), last_metrics

    def append_vision_to_center(
        self,
        center: CentralHybridLM,
        vision_packet: VisionPacket,
        center_state: Optional[Dict[str, Any]] = None,
        cum_ratio: float = 1.0,
        *, graph_runner=None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Append a single-row (B=1) VisionPacket at the current time cursor."""
        if vision_packet.tokens.size(0) != 1:
            raise ValueError("Streaming append expects batch size 1")
        vision_packet = self._prepare_packet(vision_packet)
        base_state = dict(center_state) if center_state else {}
        if not bool(vision_packet.valid.all()):
            valid_idx = vision_packet.valid[0].nonzero(as_tuple=True)[0]
            if valid_idx.numel() == 0:
                base_state["has_vision"] = True
                base_state["last_raw_text_byte_pos"] = None
                return vision_packet.tokens[:, :0], base_state
            vis_in = self.project_vision(vision_packet)[:, valid_idx]
        else:
            vis_in = self.project_vision(vision_packet)

        start = 0 if "last_byte_pos" not in base_state else int(base_state["last_byte_pos"]) + 1
        K = vis_in.size(1)
        vis_pos = torch.arange(start, start + K, device=vis_in.device, dtype=torch.long).unsqueeze(0)
        out, core_state = _stream_center(center, vis_in, center_state, vis_pos, cum_ratio, graph_runner=graph_runner)
        new_state = {**base_state, **core_state, "has_vision": True, "last_raw_text_byte_pos": None, "last_raw_audio_meta": None}
        return out, new_state

    def append_text_to_center(
        self,
        center: CentralHybridLM,
        text_tokens: torch.Tensor,
        center_state: Optional[Dict[str, Any]] = None,
        byte_pos: Optional[torch.Tensor] = None,
        cum_ratio: float = 1.0,
        *,
        use_text_adapter: Optional[bool] = None, graph_runner=None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Append a single-row (B=1) text center segment at the current time cursor.

        Preserves inter-call byte gaps for split text segments and matches
        `forward_center` adapter routing: text-only sessions bypass `adapt_text`
        unless a vision packet has entered the session (or `use_text_adapter=True`).
        """
        if text_tokens.size(0) != 1:
            raise ValueError("Streaming append expects batch size 1")
        base_state = dict(center_state) if center_state else {}
        has_vision = bool(base_state.get("has_vision", False))
        M = text_tokens.size(1)
        if M == 0:
            return text_tokens, base_state

        apply_adapter = has_vision if use_text_adapter is None else bool(use_text_adapter)
        txt_in = self.adapt_text(text_tokens) if apply_adapter else text_tokens

        prev_raw = base_state.get("last_raw_text_byte_pos")
        if byte_pos is None:
            start = 0 if "last_byte_pos" not in base_state else int(base_state["last_byte_pos"]) + 1
            txt_pos = torch.arange(start, start + M, device=text_tokens.device, dtype=torch.long).unsqueeze(0)
            next_raw = None
        else:
            first_raw = int(byte_pos[0, 0].item())
            if "last_byte_pos" not in base_state:
                start = first_raw
            elif prev_raw is not None:
                gap = max(1, first_raw - int(prev_raw))
                start = int(base_state["last_byte_pos"]) + gap
            else:
                start = int(base_state["last_byte_pos"]) + 1
            txt_rel = byte_pos - byte_pos[:, :1]
            txt_pos = start + txt_rel
            next_raw = int(byte_pos[0, -1].item())

        out, core_state = _stream_center(center, txt_in, center_state, txt_pos, cum_ratio, graph_runner=graph_runner)
        new_state = {**base_state, **core_state, "has_vision": has_vision, "last_raw_text_byte_pos": next_raw, "last_raw_audio_meta": None}
        return out, new_state


class _CenterPacketProxy(nn.Module):
    """Non-invasive proxy wrapping CentralHybridLM only while a VisionPacket is bound."""

    def __init__(self, center: CentralHybridLM, adapter: CentralPrefixAdapter):
        super().__init__()
        self.center = center
        self.adapter = adapter
        self._active_packet: Optional[VisionPacket] = None

    def forward(
        self,
        x: torch.Tensor,
        valid: torch.Tensor,
        observed_ids: Optional[torch.Tensor] = None,
        byte_pos: Optional[torch.Tensor] = None,
        cum_ratio: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        return self.adapter.forward_center(
            self.center,
            self._active_packet,
            x,
            valid,
            text_byte_pos=byte_pos,
            cum_ratio=cum_ratio,
        )


def _locate_center_parent(lm: HierarchicalHNetLM) -> Tuple[nn.Module, str, CentralHybridLM]:
    mod: nn.Module = lm.body
    if isinstance(mod, CentralHybridLM):
        return lm, "body", mod
    while isinstance(mod, HNetStage):
        if isinstance(mod.inner, CentralHybridLM):
            return mod, "inner", mod.inner
        mod = mod.inner
    raise TypeError("Could not locate CentralHybridLM inside HierarchicalHNetLM")


class VisionHNetLM(nn.Module):
    """Wraps an existing HierarchicalHNetLM with HiT v0.1 vision without editing model.py."""

    def __init__(self, lm: HierarchicalHNetLM, vision_cfg: Optional[VisionHiTConfig] = None):
        super().__init__()
        self.lm = lm
        center_dim = lm.cfg.center.dim
        if vision_cfg is None:
            vision_cfg = VisionHiTConfig(d_lv3=center_dim)
        elif vision_cfg.d_lv3 != center_dim:
            raise ValueError(f"vision_cfg.d_lv3 ({vision_cfg.d_lv3}) != lm.cfg.center.dim ({center_dim})")
        self.vision_cfg = vision_cfg
        self.vision_encoder = VisionHiTEncoder(vision_cfg)
        self.prefix_adapter = CentralPrefixAdapter(center_dim, init_scale=vision_cfg.adapter_init_scale)

    def freeze_lm(self) -> None:
        """Phase-1 freeze: requires_grad=False while preserving autograd graph for vision."""
        for p in self.lm.parameters():
            p.requires_grad_(False)

    @contextmanager
    def _bind_vision_packet(self, packet: Optional[VisionPacket]) -> Iterator[None]:
        if packet is None:
            yield
            return
        parent, attr, center = _locate_center_parent(self.lm)
        proxy = _CenterPacketProxy(center, self.prefix_adapter)
        proxy._active_packet = packet
        setattr(parent, attr, proxy)
        try:
            yield
        finally:
            setattr(parent, attr, center)

    def forward(
        self,
        input_ids: torch.Tensor,
        target_ids: Optional[torch.Tensor] = None,
        *,
        images: Optional[torch.Tensor] = None,
        vision_packet: Optional[VisionPacket] = None,
        compute_aux: bool = True,
        last_token_only: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if images is not None and vision_packet is not None:
            raise ValueError("Pass either images or vision_packet, not both")
        packet = self.vision_encoder(images) if images is not None else vision_packet
        with self._bind_vision_packet(packet):
            out = self.lm(
                input_ids,
                target_ids=target_ids,
                compute_aux=compute_aux,
                last_token_only=last_token_only,
            )
        if packet is not None:
            out["vision_slot_coords"] = packet.slot_coords
            out["vision_attn_weights"] = packet.attn_weights
        return out
