"""Opt-in masked latent prediction + SIGReg for HiT; no pixel decoder path."""
import copy
from dataclasses import dataclass
import math
from numbers import Real
from typing import Optional, Tuple
import torch
from torch import nn
import torch.nn.functional as F
from .model import RMSNorm, SIGRegLoss
from .vision_hit import VisionHiTConfig, VisionHiTEncoder, make_2d_sincos_pos_embed


def _grid(grid_hw):
    if not isinstance(grid_hw, (tuple,list)) or len(grid_hw) != 2 or any(type(v) is not int or v < 1 for v in grid_hw):
        raise ValueError('grid_hw must contain two positive integers')
    return tuple(grid_hw)


def block_patch_mask(batch_size: int, grid_hw: Tuple[int,int], *, num_blocks: int = 4,
                     scale=(.15,.25), aspect_ratio=(.75,1.5), min_masked: int = 1,
                     max_mask_ratio: float = .75, device=None, generator=None) -> torch.Tensor:
    """Seeded rectangle union, capped/fill-repaired with exact row count bounds.

    Rectangle parameters are small CPU metadata sampled on the generator's
    device; this sampler may synchronize. Predictor/core encoder do not use it.
    """
    h,w = _grid(grid_hw); n = h*w
    if type(batch_size) is not int or batch_size < 1 or type(num_blocks) is not int or num_blocks < 1:
        raise ValueError('positive batch_size/num_blocks required')
    if type(min_masked) is not int or min_masked < 1 or min_masked >= n:
        raise ValueError('min_masked must leave at least one visible patch')
    if isinstance(max_mask_ratio,bool) or not isinstance(max_mask_ratio,Real) or not math.isfinite(max_mask_ratio) or not 0 < max_mask_ratio < 1:
        raise ValueError('max_mask_ratio must be finite in (0,1)')
    cap = min(n-1,math.floor(n*max_mask_ratio))
    if min_masked > cap: raise ValueError('min_masked exceeds maximum allowed mask count')
    for name,pair in (('scale',scale),('aspect_ratio',aspect_ratio)):
        if not isinstance(pair,(tuple,list)) or len(pair) != 2 or any(isinstance(v,bool) or not isinstance(v,Real) or not math.isfinite(v) or v <= 0 for v in pair) or pair[0] > pair[1]:
            raise ValueError(f'{name} must be ordered positive finite pair')
    if scale[1] > 1: raise ValueError('scale fractions cannot exceed one')
    if generator is not None and not isinstance(generator,torch.Generator): raise ValueError('generator must be torch.Generator')
    destination = torch.device('cpu') if device is None else torch.device(device)
    sample_device = torch.device('cpu') if generator is None else generator.device
    # One transfer of a tiny parameter batch; no rejection/unbounded loops.
    draws = torch.rand((batch_size,num_blocks,4),device=sample_device,generator=generator).cpu().tolist()
    masks=[]
    for row in range(batch_size):
        mask = torch.zeros(h,w,dtype=torch.bool)
        for area_u,aspect_u,y_u,x_u in draws[row]:
            area = n*(scale[0]+area_u*(scale[1]-scale[0]))
            log_aspect = math.log(aspect_ratio[0])+aspect_u*(math.log(aspect_ratio[1])-math.log(aspect_ratio[0]))
            bh = round(math.exp(min(math.log(h),max(0.,.5*(math.log(area)-log_aspect)))))
            bw = round(math.exp(min(math.log(w),max(0.,.5*(math.log(area)+log_aspect)))))
            y = min(h-bh,int(y_u*(h-bh+1)));x = min(w-bw,int(x_u*(w-bw+1)))
            mask[y:y+bh,x:x+bw] = True
        flat=mask.flatten();count=int(flat.sum())
        if count > cap:
            selected=flat.nonzero(as_tuple=True)[0]
            order=torch.randperm(count,device=sample_device,generator=generator).cpu()
            flat[selected[order[cap:]]] = False
        elif count < min_masked:
            candidates=(~flat).nonzero(as_tuple=True)[0]
            order=torch.randperm(candidates.numel(),device=sample_device,generator=generator).cpu()
            flat[candidates[order[:min_masked-count]]] = True
        masks.append(flat)
    return torch.stack(masks).to(destination)


@dataclass(frozen=True)
class VisionJEPAConfig:
    predictor_dim: int = 256
    predictor_heads: int = 4
    predictor_depth: int = 2
    ssl_dim: int = 128
    sigreg_num_slices: int = 64
    sigreg_weight: float = .1
    aux_weight: float = .01
    ema_momentum: float = .996
    h1_sigreg_weight: float = 0.1

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in (self.predictor_dim,self.predictor_heads,self.predictor_depth,self.ssl_dim,self.sigreg_num_slices)):
            raise ValueError('predictor/SSL dimensions, heads, depth and slices must be positive integers')
        if self.predictor_dim % self.predictor_heads or self.predictor_dim % 4:
            raise ValueError('predictor_dim must divide by heads and by four for 2D positions')
        for name in ('sigreg_weight','aux_weight','h1_sigreg_weight'):
            v=getattr(self,name)
            if isinstance(v,bool) or not isinstance(v,Real) or not math.isfinite(v) or v < 0: raise ValueError(f'invalid {name}')
        _momentum(self.ema_momentum)


def _momentum(value):
    if isinstance(value,bool) or not isinstance(value,Real) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('EMA momentum must be finite in [0,1]')


class _CrossPredictorBlock(nn.Module):
    def __init__(self,dim,heads):
        super().__init__();self.heads=heads
        self.q_norm=RMSNorm(dim);self.kv_norm=RMSNorm(dim)
        self.q_proj=nn.Linear(dim,dim,bias=False);self.kv_proj=nn.Linear(dim,2*dim,bias=False)
        self.out_proj=nn.Linear(dim,dim,bias=False)
        self.ffn=nn.Sequential(RMSNorm(dim),nn.Linear(dim,2*dim),nn.GELU(),nn.Linear(2*dim,dim))

    def forward(self,queries,context):
        b,n,d=queries.shape;k=context.size(1);heads=self.heads
        q=self.q_proj(self.q_norm(queries)).view(b,n,heads,d//heads).transpose(1,2)
        key,value=self.kv_proj(self.kv_norm(context)).chunk(2,dim=-1)
        key=key.reshape(b,k,heads,d//heads).transpose(1,2)
        value=value.reshape(b,k,heads,d//heads).transpose(1,2)
        y=F.scaled_dot_product_attention(q,key,value,is_causal=False).transpose(1,2).reshape(b,n,d)
        queries=queries+self.out_proj(y)
        return queries+self.ffn(queries)


class VisionJEPAPredictor(nn.Module):
    """All-grid queries cross-attend only to compressed slots/optional centroids."""
    def __init__(self,vision_cfg: VisionHiTConfig,jepa_cfg: VisionJEPAConfig = VisionJEPAConfig()):
        super().__init__();self.vision_cfg=vision_cfg;self.cfg=jepa_cfg
        self.context=nn.Sequential(RMSNorm(vision_cfg.d_lv3),nn.Linear(vision_cfg.d_lv3,jepa_cfg.predictor_dim,bias=False))
        self.coord_proj=nn.Linear(2,jepa_cfg.predictor_dim)
        self.mask_token=nn.Parameter(torch.randn(1,1,jepa_cfg.predictor_dim)*.02)
        self.blocks=nn.ModuleList([_CrossPredictorBlock(jepa_cfg.predictor_dim,jepa_cfg.predictor_heads) for _ in range(jepa_cfg.predictor_depth)])
        self.head=nn.Sequential(RMSNorm(jepa_cfg.predictor_dim),nn.Linear(jepa_cfg.predictor_dim,vision_cfg.d_lv1))

    def forward(self,ctx_tokens,ctx_coords=None,grid_hw=None,target_mask=None):
        h,w=_grid(grid_hw)
        if ctx_tokens.ndim != 3 or ctx_tokens.size(0)<1 or ctx_tokens.size(1)<1 or ctx_tokens.size(2)!=self.vision_cfg.d_lv3 or not ctx_tokens.is_floating_point():
            raise ValueError('compressed ctx_tokens must be floating [B,K,d_lv3]')
        b,k,_=ctx_tokens.shape
        if ctx_coords is not None and (ctx_coords.shape!=(b,k,2) or ctx_coords.device!=ctx_tokens.device or not ctx_coords.is_floating_point()):
            raise ValueError('ctx_coords must be floating [B,K,2] on token device')
        if target_mask is not None and (target_mask.shape!=(b,h*w) or target_mask.dtype!=torch.bool or target_mask.device!=ctx_tokens.device):
            raise ValueError('target_mask must be bool [B,N1] on token device')
        context=self.context(ctx_tokens)
        if ctx_coords is not None:context=context+self.coord_proj(ctx_coords.to(context.dtype))
        positions=make_2d_sincos_pos_embed(h,w,self.cfg.predictor_dim,context.device,context.dtype)
        queries=self.mask_token.to(context.dtype).expand(b,h*w,-1)+positions
        for block in self.blocks:queries=block(queries,context)
        return self.head(queries)


@torch.no_grad()
def update_ema(student,teacher,momentum):
    """EMA parameters; copy structural buffers. Validate all pairs before writes."""
    _momentum(momentum)
    sp,tp=dict(student.named_parameters()),dict(teacher.named_parameters())
    sb,tb=dict(student.named_buffers()),dict(teacher.named_buffers())
    if student is teacher or sp.keys()!=tp.keys() or sb.keys()!=tb.keys():raise ValueError('EMA requires separate matching models')
    for left,right in ((sp,tp),(sb,tb)):
        for name,s in left.items():
            t=right[name]
            if s.shape!=t.shape or s.device!=t.device or s.dtype!=t.dtype or (s.numel() and s.data_ptr()==t.data_ptr()):
                raise ValueError(f'EMA model mismatch/alias: {name}')
    for name,s in sp.items():
        t=tp[name]
        if momentum==0:t.copy_(s)
        elif momentum!=1:t.mul_(momentum).add_(s,alpha=1-momentum)
    for name,s in sb.items():tb[name].copy_(s)


class VisionJEPAModel(nn.Module):
    def __init__(self,vision_cfg: VisionHiTConfig,jepa_cfg: VisionJEPAConfig = VisionJEPAConfig()):
        super().__init__();self.vision_cfg=vision_cfg;self.jepa_cfg=jepa_cfg
        self.student=VisionHiTEncoder(vision_cfg)
        self.teacher=copy.deepcopy(self.student).requires_grad_(False).eval()
        self.predictor=VisionJEPAPredictor(vision_cfg,jepa_cfg)
        self.ssl_proj=nn.Sequential(RMSNorm(vision_cfg.d_lv3),nn.Linear(vision_cfg.d_lv3,jepa_cfg.ssl_dim,bias=False))
        self.sigreg=SIGRegLoss(num_slices=jepa_cfg.sigreg_num_slices)

    def train(self,mode=True):
        super().train(mode);self.teacher.eval();return self

    def _forward(self,images,target_mask,generator):
        cfg=self.vision_cfg
        if images.ndim!=4 or not images.is_floating_point() or images.shape[1:]!=(cfg.in_chans,cfg.img_size,cfg.img_size) or images.size(0)<1 or cfg.t_patch!=1:
            raise ValueError('JEPA needs floating [B,C,img_size,img_size] single-frame images matching vision_cfg')
        b=images.size(0);h=w=cfg.img_size//cfg.patch_size
        if target_mask is None:target_mask=block_patch_mask(b,(h,w),device=images.device,generator=generator)
        elif target_mask.shape!=(b,h*w) or target_mask.dtype!=torch.bool or target_mask.device!=images.device:
            raise ValueError('target_mask must be bool [B,N1] on image device')
        if not bool(target_mask.any(dim=1).all()) or not bool((~target_mask).any(dim=1).all()):
            raise ValueError('each image needs masked target and visible context patches')
        pixels=target_mask.reshape(b,h,w).repeat_interleave(cfg.patch_size,1).repeat_interleave(cfg.patch_size,2)
        masked_images=images.masked_fill(pixels[:,None],0.)
        pkt_s,cache_s=self.student.encode_with_cache(masked_images)
        training=self.teacher.training
        try:
            self.teacher.eval()
            with torch.no_grad():
                _,cache_t=self.teacher.encode_with_cache(images)
                target_h1=F.layer_norm(cache_t.h1.float(),(cfg.d_lv1,))
        finally:self.teacher.train(training)
        pred=self.predictor(pkt_s.tokens,pkt_s.slot_coords,(h,w),target_mask)
        with torch.autocast(device_type=images.device.type,enabled=False):
            jepa=F.smooth_l1_loss(pred[target_mask].float(),target_h1[target_mask].detach())
            # Explicit FP32 projection preserves SIGReg's FP32 matmul even under
            # caller AMP or half-precision parameter storage.
            z=F.linear(self.ssl_proj[0](pkt_s.tokens.float()).float(),self.ssl_proj[1].weight.float())
            sigreg=self.sigreg(z.reshape(-1,self.jepa_cfg.ssl_dim))
            aux=cache_s.aux_loss if cache_s.aux_loss is not None else jepa.new_zeros(())
            total=jepa+self.jepa_cfg.sigreg_weight*sigreg+self.jepa_cfg.aux_weight*aux
            h1_sigreg=jepa.new_zeros(())
            if self.jepa_cfg.h1_sigreg_weight > 0:
                h1_sigreg=self.sigreg(cache_s.h1[~target_mask].float())
                total=total+self.jepa_cfg.h1_sigreg_weight*h1_sigreg
        metrics=dict(jepa_loss=jepa.detach(),sigreg_loss=sigreg.detach(),aux_loss=aux.detach(),
                     mask_ratio=target_mask.float().mean().detach(),total_loss=total.detach(),h1_sigreg_loss=h1_sigreg.detach())
        outputs=dict(student_packet=pkt_s,student_cache=cache_s,pred_h1=pred,target_h1=target_h1.detach(),
                     target_mask=target_mask,student_images=masked_images)
        return total,metrics,outputs

    def forward(self,images,*,target_mask=None,generator=None):
        loss,metrics,_=self._forward(images,target_mask,generator)
        return loss,metrics

    def forward_with_outputs(self,images,*,target_mask=None,generator=None):
        """Return (loss, detached scalar metrics, live prediction/cache outputs)."""
        return self._forward(images,target_mask,generator)

    @torch.no_grad()
    def update_ema(self,momentum: Optional[float] = None):
        update_ema(self.student,self.teacher,self.jepa_cfg.ema_momentum if momentum is None else momentum)
