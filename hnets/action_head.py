"""Parallel Action readout for keyboard and continuous mouse motion."""
from hnets.action_registry import ACTION_WIRE_FORMAT
from dataclasses import dataclass
from uuid import uuid4
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from .action_codec import KINDS, MODIFIERS
from .action import ActionState, ActionStep, ActionChunk, MotionSpec, create_executor
from .model import RMSNorm, _stream_center
from .stream_accel import StreamingGraphMixin


class ActionCentralAdapter(nn.Module):
    """Central bridge preserves session fields; core updates only its own keys."""
    def __init__(self, d_center=1024, init_scale=.1):
        super().__init__()
        self.norm=RMSNorm(d_center)
        self.proj=nn.Linear(d_center,d_center,bias=False)
        self.scale=nn.Parameter(torch.full((d_center,),float(init_scale)))

    def project(self, tokens):
        return self.proj(self.norm(tokens))*self.scale.to(tokens.dtype)

    def forward_center(self, center, tokens, *, cum_ratio=1.):
        if tokens.ndim!=3 or tokens.size(1)==0: raise ValueError('nonempty [B,T,D] tokens required')
        x=self.project(tokens)
        pos=torch.arange(x.size(1),device=x.device).unsqueeze(0).expand(x.size(0),-1)
        valid=torch.ones(x.shape[:2],device=x.device,dtype=torch.bool)
        return center(x,valid=valid,byte_pos=pos,cum_ratio=cum_ratio)[0]

    def append_action_to_center(self, center, tokens, center_state=None, *, cum_ratio=1., graph_runner=None):
        if tokens.ndim!=3 or tokens.size(0)!=1: raise ValueError('Append requires B=1')
        state=dict(center_state or {})
        if tokens.size(1)==0: return tokens,state
        start=state.get('last_byte_pos',-1)+1
        pos=torch.arange(start,start+tokens.size(1),device=tokens.device).unsqueeze(0)
        y,core=_stream_center(center,self.project(tokens),state,pos,cum_ratio,graph_runner=graph_runner)
        state.update(core)
        state['has_action']=True
        return y,state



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



@dataclass(frozen=True)
class ActionHeadConfig:
    d_center: int = 1024
    hidden_dim: int = 256
    horizon: int = 4
    step_ms: int = 50
    pulse_ms: int = 40
    parallel_layers: int = 2
    parallel_heads: int = 4
    profiles: tuple = ('ui_client_px', 'game_raw_counts')
    event_weight: float = 4.
    goal_loss_scale: float = 2.
    parallel_decoder: bool = True

    def __post_init__(self):
        if any(type(x) is not int or x < 1 for x in (self.d_center,self.hidden_dim,self.horizon,self.parallel_layers,self.parallel_heads)):
            raise ValueError('positive integer model dimensions required')
        if self.horizon > 8 or self.hidden_dim % self.parallel_heads or self.step_ms not in (50,100) or not 30 <= self.pulse_ms <= 50:
            raise ValueError('invalid Action horizon/attention/timing')
        if self.profiles != ('ui_client_px','game_raw_counts') or not self.parallel_decoder:
            raise ValueError('Action requires a UI/FPS profile and parallel decoder')
        if not 1 <= self.event_weight <= 10 or not 0 <= self.goal_loss_scale <= 10:
            raise ValueError('invalid loss scale')


class ActionStateEncoder(nn.Module):
    def __init__(self,cfg):
        super().__init__(); self.cfg=cfg
        self.cursor=nn.Linear(7,cfg.d_center)
        # Only observable held/pending condition the network. Authority is legal decode only.
        self.hands=nn.Linear(224,cfg.d_center,bias=False)
        self.history=nn.Linear(4,cfg.d_center)
        self.profile=nn.Embedding(2,cfg.d_center); self.kind=nn.Embedding(len(KINDS),cfg.d_center)
        self.norm=RMSNorm(cfg.d_center)

    def pack(self,states):
        if not states or any(type(s) is not ActionState for s in states):
            raise ValueError('Action readout requires ActionState')
        dev=self.cursor.weight.device; dtype=self.cursor.weight.dtype
        cursor=[]; hands=[]; history=[]; profile=[]; kind=[]
        for s in states:
            uv=s.cursor_uv if s.cursor_position_valid else (0.,0.)
            cursor.append((*uv,float(s.cursor_visible),float(s.cursor_position_valid),float(s.cursor_kind=='predicted'),s.width/256,s.height/256))
            hands.append(s.held+s.pending_tap)
            history.append((s.last_executed[0]/256,s.last_executed[1]/256,s.last_executed[2],min(s.dt,10.)/10))
            profile.append(self.cfg.profiles.index(s.profile)); kind.append(KINDS.index(s.kind))
        return (torch.tensor(cursor,device=dev,dtype=dtype),torch.tensor(hands,device=dev,dtype=dtype),
                torch.tensor(history,device=dev,dtype=dtype),torch.tensor(profile,device=dev),torch.tensor(kind,device=dev))

    def forward_packed(self,cursor,hands,history,profile,kind):
        return self.norm(self.cursor(cursor)+self.hands(hands)/(224**.5)+self.history(history)+self.profile(profile)+self.kind(kind)).unsqueeze(1)

    def forward(self,states):
        return self.forward_packed(*self.pack(states))


class ActionTrajectoryDecoder(nn.Module):
    def __init__(self,cfg):
        super().__init__(); self.cfg=cfg
        d,h=cfg.d_center,cfg.hidden_dim
        self.token_pool=MultiTokenReadout(d,cfg.parallel_heads)
        self.condition=nn.Linear(2*d,h)
        self.init_feat_proj=nn.Linear(229,h) # observable224 hands + UV2 + last3
        self.step_embedding=nn.Embedding(cfg.horizon,h)
        self.blocks=nn.ModuleList([ParallelCausalBlock(h,cfg.parallel_heads) for _ in range(cfg.parallel_layers)])
        self.norm=RMSNorm(h)
        self.xy_head=nn.Linear(h,81)
        self.anchor_embedding=nn.Embedding(81,32)
        self.residual_head=nn.Linear(h+32,2)
        self.motion_to_button=nn.Sequential(nn.Linear(6,h),nn.SiLU(),nn.Linear(h,h))
        self.channel_head=nn.Linear(h,112*4)
        self.wheel_head=nn.Linear(h,3)
        self.text_head=nn.Linear(h,1)
        axis=torch.arange(-256,257,64,dtype=torch.float32)
        x,y=torch.meshgrid(axis,axis,indexing='ij')
        self.register_buffer('anchors',torch.stack((x.flatten(),y.flatten()),-1))
        self.register_buffer('last_scale',torch.tensor((256.,256.,1.)),persistent=False)
        self.register_buffer('modifier_indices',torch.tensor(MODIFIERS),persistent=False)
        self.register_buffer('ordinary_indices',torch.tensor([i for i in range(112) if i not in MODIFIERS]),persistent=False)

    def anchor_targets(self,motion):
        # Argmin chooses the first/lower coordinate at exact cell midpoints.
        return ((motion.float().unsqueeze(-2)-self.anchors).square().sum(-1)).argmin(-1)

    def residual(self,hidden,anchor_ids):
        return self.residual_head(torch.cat((hidden,self.anchor_embedding(anchor_ids)),dim=-1))

    def pack_states(self,states,dev,dtype):
        return (torch.tensor([s.held for s in states],device=dev,dtype=torch.bool),
                torch.tensor([s.pending_tap for s in states],device=dev,dtype=torch.bool),
                torch.tensor([s.owned for s in states],device=dev,dtype=torch.bool),
                torch.tensor([s.supported for s in states],device=dev,dtype=torch.bool),
                torch.tensor([s.cursor_uv if s.cursor_position_valid else (0.,0.) for s in states],device=dev,dtype=torch.float32),
                torch.tensor([(s.width-1,s.height-1) for s in states],device=dev,dtype=torch.float32),
                torch.tensor([s.cursor_position_valid for s in states],device=dev,dtype=torch.bool),
                torch.tensor([s.profile=='game_raw_counts' for s in states],device=dev,dtype=torch.bool),
                torch.tensor([s.last_executed for s in states],device=dev,dtype=dtype),
                torch.tensor([s.text_ready and s.text_focus and not s.ime_preedit for s in states],device=dev,dtype=torch.bool))

    def forward(self,central,state_token,packed,valid_steps,*,decode_steps=None,central_mask=None):
        cfg=self.cfg; b=central.size(0); H=cfg.horizon if decode_steps is None else decode_steps
        held,pending,owned,supported,uv0,geom,uv_valid,is_fps,last,ready=packed
        pooled=self.token_pool(central,state_token,central_mask)
        hands=torch.cat((held,pending),-1).to(central.dtype)
        feat=torch.cat((hands,uv0.to(central.dtype),last/self.last_scale.to(last.dtype)),-1)
        context=torch.tanh(self.condition(torch.cat((pooled,state_token[:,0]),-1)))+self.init_feat_proj(feat)
        q=context.unsqueeze(1)+self.step_embedding.weight[:H].unsqueeze(0)
        for block in self.blocks: q=block(q)
        hidden=self.norm(q)
        coarse=self.xy_head(hidden); selected=coarse.argmax(-1)
        residual=self.residual(hidden,selected)
        # Unconstrained residual is supervised; only executable inference clamps.
        unclamped=self.anchors[selected]+residual.float()
        motion=(self.anchors[selected]+residual.float().clamp(-32,32)).clamp(-256,256)
        cumulative=motion.cumsum(1)
        after=(uv0.unsqueeze(1)+cumulative/geom.unsqueeze(1)).clamp(0,1)
        before=torch.cat((uv0.unsqueeze(1),after[:,:-1]),1)
        # FPS conditions on signed raw-count displacement, never placeholder UV.
        rel_before=torch.cat((torch.zeros_like(cumulative[:,:1]),cumulative[:,:-1]),1)/256
        mfeat=torch.cat((motion/256,torch.where(is_fps[:,None,None],rel_before,before),
                         torch.where(is_fps[:,None,None],cumulative/256,after)),-1).to(hidden.dtype)
        raw=self.channel_head(hidden+self.motion_to_button(mfeat)).view(b,H,112,4)
        wheel_logits=self.wheel_head(hidden); raw_text=self.text_head(hidden).squeeze(-1)
        feasible_list=[]; command_list=[]; text_list=[]; text_ok_list=[]; wheel_list=[]; motions=[]
        for t in range(H):
            feasible=torch.ones(b,112,4,device=central.device,dtype=torch.bool)
            feasible[:,:,1]=~pending
            feasible[:,:,2]=~pending & (~held | owned)
            feasible[:,:,3]=~held & ~pending
            feasible[:,:,1:] &= supported.unsqueeze(-1)
            feasible_list.append(feasible)
            ch=raw[:,t].masked_fill(~feasible,-1e4)
            with torch.no_grad():
                choice=ch.argmax(-1)
                ordinary_tap=(choice[:,self.ordinary_indices]==3).any(-1)
                mod_tap=choice[:,self.modifier_indices]==3
                allow=(torch.arange(len(MODIFIERS),device=central.device)[None]==mod_tap.long().argmax(-1)[:,None]) & ~ordinary_tap[:,None]
                decode=feasible.clone(); decode[:,self.modifier_indices,3] &= allow | (~mod_tap.any(-1,keepdim=True)&~ordinary_tap[:,None])
                text_ok=ready & ~held[:,self.modifier_indices].any(-1)
                text=(raw_text[:,t]>0)&text_ok&valid_steps[:,t]
                active=valid_steps[:,t]&~text
                cmd=torch.where(active[:,None],ch.masked_fill(~decode,-1e4).argmax(-1),0)
                # A repeated DOWN does not acquire somebody else's held key.
                acquire=(cmd==1)&~held
                next_held=torch.where(cmd==1,True,torch.where(cmd==2,False,held))&~pending
                next_owned=(owned|acquire)&~((cmd==2)|pending)
                held=torch.where(active[:,None],next_held,held&~pending)
                owned=torch.where(active[:,None],next_owned,owned&~pending)
                # Legal pulses <=50ms finish before the next 50/100ms grid step.
                pending=torch.zeros_like(pending); ready=ready&~text
                command_list.append(cmd); text_list.append(text); text_ok_list.append(text_ok)
                wheel_list.append(torch.where(active,wheel_logits[:,t].argmax(-1)-1,0))
            motions.append(torch.where(active[:,None],motion[:,t],0))
        result=dict(coarse_logits=coarse,selected_anchor=selected,residual=residual,unclamped_motion=unclamped,
                    hidden=hidden,raw_channel_logits=raw,channel_logits=raw.masked_fill(~torch.stack(feasible_list,1),-1e4),
                    feasible=torch.stack(feasible_list,1),commands=torch.stack(command_list,1),motion=torch.stack(motions,1),
                    wheel_logits=wheel_logits,wheel=torch.stack(wheel_list,1),text_commit_gate=raw_text,
                    text_selected=torch.stack(text_list,1),text_feasible=torch.stack(text_ok_list,1),
                    valid_steps=valid_steps,cursor_position_valid=uv_valid,cursor_kind='predicted',
                    ui_goal_valid=uv_valid&~is_fps,
                    residual_clamped=(residual.float().abs()>32).any(-1),range_clamped=(unclamped.abs()>256).any(-1))
        result['cumulative_counts']=result['motion'].cumsum(1)
        result['wp_uv']=(uv0+result['motion'].sum(1)/geom).clamp(0,1)
        return result


class ActionHead(StreamingGraphMixin,nn.Module):
    action_format=ACTION_WIRE_FORMAT
    def __init__(self,cfg=None):
        super().__init__(); self.cfg=cfg or ActionHeadConfig()
        self.state_encoder=ActionStateEncoder(self.cfg)
        self.central_adapter=ActionCentralAdapter(self.cfg.d_center)
        self.decoder=ActionTrajectoryDecoder(self.cfg)

    def forward(self,central,states,valid_steps=None,*,decode_steps=None,central_mask=None,use_cuda_graph=False):
        self._check_stream_graph()
        if central.ndim!=3 or central.size(1)<1 or central.size(2)!=self.cfg.d_center or len(states)!=central.size(0):
            raise ValueError('central [B,N>=1,D] and matching states required')
        if decode_steps is not None and (type(decode_steps) is not int or not 1<=decode_steps<=self.cfg.horizon):
            raise ValueError('invalid decode prefix')
        if valid_steps is None: valid_steps=torch.ones(central.size(0),self.cfg.horizon,device=central.device,dtype=torch.bool)
        if valid_steps.shape!=(central.size(0),self.cfg.horizon) or valid_steps.dtype!=torch.bool:
            raise ValueError('valid_steps must be bool [B,H]')
        enc=self.state_encoder.pack(states); packed=self.decoder.pack_states(states,central.device,central.dtype)
        def run(central,enc,packed,valid_steps):
            return self.decoder(central,self.state_encoder.forward_packed(*enc),packed,valid_steps[:,:decode_steps],decode_steps=decode_steps,central_mask=central_mask)
        if central_mask is not None: return run(central,enc,packed,valid_steps)
        return self._run_stream_graph(('action',decode_steps),run,(central,enc,packed,valid_steps),use_cuda_graph)

    def compute_action_losses(self,central,states,targets,*,valid_steps=None,central_mask=None):
        out=self(central,states,valid_steps,central_mask=central_mask)
        b,H=out['valid_steps'].shape
        shapes=dict(dx=(b,H),dy=(b,H),channels=(b,H,112),wheel=(b,H),text=(b,H),channel_label_mask=(b,H,112),training_capabilities=(b,H,112))
        if set(targets)!=set(shapes) or any(targets[k].shape!=s for k,s in shapes.items()):
            raise ValueError('explicit Action targets and observation masks required')
        for key,lo,hi,integer in (('dx',-256,256,False),('dy',-256,256,False),('channels',0,3,True),('wheel',-1,1,True),('text',0,1,True)):
            x=targets[key]
            if x.dtype==torch.bool or not torch.isfinite(x).all() or not ((x>=lo)&(x<=hi)).all() or (integer and not (x==x.long()).all()):
                raise ValueError('invalid Action target '+key)
        if targets['channel_label_mask'].dtype!=torch.bool or targets['training_capabilities'].dtype!=torch.bool:raise ValueError('bool independent observation/capability masks required')
        mask=out['valid_steps']; physical=mask&~targets['text'].bool()
        gt=torch.stack((targets['dx'],targets['dy']),-1).float()
        anchor=self.decoder.anchor_targets(gt)
        teacher_residual=self.decoder.residual(out['hidden'],anchor).float()
        gt_residual=gt-self.decoder.anchors[anchor]
        coarse=F.cross_entropy(out['coarse_logits'].reshape(-1,81),anchor.flatten(),reduction='none').view(b,H)
        residual=F.smooth_l1_loss(teacher_residual/32,gt_residual/32,reduction='none').mean(-1)
        losses={'coarse':(coarse*physical).sum()/physical.sum().clamp_min(1),
                'residual':(residual*physical).sum()/physical.sum().clamp_min(1)}
        labels=targets['channels'].long()
        observed=targets['channel_label_mask']&physical[:,:,None]
        supervised=observed&targets['training_capabilities']
        # Training deployment is explicitly declared, never inferred from observer masks.
        ce=F.cross_entropy(out['raw_channel_logits'].reshape(-1,4),labels.flatten(),reduction='none').view(b,H,112)
        weight=torch.where(labels==0,1.,self.cfg.event_weight)*supervised
        losses['channels']=((ce*weight).sum((0,1))/weight.sum((0,1)).clamp_min(1)).sum()
        ce=F.cross_entropy(out['wheel_logits'].reshape(-1,3),(targets['wheel'].long()+1).flatten(),reduction='none').view(b,H)
        losses['wheel']=(ce*physical).sum()/physical.sum().clamp_min(1)
        ce=F.binary_cross_entropy_with_logits(out['text_commit_gate'],targets['text'].to(central.dtype),reduction='none')
        text_mask=mask&out['text_feasible']
        losses['text']=(ce*text_mask).sum()/text_mask.sum().clamp_min(1)
        # A derived endpoint: teacher-anchor continuous increments during training,
        # selected-anchor executable increments at inference. No independent goal head.
        predicted=(self.decoder.anchors[anchor]+teacher_residual)*physical[:,:,None]
        cumulative_error=(predicted-gt*physical[:,:,None]).cumsum(1)
        fps=torch.tensor([s.profile=='game_raw_counts' for s in states],device=central.device)
        uv_valid=torch.tensor([s.cursor_position_valid for s in states],device=central.device)
        geom=central.new_tensor([(s.width-1,s.height-1) for s in states]).float()
        uv=central.new_tensor([s.cursor_uv for s in states]).float()
        pred_uv=(uv+(predicted.sum(1)/geom)).clamp(0,1)
        gt_uv=(uv+((gt*physical[:,:,None]).sum(1)/geom)).clamp(0,1)
        ui_err=F.smooth_l1_loss(pred_uv,gt_uv,reduction='none',beta=.05).mean(-1)
        fps_step_err=F.smooth_l1_loss(cumulative_error/256,torch.zeros_like(cumulative_error),reduction='none').mean(-1)
        fps_err=(fps_step_err*physical).sum(-1)/physical.sum(-1).clamp_min(1)
        goal_valid=physical.any(-1)&(fps|uv_valid)
        losses['goal']=(torch.where(fps,fps_err,ui_err)*goal_valid).sum()/goal_valid.sum().clamp_min(1)
        total=sum(v for k,v in losses.items() if k!='goal')+self.cfg.goal_loss_scale*losses['goal']
        return dict(out,loss=total,losses=losses,teacher_anchor=anchor,
                    observed_targets=observed.sum(),supervised_targets=supervised.sum(),
                    masked_capability_targets=(observed&~targets['training_capabilities']).sum(),
                    masked_infeasible_targets=(supervised&~out['feasible'].gather(-1,labels[:,:,:,None]).squeeze(-1)).sum())

    @torch.no_grad()
    def generate_action_chunk(self,central,states,*,commit_prefix=None,valid_steps=None,compile_program=False,
                              prepared_text=None,bindings=None,virtual_executors=None,first_step_only=False,
                              central_mask=None,use_cuda_graph=None):
        k=self.cfg.horizon if commit_prefix is None else commit_prefix
        if type(k) is not int or not 1<=k<=self.cfg.horizon:raise ValueError('invalid commit prefix')
        if first_step_only and k!=1:raise ValueError('first_step_only requires prefix1')
        for values in (bindings,prepared_text,virtual_executors):
            if values is not None and len(values)!=len(states):raise ValueError('per-row metadata mismatch')
        # A text-ready observation must still validate payloads across the full plan.
        short_decode = first_step_only and not any(state.text_ready and state.text_focus for state in states)
        out=self(central,states,valid_steps,decode_steps=1 if short_decode else None,central_mask=central_mask,use_cuda_graph=use_cuda_graph)
        H=out['valid_steps'].size(1)
        decoded=torch.cat((out['motion'],out['commands'].float(),out['wheel'][:,:,None].float(),
                           out['text_selected'][:,:,None].float(),out['valid_steps'][:,:,None].float()),-1).cpu().tolist()
        chunks=[]; programs=[]
        for row,s in enumerate(states):
            meta=dict(bindings[row]) if bindings is not None else {}
            default_motion=MotionSpec() if s.profile=='ui_client_px' else None
            motion=meta.pop('motion',default_motion)
            if motion is None:raise ValueError('FPS requires an explicit raw-count transform MotionSpec')
            if not isinstance(motion,MotionSpec) or motion.profile!=s.profile or tuple(motion.axis_range)!=(256.,256.):raise ValueError('state/motion profile or fixed axis-range mismatch')
            steps=[]; payload_used=False
            for t,values in enumerate(decoded[row]):
                text=None
                if values[115]:
                    if prepared_text is None or prepared_text[row] is None or payload_used:raise ValueError('TEXT_COMMIT requires one prepared payload')
                    text=prepared_text[row];payload_used=True
                steps.append(ActionStep(str(t),t*self.cfg.step_ms,values[0],values[1],tuple(int(x) for x in values[2:114]),int(values[114]),text,'STATE' if values[116] else 'PAD'))
            cid=meta.pop('chunk_id','proposal-'+uuid4().hex)
            chunk=ActionChunk(cid,tuple(steps),k,profile=s.profile,motion=motion,capabilities=s.supported,dt_ms=self.cfg.step_ms,**meta)
            chunks.append(chunk)
            if compile_program:
                ex=virtual_executors[row] if virtual_executors is not None else create_executor(motion=motion,state=s,source=chunk.source,target=chunk.target,obs_id=chunk.obs_id,lease_until_ms=chunk.lease_until_ms,pulse_ms=self.cfg.pulse_ms,allowed=s.supported)
                before=len(ex.history);ex.submit(chunk);ex.advance(chunk.start_ms+steps[k-1].offset_ms+self.cfg.pulse_ms)
                programs.append(tuple(ex.history[before:]))
        out['chunks']=chunks;out['commit_mask']=out['valid_steps']&(torch.arange(H,device=central.device)<k)
        if compile_program:out['programs']=programs
        return out
