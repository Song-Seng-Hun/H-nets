"""Opt-in action trajectory decoder; no environment or OS input dependency.

Training and generation share the same predicted-feedback rollout. This module
does not train the text payload generator, measure a real cursor, or grant input
authority. Compile generated proposals with the CPU codec before any executor.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence
from uuid import uuid4
import torch
from torch import nn
from torch.nn import functional as F

from hnets.model import RMSNorm, _stream_center
from hnets.action_codec import (
    ActionState, ActionStep, ActionChunk, VirtualExecutor, MOTION, ZERO,
    MODIFIERS, PROFILE, KINDS,
)


@dataclass(frozen=True)
class ActionHNetConfig:
    d_center: int = 1024
    hidden_dim: int = 256
    horizon: int = 8
    step_ms: int = 50
    pulse_ms: int = 40
    profiles: tuple = (PROFILE,)
    event_weight: float = 2.0
    keep_weight: float = 1.0
    motion_loss_scale: float = 1.0
    channel_loss_scale: float = 1.0
    wheel_loss_scale: float = 1.0
    text_loss_scale: float = 1.0

    def __post_init__(self):
        if not 4<=self.horizon<=8 or self.step_ms not in (50,100):
            raise ValueError('v0.1 supports H=4..8 and 10/20Hz')
        if not 30<=self.pulse_ms<=50 or self.d_center<1 or self.hidden_dim<1:
            raise ValueError('invalid model dimensions/pulse')
        if not 1<=self.event_weight<=10 or not 1<=self.keep_weight<=10:
            raise ValueError('event/keep weights must be bounded in [1,10]')
        if not self.profiles or len(set(self.profiles))!=len(self.profiles):
            raise ValueError('unique profiles required')
        scales=(self.motion_loss_scale,self.channel_loss_scale,self.wheel_loss_scale,self.text_loss_scale)
        if any(not 0<=s<=10 for s in scales):
            raise ValueError('loss scales must lie in [0,10]')


class ActionStateEncoder(nn.Module):
    """Group-scaled chunk-start snapshot -> one central-width state token.

    PAD/IDLE are input symbols, not target validity masks. A missing previous
    action slot may condition a valid next prediction; target PAD still has zero
    loss. This distinction lets both learned vectors receive useful gradients.
    """
    def __init__(self, cfg: ActionHNetConfig):
        super().__init__()
        self.cfg=cfg
        d=cfg.d_center
        self.cursor=nn.Linear(7,d)
        self.hands=nn.Linear(126,d,bias=False)
        self.history=nn.Linear(4,d)
        self.profile=nn.Embedding(len(cfg.profiles),d)
        self.kind=nn.Embedding(len(KINDS),d)
        self.ACTION_PAD=nn.Parameter(torch.randn(d)*.02)
        self.ACTION_IDLE=nn.Parameter(torch.randn(d)*.02)
        self.norm=RMSNorm(d)

    def forward(self, states: Sequence[ActionState]) -> torch.Tensor:
        if not states: raise ValueError('empty state batch')
        dev=self.ACTION_PAD.device; dtype=self.ACTION_PAD.dtype
        cursor=[]; hands=[]; history=[]; profiles=[]; kinds=[]
        for s in states:
            if s.profile not in self.cfg.profiles: raise ValueError('unregistered action profile')
            uv=s.cursor_uv if s.cursor_position_valid else (0.,0.)
            cursor.append((*uv,float(s.cursor_visible),float(s.cursor_position_valid),float(s.cursor_kind=='predicted'),s.width/256,s.height/256))
            hands.append(tuple(float(x) for x in s.held+s.pending_tap))
            history.append((s.last_executed[0]/256,s.last_executed[1]/256,s.last_executed[2],min(s.dt,10.)/10.))
            profiles.append(self.cfg.profiles.index(s.profile)); kinds.append(KINDS.index(s.kind))
        x=self.cursor(torch.tensor(cursor,device=dev,dtype=dtype))
        x=x+self.hands(torch.tensor(hands,device=dev,dtype=dtype))/(126**.5)
        x=x+self.history(torch.tensor(history,device=dev,dtype=dtype))
        x=x+self.profile(torch.tensor(profiles,device=dev))+self.kind(torch.tensor(kinds,device=dev))
        # Feature context remains available for missing/idle symbols; no 0-vector alias.
        kinds_t=torch.tensor(kinds,device=dev)
        x=x+(kinds_t==KINDS.index('PAD')).unsqueeze(-1)*self.ACTION_PAD
        x=x+(kinds_t==KINDS.index('IDLE')).unsqueeze(-1)*self.ACTION_IDLE
        return self.norm(x).unsqueeze(1)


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


class ActionTrajectoryDecoder(nn.Module):
    """Small recurrent expansion of ONE central chunk, with parallel field heads.

    Recurrent feedback uses detached decoded predictions in both train and eval.
    There is no teacher forcing of future cursor or future observed held state.
    This is not a trained policy; returned motion/state estimates are predictions.
    """
    def __init__(self, cfg: ActionHNetConfig):
        super().__init__()
        self.cfg=cfg
        d,h=cfg.d_center,cfg.hidden_dim
        self.condition=nn.Linear(2*d,h)
        self.feedback=nn.Linear(131,h)
        self.step_embedding=nn.Embedding(cfg.horizon,h)
        self.cell=nn.GRUCell(h,h)
        self.norm=RMSNorm(h)
        self.dx_head=nn.Linear(h,33)
        self.dy_head=nn.Linear(h,33)
        self.channel_head=nn.Linear(h,63*4)
        self.wheel_head=nn.Linear(h,3)
        self.text_head=nn.Linear(h,1)
        self.register_buffer('motion_values',torch.tensor(MOTION.values,dtype=torch.float32))

    def forward(self, central, state_token, states, valid_steps=None, *, decode_steps=None):
        b=central.size(0); cfg=self.cfg; H=cfg.horizon
        if central.shape!=(b,1,cfg.d_center) or state_token.shape!=central.shape or len(states)!=b:
            raise ValueError('one central chunk and ActionState per batch row required')
        dev,dtype=central.device,central.dtype
        if valid_steps is None: valid_steps=torch.ones(b,H,device=dev,dtype=torch.bool)
        if valid_steps.shape!=(b,H) or valid_steps.dtype!=torch.bool:
            raise ValueError('valid_steps must be bool [B,H]')
        if decode_steps is not None:
            if type(decode_steps) is not int or not 1<=decode_steps<=H: raise ValueError('invalid decode prefix')
            H=decode_steps;valid_steps=valid_steps[:,:H]
        held=torch.tensor([s.held for s in states],device=dev,dtype=torch.bool)
        owned=torch.tensor([s.owned for s in states],device=dev,dtype=torch.bool)
        pending=torch.tensor([s.pending_tap for s in states],device=dev,dtype=torch.bool)
        supported=torch.tensor([s.supported for s in states],device=dev,dtype=torch.bool)
        uv=torch.tensor([s.cursor_uv if s.cursor_position_valid else (0.,0.) for s in states],device=dev,dtype=dtype)
        # Pixel-centre UV convention: u=x/(width-1), v=y/(height-1).
        geom=torch.tensor([(s.width-1,s.height-1) for s in states],device=dev,dtype=dtype)
        uv_valid=torch.tensor([s.cursor_position_valid for s in states],device=dev,dtype=torch.bool)
        ready=torch.tensor([s.text_ready and s.text_focus and not s.ime_preedit for s in states],device=dev,dtype=torch.bool)
        last=torch.tensor([s.last_executed for s in states],device=dev,dtype=dtype)
        context=torch.tanh(self.condition(torch.cat([central[:,0],state_token[:,0]],-1)))
        hidden=context
        outputs={k:[] for k in ('dx_logits','dy_logits','channel_logits','wheel_logits','text_commit_gate',
            'commands','dx_ids','dy_ids','wheel','text_selected','motion','cursor_before','cursor_after','feasible','text_feasible')}
        for t in range(H):
            active=valid_steps[:,t]
            features=torch.cat([uv,held.to(dtype),pending.to(dtype),last/last.new_tensor([256.,256.,1.])],-1)
            inp=self.feedback(features)+context+self.step_embedding.weight[t]
            hidden=self.cell(inp,hidden)
            h=self.norm(hidden)
            dx,dy=self.dx_head(h),self.dy_head(h)
            channels=self.channel_head(h).view(b,63,4)
            feasible=torch.ones(b,63,4,device=dev,dtype=torch.bool)
            feasible[:,:,3]=~held & ~pending
            feasible[:,:,1]=~pending
            feasible[:,:,2]=~held | owned
            feasible[:,:,1:] &= supported.unsqueeze(-1)
            channels=channels.masked_fill(~feasible,-1e4)
            # Keep physical `feasible` intact for loss masking so all 6 standalone
            # modifier taps stay trainable; resolve multi-tap chords only at decode.
            with torch.no_grad():
                choice=channels.argmax(-1)
                ordinary=[i for i in range(63) if i not in MODIFIERS]
                ordinary_tap=(choice[:,ordinary]==3).any(-1)
                modifier_taps=choice[:,MODIFIERS]==3
                first=modifier_taps.long().argmax(-1)
                allow=(torch.arange(len(MODIFIERS),device=dev).unsqueeze(0)==first.unsqueeze(-1)) & ~ordinary_tap.unsqueeze(-1)
                decode_feasible=feasible.clone()
                decode_feasible[:,MODIFIERS,3] &= allow | (~modifier_taps.any(-1,keepdim=True) & ~ordinary_tap.unsqueeze(-1))
                decode_channels=channels.masked_fill(~decode_feasible,-1e4)
            wheel=self.wheel_head(h)
            text_ok=ready & ~held[:,MODIFIERS].any(-1)
            text=self.text_head(h).squeeze(-1).masked_fill(~text_ok,-1e4)
            with torch.no_grad():
                text_choice=(text>0)&active
                ready=ready & ~text_choice
                cmd=decode_channels.argmax(-1)
                cmd=torch.where((active & ~text_choice).unsqueeze(-1),cmd,torch.zeros_like(cmd))
                xi=dx.argmax(-1); yi=dy.argmax(-1); wi=wheel.argmax(-1)-1
                xi=torch.where(active & ~text_choice,xi,torch.full_like(xi,ZERO))
                yi=torch.where(active & ~text_choice,yi,torch.full_like(yi,ZERO))
                wi=torch.where(active & ~text_choice,wi,torch.zeros_like(wi))
                motion=torch.stack([self.motion_values[xi],self.motion_values[yi]],-1).to(dtype)
                before=uv.clone()
                after=(uv+motion/geom).clamp(0,1)
                uv=torch.where(uv_valid.unsqueeze(-1),after,uv)
                next_held=torch.where(cmd==1,True,torch.where(cmd==2,False,held))
                # Pulse <= step interval: pending and newly emitted taps complete
                # before the next step. Existing long holds retain state.
                next_held=torch.where(pending,False,next_held)
                next_owned=torch.where(cmd==1,True,torch.where((cmd==2)|pending,False,owned))
                # Time still advances through a PAD slot; cleanup does not wait
                # for another valid policy prediction.
                held=torch.where(active.unsqueeze(-1),next_held,held & ~pending)
                owned=torch.where(active.unsqueeze(-1),next_owned,owned & ~pending)
                pending=torch.zeros_like(pending)
                applied=torch.where(uv_valid.unsqueeze(-1),(uv-before)*geom,motion)
                last=torch.where(active.unsqueeze(-1),torch.cat([applied,wi.unsqueeze(-1).to(dtype)],-1),last)
            values=(dx,dy,channels,wheel,text,cmd,xi,yi,wi,text_choice,motion,before,uv.clone(),feasible,text_ok)
            for k,value in zip(outputs,values): outputs[k].append(value)
        result={k:torch.stack(v,dim=1) for k,v in outputs.items()}
        result['valid_steps']=valid_steps
        result['cursor_kind']='predicted'
        result['cursor_position_valid']=uv_valid
        return result


class ActionHNet(nn.Module):
    def __init__(self, cfg: Optional[ActionHNetConfig]=None):
        super().__init__()
        self.cfg=cfg or ActionHNetConfig()
        self.state_encoder=ActionStateEncoder(self.cfg)
        self.central_adapter=ActionCentralAdapter(self.cfg.d_center)
        self.decoder=ActionTrajectoryDecoder(self.cfg)

    def forward(self, central, states, valid_steps=None, *, decode_steps=None):
        return self.decoder(central,self.state_encoder(states),states,valid_steps,decode_steps=decode_steps)

    def compute_action_losses(self, central, states, targets, *, valid_steps=None):
        out=self(central,states,valid_steps)
        mask=out['valid_steps']; b,H=mask.shape
        expected={'dx':(b,H),'dy':(b,H),'channels':(b,H,63),'wheel':(b,H),'text':(b,H)}
        if set(targets)!=set(expected) or any(targets[k].shape!=shape for k,shape in expected.items()):
            raise ValueError('invalid target fields/shapes')
        # Validate once at training boundary, including padding labels.
        for k,lo,hi in (('dx',0,32),('dy',0,32),('channels',0,3),('wheel',-1,1),('text',0,1)):
            x=targets[k]
            if not torch.isfinite(x).all() or not ((x>=lo)&(x<=hi)&(x==x.long())).all():
                raise ValueError('invalid target range: '+k)
        losses={}
        # Targets that cannot occur in the predicted context are explicitly masked.
        physical=mask & ~(targets['text'].bool())
        for k in ('dx','dy'):
            ce=F.cross_entropy(out[k+'_logits'].reshape(-1,33),targets[k].long().reshape(-1),reduction='none').view(b,H)
            losses[k]=(ce*physical).sum()/physical.sum().clamp_min(1)
        labels=targets['channels'].long()
        feasible=out['feasible'].gather(-1,labels.unsqueeze(-1)).squeeze(-1)
        supported=torch.tensor([s.supported for s in states],device=central.device)
        cm=physical.unsqueeze(-1)&feasible&supported.unsqueeze(1)
        ce=F.cross_entropy(out['channel_logits'].reshape(-1,4),labels.reshape(-1),reduction='none').view(b,H,63)
        weight=torch.where(labels==0,self.cfg.keep_weight,self.cfg.event_weight)*cm
        per_channel=(ce*weight).sum((0,1))/weight.sum((0,1)).clamp_min(1)
        active_channels=cm.any(0).any(0)
        losses['channels']=(per_channel*active_channels).sum()/active_channels.sum().clamp_min(1)
        ce=F.cross_entropy(out['wheel_logits'].reshape(-1,3),(targets['wheel'].long()+1).reshape(-1),reduction='none').view(b,H)
        losses['wheel']=(ce*physical).sum()/physical.sum().clamp_min(1)
        tm=mask & out['text_feasible']
        ce=F.binary_cross_entropy_with_logits(out['text_commit_gate'],targets['text'].to(central.dtype),reduction='none')
        losses['text']=(ce*tm).sum()/tm.sum().clamp_min(1)
        total=self.cfg.motion_loss_scale*(losses['dx']+losses['dy'])/2
        total=total+self.cfg.channel_loss_scale*losses['channels']+self.cfg.wheel_loss_scale*losses['wheel']+self.cfg.text_loss_scale*losses['text']
        masked_infeasible=(physical.unsqueeze(-1)&supported.unsqueeze(1)&~feasible).sum()
        return dict(out,loss=total,losses=losses,masked_infeasible_targets=masked_infeasible)

    @torch.no_grad()
    def generate_action_chunk(self, central, states, *, commit_prefix=None, valid_steps=None,
                              compile_program=False, prepared_text=None, bindings=None,virtual_executors=None, first_step_only=False):
        """Generate the native full horizon by default.
        first_step_only with commit_prefix=1 returns prefix-sized tensors/chunks.
        Text-ready rows use the full rollout to preserve future payload checks.
        """
        for values in (prepared_text,bindings,virtual_executors):
            if values is not None and len(values)!=len(states): raise ValueError('per-row metadata size mismatch')
        if first_step_only and commit_prefix!=1: raise ValueError('first_step_only requires commit_prefix=1')
        # Prefix-only tensors/chunk are opt-in. Text-ready rows retain the full
        # native rollout so future payload validation cannot be skipped.
        prefix=first_step_only and not any(s.text_ready and s.text_focus and not s.ime_preedit for s in states)
        out=self(central,states,valid_steps,decode_steps=1 if prefix else None)
        H=out['valid_steps'].size(1)
        k=self.cfg.horizon if commit_prefix is None else commit_prefix
        if type(k) is not int or not 1<=k<=self.cfg.horizon: raise ValueError('invalid commit prefix')
        out['commit_mask']=out['valid_steps'] & (torch.arange(H,device=central.device)<k)
        chunks=[]; programs=[]
        for row,s in enumerate(states):
            meta=dict(bindings[row]) if bindings is not None else {}
            start=meta.get('start_ms',0)
            steps=[]
            payload_used=False
            for t in range(H):
                text=None
                if bool(out['text_selected'][row,t]):
                    if prepared_text is None or prepared_text[row] is None:
                        raise ValueError('TEXT_COMMIT selected without prepared payload')
                    if payload_used: raise ValueError('one prepared text transaction per chunk')
                    text=prepared_text[row]; payload_used=True
                steps.append(ActionStep(str(t),t*self.cfg.step_ms,
                    int(out['dx_ids'][row,t]),int(out['dy_ids'][row,t]),
                    tuple(out['commands'][row,t].tolist()),int(out['wheel'][row,t]),text,
                    'STATE' if bool(out['valid_steps'][row,t]) else 'PAD'))
            cid=meta.pop('chunk_id','proposal-'+uuid4().hex)
            profile=meta.pop('profile',s.profile)
            if profile!=s.profile: raise ValueError('state/chunk profile mismatch')
            chunk=ActionChunk(cid,tuple(steps),k,profile=profile,**meta)
            chunks.append(chunk)
            if compile_program:
                # Explicit opt-in dry-run; never injects or claims observed effects.
                if virtual_executors is None:
                    ex=VirtualExecutor(state=s,source=chunk.source,target=chunk.target,obs_id=chunk.obs_id,
                        profile=chunk.profile,lease_until_ms=chunk.lease_until_ms,pulse_ms=self.cfg.pulse_ms,
                        allowed=s.supported,text_focus=s.text_focus)
                else:
                    ex=virtual_executors[row]
                    if tuple(ex.held)!=s.held or tuple(ex.owned)!=s.owned or tuple(i in ex._pending for i in range(63))!=s.pending_tap:
                        raise ValueError('state is stale relative to virtual executor')
                    if ex.pulse_ms!=self.cfg.pulse_ms: raise ValueError('pulse profile mismatch')
                before=len(ex.history)
                ex.submit(chunk)
                ex.advance(start+steps[k-1].offset_ms+self.cfg.pulse_ms)
                programs.append(tuple(ex.history[before:]))
        out['chunks']=chunks
        if compile_program: out['programs']=programs
        return out
