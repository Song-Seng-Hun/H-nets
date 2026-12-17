"""Causal hierarchical Action head."""
from hnets.action_registry import ACTION_WIRE_FORMAT
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from .model import RMSNorm
from .stream_accel import StreamingGraphMixin
from .fixed_hierarchy import CausalLevel,level_state,encode_hierarchy,decode_hierarchy,memory_context
from .action_head import ActionTrajectoryDecoder
from .action import ActionState,ActionStep,ActionChunk,MotionSpec
from .action_registry import PHYSICAL_MODIFIERS
from .action_codec import KINDS


@dataclass(frozen=True)
class HierarchicalActionConfig:
    d_lv1:int=384
    d_lv2:int=768
    d_lv3:int=1024
    enc_layers:tuple=(1,1)
    dec_layers:tuple=(1,1)
    head_dim:int=64
    step_ms:int=50
    motion_axis_range:tuple=(256.0,256.0)
    anchor_layout:str="uniform9"
    def __post_init__(self):
        if not isinstance(self.motion_axis_range,tuple) or len(self.motion_axis_range)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) or not 0<v<=2**20 for v in self.motion_axis_range):raise ValueError('positive finite MotionSpec axis ranges required')
        if self.anchor_layout not in ('uniform9','multiscale13'):raise ValueError('unknown anchor layout')
        if any(type(d) is not int or d<1 or d%self.head_dim for d in (self.d_lv1,self.d_lv2,self.d_lv3)):raise ValueError('positive head-aligned hierarchy dimensions required')
        if self.enc_layers not in ((1,1),(2,2)) or self.dec_layers not in ((1,1),(2,2)) or self.step_ms!=50:raise ValueError('v3 supports declared1+1/2+2 depth and50ms microsteps')


class HierarchicalActionHead(StreamingGraphMixin,nn.Module):
    model_variant='action-v3'
    action_format=ACTION_WIRE_FORMAT
    def __init__(self,cfg=None):
        super().__init__();self.cfg=cfg or HierarchicalActionConfig();c=self.cfg
        self.input_proj=nn.Linear(687+len(KINDS),c.d_lv1);self.input_norm=RMSNorm(c.d_lv1)
        self.levels=nn.ModuleList(CausalLevel(d,u,e,f,c.head_dim) for d,u,e,f in zip((c.d_lv1,c.d_lv2),(c.d_lv2,c.d_lv3),c.enc_layers,c.dec_layers))
        count=81 if c.anchor_layout=='uniform9' else 169
        self.xy_head=nn.Linear(c.d_lv1,count);self.anchor_embedding=nn.Embedding(count,32)
        self.residual_head=nn.Linear(c.d_lv1+32,2);self.channel_head=nn.Linear(c.d_lv1,448);self.wheel_head=nn.Linear(c.d_lv1,3)
        axis=torch.linspace(-1,1,9) if c.anchor_layout=='uniform9' else torch.tensor([-1.,-2/3,-5/12,-1/4,-1/8,-1/24,0.,1/24,1/8,1/4,5/12,2/3,1.])
        rx,ry=c.motion_axis_range;x,y=torch.meshgrid(axis*rx,axis*ry,indexing='ij')
        self.register_buffer('anchors',torch.stack((x.flatten(),y.flatten()),-1))
        def cell_half(knots):
            gaps=knots.diff()/2
            half=torch.maximum(torch.cat((gaps[:1],gaps)),torch.cat((gaps,gaps[-1:])))
            return torch.nextafter(half,torch.full_like(half,float('inf'))) if c.anchor_layout=='multiscale13' else half
        hx,hy=torch.meshgrid(cell_half(axis*rx),cell_half(axis*ry),indexing='ij')
        # Derived buffers stay out of legacy checkpoints; no new RNG draws.
        self.register_buffer('anchor_half',torch.stack((hx.flatten(),hy.flatten()),-1),persistent=False)
        self.register_buffer('axis_range',torch.tensor((rx,ry)),persistent=False)
        self.register_buffer('modifiers',torch.tensor(PHYSICAL_MODIFIERS),persistent=False)
        self.register_buffer('ordinary',torch.tensor([i for i in range(112) if i not in PHYSICAL_MODIFIERS]),persistent=False)

    def initial_state(self,batch=1,*,device=None,dtype=None):
        p=self.input_proj.weight;device=p.device if device is None else device
        dtype=(torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else p.dtype) if dtype is None else dtype
        return tuple(level_state(m,batch,device,dtype) for m in self.levels)

    def pack(self,states,committed_steps):
        if len(states)!=len(committed_steps) or not states or any(type(s) is not ActionState for s in states) or any(type(s) is not ActionStep for s in committed_steps):raise ValueError('explicit v2 state and committed past microstep required')
        rows=[];rx,ry=self.cfg.motion_axis_range
        for s,a in zip(states,committed_steps):
            uv=s.cursor_uv if s.cursor_position_valid else (0.,0.)
            cursor=(*uv,float(s.cursor_visible),float(s.cursor_position_valid),float(s.cursor_kind=='predicted'),s.width/rx,s.height/ry)
            commands=[float(v==k) for v in a.commands for k in range(4)]
            rows.append((*s.held,*s.pending_tap,*cursor,s.last_executed[0]/rx,s.last_executed[1]/ry,s.last_executed[2],min(s.dt,10.)/10.,float(s.profile=='game_raw_counts'),*(float(s.kind==kind) for kind in KINDS),*commands,a.dx/rx,a.dy/ry,float(a.wheel_y)))
        p=self.input_proj.weight;features=torch.tensor(rows,device=p.device,dtype=p.dtype).unsqueeze(1)
        legal=ActionTrajectoryDecoder.pack_states(self,states,p.device,p.dtype)
        return features,legal

    def _encode(self,features,state,valid):
        x=self.input_norm(self.input_proj(features))
        return encode_hierarchy(self.levels,x,state,valid)

    def encode_step(self,features,state,valid,*,use_cuda_graph=None):
        return self._run_stream_graph('v3_encode',self._encode,(features,state,valid),use_cuda_graph)

    def _readout(self,memory,z,tickets,state,legal,fresh_memory=None):
        h,new=decode_hierarchy(self.levels,memory_context(z,memory),tickets,state)
        if fresh_memory is not None:
            fresh=memory_context(z,fresh_memory)-z
            h=h+self.levels[0].down_proj(self.levels[1].down_proj(fresh))
        coarse=self.xy_head(h);anchor=coarse.argmax(-1)
        residual=self.residual_head(torch.cat((h,self.anchor_embedding(anchor)),-1))
        half=self.anchor_half[anchor]
        bounded=torch.maximum(torch.minimum(residual.float(),half),-half)
        motion=torch.maximum(torch.minimum(self.anchors[anchor]+bounded,self.axis_range),-self.axis_range)
        raw=self.channel_head(h).reshape(h.size(0),112,4);wheel=self.wheel_head(h)
        held,pending,owned,supported,*_=legal
        feasible=torch.ones_like(raw,dtype=torch.bool)
        feasible[:,:,1]=~pending;feasible[:,:,2]=~pending&(~held|owned);feasible[:,:,3]=~held&~pending
        feasible[:,:,1:] &= supported.unsqueeze(-1)
        choice=raw.masked_fill(~feasible,-1e4).argmax(-1)
        ordinary_tap=(choice[:,self.ordinary]==3).any(-1);mod_tap=choice[:,self.modifiers]==3
        first=F.one_hot(mod_tap.long().argmax(-1),len(PHYSICAL_MODIFIERS)).bool()
        allow=(first&~ordinary_tap[:,None])|(~mod_tap.any(-1,keepdim=True)&~ordinary_tap[:,None])
        feasible[:,self.modifiers,3] &= allow
        active=tickets[0][2]
        commands=torch.where(active[:,None],raw.masked_fill(~feasible,-1e4).argmax(-1),0)
        motion=motion*active.reshape(-1,1,1).to(motion.dtype)
        return dict(hidden=h,coarse_logits=coarse,residual=residual,raw_channel_logits=raw,
                    feasible=feasible,commands=commands,motion=motion,wheel_logits=wheel,
                    wheel=torch.where(active,wheel[:,0].argmax(-1)-1,0)),new

    def readout_step(self,memory,z,tickets,state,legal,*,use_cuda_graph=None,fresh_memory=None):
        return self._run_stream_graph('v3_readout',self._readout,(memory,z,tickets,state,legal,fresh_memory),use_cuda_graph)

    def forward(self,memory,states,committed_steps,state=None,valid=None,*,use_cuda_graph=False):
        features,legal=self.pack(states,committed_steps)
        if state is None:state=self.initial_state(len(states))
        if valid is None:valid=torch.ones(len(states),device=features.device,dtype=torch.bool)
        z,emitted,tickets,encoded=self.encode_step(features,state,valid,use_cuda_graph=use_cuda_graph)
        out,new=self.readout_step(memory,z,tickets,encoded,legal,use_cuda_graph=use_cuda_graph)
        return dict(out,emitted=emitted,state=new,encoded=z)

    def materialize(self,out,states,*,motion=None,chunk_id='v3'):
        motion=motion or MotionSpec()
        if tuple(motion.axis_range)!=tuple(self.cfg.motion_axis_range) or any(s.profile!=motion.profile for s in states):raise ValueError('explicit matching Action MotionSpec required')
        rows=torch.cat((out['motion'][:,0],out['wheel'].unsqueeze(-1),out['commands']),-1).detach().cpu().tolist()
        return [ActionChunk(f'{chunk_id}:{i}',(ActionStep(step_id=f'{i}:0',offset_ms=0,dx=r[0],dy=r[1],wheel_y=int(r[2]),commands=tuple(map(int,r[3:]))),),1,profile=s.profile,motion=motion,capabilities=s.supported) for i,(r,s) in enumerate(zip(rows,states))]
