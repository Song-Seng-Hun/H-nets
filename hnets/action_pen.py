"""Opt-in pen8 wrapper around the unchanged112ch HierarchicalActionHead.

Mouse factory returns the existing model object; no added parameters, kernels,
wire fields or RNG draws. Pen mode is a separately trained adapter, not native
PT_PEN support. The central1024 representation is unchanged.
"""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from .action_devices import PenValues,NO_PEN,PEN_ENABLED,bits

@dataclass(frozen=True)
class PenActionState:
    kbm:object
    pen:PenValues=PenValues()
    observed:tuple=NO_PEN
    def __post_init__(self):bits(self.observed,8)

class PenActionAdapter(nn.Module):
    def __init__(self,base,*,capabilities=PEN_ENABLED):
        super().__init__();bits(capabilities,8);self.base=base;self.pen_capabilities=capabilities
        self.pen_in=nn.Linear(8,base.input_proj.in_features,bias=False)
        self.pen_head=nn.Linear(base.cfg.d_lv1,8)
        nn.init.zeros_(self.pen_in.weight)
    @property
    def cfg(self):return self.base.cfg
    @property
    def anchors(self):return self.base.anchors
    @property
    def anchor_half(self):return self.base.anchor_half
    @property
    def residual_head(self):return self.base.residual_head
    @property
    def anchor_embedding(self):return self.base.anchor_embedding
    def initial_state(self,*a,**kw):return self.base.initial_state(*a,**kw)
    def clear_cuda_graphs(self):self.base.clear_cuda_graphs()
    def cuda_graph_stats(self):return self.base.cuda_graph_stats()
    def pack(self,states,committed_steps):
        wrapped=[s if isinstance(s,PenActionState) else PenActionState(s) for s in states]
        features,legal=self.base.pack([s.kbm for s in wrapped],committed_steps)
        values=torch.tensor([s.pen.normalized(tuple(a and b for a,b in zip(s.observed,self.pen_capabilities))) for s in wrapped],device=features.device,dtype=features.dtype).unsqueeze(1)
        features=features+self.pen_in(values)
        caps=torch.tensor(self.pen_capabilities,device=features.device,dtype=torch.bool).expand(len(states),8)
        return features,(*legal,caps)
    def encode_step(self,*a,**kw):return self.base.encode_step(*a,**kw)
    def readout_step(self,*args,**kwargs):
        out,state=self.base.readout_step(*args,**kwargs)
        mask=args[4][-1]&args[2][0][2][:,None];raw=self.pen_head(out['hidden'][:,0]);values=torch.cat((raw[:,:1].sigmoid(),raw[:,1:3].tanh(),raw[:,3:4].sigmoid(),(raw[:,4:]>0).to(raw.dtype)),1)
        values=values*mask
        # Contact cannot be produced outside tracking range.
        contact=values[:,4]*values[:,5]
        values=torch.cat((values[:,:1]*contact[:,None],values[:,1:4]*values[:,5:6],contact[:,None],values[:,5:]),1)
        return dict(out,pen_values=values*mask,pen_logits=raw,pen_mask=mask),state
    def forward(self,memory,states,committed_steps,state=None,valid=None,*,use_cuda_graph=False):
        features,legal=self.pack(states,committed_steps)
        if state is None:state=self.initial_state(len(states))
        if valid is None:valid=torch.ones(len(states),device=features.device,dtype=torch.bool)
        z,emitted,tickets,encoded=self.encode_step(features,state,valid,use_cuda_graph=use_cuda_graph)
        out,new=self.readout_step(memory,z,tickets,encoded,legal,use_cuda_graph=use_cuda_graph)
        return dict(out,emitted=emitted,state=new,encoded=z)
    def materialize(self,out,states,**kwargs):return self.base.materialize(out,[s.kbm if isinstance(s,PenActionState) else s for s in states],**kwargs)

def with_pen_adapter(action_model,*,pen_enabled=False):
    if type(pen_enabled) is not bool:raise ValueError('explicit pen_enabled boolean required')
    return PenActionAdapter(action_model) if pen_enabled else action_model

def pen_loss(out,targets,observed):
    if targets.shape!=out['pen_logits'].shape or observed.shape!=targets.shape or observed.dtype!=torch.bool:raise ValueError('pen targets/mask require matching Bx8')
    if not torch.isfinite(targets).all():raise ValueError('finite pen targets required')
    lo=targets.new_tensor([0,-1,-1,0,0,0,0,0]);hi=targets.new_ones(8)
    if ((targets<lo)|(targets>hi)).any() or ((targets[:,4:]!=0)&(targets[:,4:]!=1)).any():raise ValueError('pen target bounds/flags mismatch')
    mask=observed&out['pen_mask'];raw=out['pen_logits']
    pred=torch.cat((raw[:,:1].sigmoid(),raw[:,1:3].tanh(),raw[:,3:4].sigmoid()),1)
    error=(pred-targets[:,:4]).abs();rotation=torch.minimum(error[:,3:4],1-error[:,3:4])
    continuous=torch.cat((error[:,:3],rotation),1).square()
    flags=F.binary_cross_entropy_with_logits(raw[:,4:],targets[:,4:],reduction='none')
    return (torch.cat((continuous,flags),1)*mask).sum()/mask.sum().clamp_min(1)

class OuterActionSession:
    """Only owns outer Action state. Central memory is an explicit caller input."""
    schema_id='kbm_pen-v1'
    def __init__(self,model,*,reset_callback=None):
        self.model=model;self.central_dim=model.cfg.d_lv3;self.state=None;self.reset_callback=reset_callback
    def reset(self):
        self.state=self.model.initial_state()
        if self.reset_callback is not None:self.reset_callback(self.state)
    def decode(self,memory,states,committed_steps):
        if self.state is None:self.reset()
        out=self.model(memory,states,committed_steps,self.state)
        self.state=out['state'];return out
