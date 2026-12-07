"""Functional fixed-shape causal H-Net steps; existing GDN math and weights.

Raw input masks freeze ALL recurrent state. Python handles shapes/config only.
No device scalar extraction, data-dependent slicing or graph owner here.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .model import GDN2Block,RMSNorm,DynamicChunkRouter,OddResidualLift,HeadwiseDechunk,_stream_stack,softcap


def select_state(new,old,valid):
    if torch.is_tensor(new):
        return torch.where(valid.reshape(valid.shape[0],*([1]*(new.ndim-1))),new,old)
    if isinstance(new,dict):return {k:select_state(v,old[k],valid) for k,v in new.items()}
    if isinstance(new,tuple):return tuple(select_state(a,b,valid) for a,b in zip(new,old))
    if new is None:return None
    raise TypeError('fixed stream state must contain tensors/containers/None')


def stack_state(blocks,batch,device,dtype):
    out=[]
    for block in blocks:
        m=block.gdn;d=m.dim;k=m.head_dim;h=m.n_heads
        mix=dict(S=torch.zeros(batch,h,k,k,device=device,dtype=torch.float32),
                 q_tail=torch.zeros(batch,m.conv_q.kernel_size[0]-1,d,device=device,dtype=dtype),
                 k_tail=torch.zeros(batch,m.conv_k.kernel_size[0]-1,d,device=device,dtype=dtype),
                 v_tail=torch.zeros(batch,m.conv_v.kernel_size[0]-1,d,device=device,dtype=dtype),
                 prev_key=torch.zeros(batch,h,k,device=device,dtype=torch.float32))
        out.append(dict(mix=mix,lattice=None))
    return tuple(out)


def level_state(m,batch,device,dtype):
    dim=m.up_proj.in_features
    return dict(encoder=stack_state(m.encoder,batch,device,dtype),decoder=stack_state(m.decoder,batch,device,dtype),
                key=torch.zeros(batch,1,dim,device=device,dtype=torch.float32),
                count=torch.zeros(batch,1,device=device,dtype=torch.long),
                streak=torch.zeros(batch,1,device=device,dtype=torch.long),
                dechunk=torch.zeros(batch,1,dim,device=device,dtype=torch.float32),
                ids=torch.full((batch,2),256,device=device,dtype=torch.long),
                last_start=torch.full((batch,1),257,device=device,dtype=torch.long))


def encode_level(m,x,state,valid,ids=None):
    mask=valid.reshape(-1,1,1);active=valid.reshape(-1)
    h,enc=_stream_stack(x,m.encoder,getattr(m,'enc_attnres',None),state['encoder'])
    h=m.enc_norm(h)*mask.to(h.dtype)
    r=m.router;q=F.normalize(r.q_proj(h).float(),dim=-1,eps=1e-6);k=F.normalize(r.k_proj(h).float(),dim=-1,eps=1e-6)
    previous=torch.where((state['count']==0).unsqueeze(-1),k,state['key'])
    logit=r.cos_scale.float()*(.5*(1-(q*previous).sum(-1))-.5)+r.hint_proj(h).float().squeeze(-1)
    next_ids=state['ids'];next_start=state['last_start']
    if ids is not None:
        if r.script_prior is not None:
            pair=torch.cat((state['last_start'],ids),1)
            prior=r.script_prior(pair)[:,-1:]
            logit=logit+torch.where(state['count']==0,torch.zeros_like(prior),prior)
            script=r.script_prior.script_lut[ids.clamp(max=257)]
            start=(state['count']==0)|((script!=9)&(ids!=r.script_prior.mask_id))
            next_start=torch.where(start,ids,next_start)
        if r.engram_prior is not None:logit=logit+r.engram_prior(torch.cat((state['ids'],ids),1))[:,-1:]
        next_ids=torch.cat((state['ids'][:,-1:],ids),1)
    p=torch.sigmoid(softcap(logit,r.logit_cap))
    p=torch.where(state['count']==0,torch.ones_like(p),p)
    if ids is not None and r.use_utf8_guard:
        p=torch.where((state['count']>0)&(ids>=128)&(ids<192),torch.zeros_like(p),p)
    chosen=p>=getattr(r,'boundary_threshold',.5)
    cap=getattr(r,'max_chunk_frames',0)
    if cap:chosen=chosen|(state['streak']+1>cap)
    chosen=chosen&valid.reshape(-1,1)
    boundary=p+(chosen.to(p.dtype)-p).detach()
    boundary=boundary*valid.reshape(-1,1).to(p.dtype)
    z=m.bottleneck_norm(m.bottleneck_lift(m.up_proj(h)))*chosen.unsqueeze(-1).to(h.dtype)
    new=dict(state,encoder=enc,key=k,count=state['count']+1,
             streak=torch.where(chosen,torch.ones_like(state['streak']),state['streak']+1),ids=next_ids,last_start=next_start)
    new=select_state(new,state,active)
    ticket=(h,boundary,valid.reshape(-1),state['count']==0)
    return z,chosen.reshape(-1),ticket,new


def decode_level(m,upper,ticket,state):
    h,b,valid,first=ticket;d=m.down_proj(upper)
    with torch.autocast(device_type=d.device.type,enabled=False):
        refresh=torch.sigmoid(m.dechunk.refresh_logit.float()).repeat_interleave(d.shape[-1]//m.dechunk.n_heads).reshape(1,1,-1)
        gate=b.float().unsqueeze(-1)*refresh
        value=torch.where(first.unsqueeze(-1),d.float(),(1-gate)*state['dechunk']+gate*d.float())
    hd=value.to(d.dtype)
    if m.spec.skip_scale:hd=hd+m.spec.skip_scale*m.skip_proj(m.skip_dropout(h))
    hd,dec=_stream_stack(hd,m.decoder,getattr(m,'dec_attnres',None),state['decoder'])
    out=m.dec_norm(hd)*valid.reshape(-1,1,1).to(hd.dtype)
    new=select_state(dict(state,decoder=dec,dechunk=value),state,valid)
    return out,new


class CausalLevel(nn.Module):
    def __init__(self,dim,inner_dim,enc_layers,dec_layers,head_dim=64):
        super().__init__()
        from types import SimpleNamespace
        self.spec=SimpleNamespace(skip_scale=1.)
        self.encoder=nn.ModuleList(GDN2Block(dim,dim//head_dim,use_vres=i>0,k_shift_mode='none') for i in range(enc_layers))
        self.decoder=nn.ModuleList(GDN2Block(dim,dim//head_dim,use_vres=i>0,k_shift_mode='none') for i in range(dec_layers))
        self.enc_norm=RMSNorm(dim);self.dec_norm=RMSNorm(dim)
        self.router=DynamicChunkRouter(dim,is_byte_level=False)
        self.up_proj=nn.Linear(dim,inner_dim,bias=False);self.down_proj=nn.Linear(inner_dim,dim,bias=False)
        self.bottleneck_lift=OddResidualLift(inner_dim);self.bottleneck_norm=RMSNorm(inner_dim)
        self.dechunk=HeadwiseDechunk(dim//head_dim);self.skip_proj=nn.Linear(dim,dim,bias=False);self.skip_dropout=nn.Identity()


def encode_hierarchy(levels,x,state,valid,ids=None):
    z,v,t1,s1=encode_level(levels[0],x,state[0],valid,ids)
    z,v,t2,s2=encode_level(levels[1],z,state[1],v)
    return z,v,(t1,t2),(s1,s2)


def decode_hierarchy(levels,context,tickets,state):
    h,s2=decode_level(levels[1],context,tickets[1],state[1])
    h,s1=decode_level(levels[0],h,tickets[0],state[0])
    return h,(s1,s2)


def memory_context(query,memory):
    with torch.autocast(device_type=query.device.type,enabled=False):
        q=F.rms_norm(query.float(),(query.shape[-1],));keys=F.rms_norm(memory.float(),(memory.shape[-1],))
        weights=torch.softmax((q@keys.transpose(-1,-2))/(query.shape[-1]**.5),dim=-1)
        context=weights@memory.float()
    return query+context.to(query.dtype)
