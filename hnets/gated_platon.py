"""Input-gated nonvision fusion; vision is never overwritten or added here."""
import torch
from torch import nn
from .model import RMSNorm
from .stream_accel import StreamingGraphMixin


class GatedPlatonSlotFusion(StreamingGraphMixin,nn.Module):
    def __init__(self,d_center=1024,*,with_audio=False):
        super().__init__()
        if type(with_audio) is not bool:raise ValueError('with_audio must be bool')
        self.d_center=d_center;self.with_audio=with_audio;self.modalities=('text','action','audio') if with_audio else ('text','action')
        self.capacity=3 if with_audio else 1
        self.pad=nn.ParameterDict({m:nn.Parameter(torch.randn(d_center)*.02) for m in self.modalities})
        self.idle=nn.ParameterDict({m:nn.Parameter(torch.randn(d_center)*.02) for m in self.modalities})
        self.gates=nn.ModuleDict({m:nn.Linear(d_center,1) for m in self.modalities});self.norm=RMSNorm(d_center)

    def _fuse(self,tokens,valid,idle):
        parts=[];weights=[]
        for i,m in enumerate(self.modalities):
            t=tokens[:,i];fallback=torch.where(idle[:,i,:,None],self.idle[m],self.pad[m])
            value=torch.where(valid[:,i,:,None],t,fallback.to(t.dtype))
            gate=torch.sigmoid(self.gates[m](value));parts.append(value*gate);weights.append(gate)
        return self.norm(torch.stack(parts).sum(0)),torch.stack(weights,1)

    def forward(self,tokens,valid,idle,*,use_cuda_graph=None):
        if tokens.ndim!=4 or tokens.shape[1:]!=(len(self.modalities),self.capacity,self.d_center) or valid.shape!=tokens.shape[:-1] or idle.shape!=valid.shape or valid.dtype!=torch.bool or idle.dtype!=torch.bool:raise ValueError('fixed modal/token shapes and boolean masks required')
        return self._run_stream_graph('gated_nonvision',self._fuse,(tokens,valid,idle),use_cuda_graph)
