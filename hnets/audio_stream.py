"""New full-hierarchy Audio AR stream using existing AudioHNet weights.

Listening and generated continuation have independent causal caches. Unlike
legacy generate_audio, both hierarchy levels execute and no prefix is replayed.
"""
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from .audio_hnet import AudioHNet,AudioHNetConfig
from .stream_accel import StreamingGraphMixin
from .fixed_hierarchy import level_state,encode_hierarchy,decode_hierarchy,memory_context,select_state


class AudioARStream(StreamingGraphMixin,nn.Module):
    def __init__(self,*,dims=(384,768,1024),flow_steps=8):
        super().__init__()
        if type(flow_steps) is not int or flow_steps not in (4,8):raise ValueError('Flow8reference or explicit Flow4diagnostic required')
        self.flow_steps=flow_steps
        self.core=AudioHNet(AudioHNetConfig(d_lv1=dims[0],d_lv2=dims[1],d_lv3=dims[2]))
        self.register_buffer('flow_times',torch.arange(flow_steps,dtype=torch.float32)/flow_steps,persistent=False)

    @property
    def levels(self):
        enc=self.core.encoder;dec=self.core.decoder;levels=[]
        for i in (1,2):
            prefix=f'lv{i}_'
            levels.append(SimpleNamespace(encoder=getattr(enc,prefix+'blocks'),decoder=getattr(dec,prefix+'blocks'),
                enc_norm=getattr(enc,prefix+'norm'),dec_norm=getattr(dec,prefix+'norm'),router=getattr(enc,prefix+'router'),
                up_proj=getattr(enc,prefix+'up'),down_proj=getattr(dec,prefix+'down'),
                bottleneck_lift=getattr(enc,prefix+'lift'),bottleneck_norm=getattr(enc,prefix+'bn_norm'),
                skip_proj=getattr(dec,prefix+'skip'),skip_dropout=getattr(dec,prefix+'skip_drop'),
                dechunk=getattr(dec,prefix+'dechunk'),spec=SimpleNamespace(skip_scale=self.core.cfg.skip_scale)))
        return tuple(levels)

    def initial_state(self):
        p=self.core.bos_mel_patch;dev=p.device
        dtype=torch.get_autocast_dtype(dev.type) if torch.is_autocast_enabled(dev.type) else p.dtype
        def front():return dict(tail=p.new_zeros(1,4,80),phase=torch.zeros(1,device=dev,dtype=torch.long),count=torch.zeros(1,device=dev,dtype=torch.long))
        def hierarchy():return tuple(level_state(m,1,dev,dtype) for m in self.levels)
        return dict(listen_front=front(),listen_levels=hierarchy(),talk_front=front(),talk_levels=hierarchy(),
                    previous_patch=p.clone(),output_phase=torch.zeros(1,device=dev,dtype=torch.long))

    def validate_tick(self,mel,acoustic,valid,noise):
        if mel is None or mel.shape!=(1,5,80) or acoustic is None or acoustic.shape!=(1,5,8) or valid is None or valid.shape!=(1,5) or valid.dtype!=torch.bool or noise is None or noise.shape!=(1,3,160):raise ValueError('full mode requires5mel/5acoustic/5bool frames and explicit3patch Flow noise')

    def _front_step(self,mel,acoustic,state,valid):
        front=self.core.encoder.frontend
        history=torch.cat((state['tail'],mel.float()),1)
        content=F.conv1d(history.transpose(1,2),front.mel_conv.weight,front.mel_conv.bias).transpose(1,2)
        content=front.content_norm(content)
        ac=front.acoustic_norm(front.acoustic_proj(acoustic))*front.acoustic_scale.to(content.dtype)
        out=front.out_norm(content+ac)
        emitted=(state['phase']==0)&valid
        new=dict(tail=history[:,1:],phase=(state['phase']+1)%2,count=state['count']+1)
        new=select_state(new,state,valid)
        return out*emitted[:,None,None].to(out.dtype),emitted,new

    def _encode_tick(self,mel,acoustic,valid,state):
        levels=self.levels;front=state['listen_front'];hierarchy=state['listen_levels'];tokens=[];masks=[]
        for i in range(5):
            x,v,front=self._front_step(mel[:,i:i+1],acoustic[:,i:i+1],front,valid[:,i])
            z,v,_,hierarchy=encode_hierarchy(levels,x,hierarchy,v)
            tokens.append(z);masks.append(v)
        dense=torch.cat(tokens,1);mask=torch.stack(masks,1);indices=(mask.long().cumsum(1)-1).clamp(0,2)
        packed=dense.new_zeros(1,3,dense.shape[-1]).scatter_add(1,indices.unsqueeze(-1).expand_as(dense),dense*mask.unsqueeze(-1).to(dense.dtype))
        counts=torch.zeros(1,3,device=mask.device,dtype=torch.long).scatter_add(1,indices,mask.long())
        return packed,counts>0,dict(state,listen_front=front,listen_levels=hierarchy)

    def encode_tick(self,mel,acoustic,valid,state,*,use_cuda_graph=None):
        return self._run_stream_graph('audio_full_encode',self._encode_tick,(mel,acoustic,valid,state),use_cuda_graph)

    def _readout_tick(self,memory,state,noise):
        levels=self.levels;front=state['talk_front'];hierarchy=state['talk_levels'];previous=state['previous_patch']
        count=(state['output_phase']+5)//2
        outputs=[];stops=[];masks=[]
        for i in range(3):
            active=count>i
            acoustic=previous.new_zeros(1,1,8)
            x,v,front=self._front_step(previous[:,:1],acoustic,front,active)
            _,_,front=self._front_step(previous[:,1:],acoustic,front,active)
            z,_,tickets,hierarchy=encode_hierarchy(levels,x,hierarchy,v)
            cond,hierarchy=decode_hierarchy(levels,memory_context(z,memory),tickets,hierarchy)
            sample=noise[:,i:i+1].to(cond.dtype)
            for j in range(self.flow_steps):
                t=self.flow_times[j].to(cond.dtype).expand(1,1)
                sample=sample+(1/self.flow_steps)*self.core.decoder.flow_head.predict_velocity(sample,t,cond)
            patch=sample.reshape(1,2,80).float()
            previous=torch.where(active[:,None,None],patch,previous)
            outputs.append(patch*active[:,None,None].to(patch.dtype));masks.append(active)
            stops.append(torch.sigmoid(self.core.decoder.stop_head(cond))*active[:,None,None].to(cond.dtype))
        new=dict(state,talk_front=front,talk_levels=hierarchy,previous_patch=previous,output_phase=(state['output_phase']+5)%2)
        return dict(mel=torch.stack(outputs,1),valid=torch.stack(masks,1),stop_probs=torch.cat(stops,1),patch_count=count),new

    def readout_tick(self,memory,state,noise,*,use_cuda_graph=None):
        return self._run_stream_graph('audio_full_readout',self._readout_tick,(memory,state,noise),use_cuda_graph)


    def _readout_chunk(self,memory,state,noise):
        # Fixed caller-chosen horizon; no nested graph dispatch or state mutation.
        rows=[];checkpoints=[]
        for i in range(noise.shape[1]):
            row,state=self._readout_tick(memory,state,noise[:,i])
            rows.append(row);checkpoints.append(state)
        return {key:torch.stack([row[key] for row in rows],1) for key in rows[0]},tuple(checkpoints)

    def readout_chunk(self,memory,state,noise,*,use_cuda_graph=None):
        """N*50ms causal forecast with per-tick cache checkpoints for replacement."""
        if noise.ndim!=4 or noise.shape[0]!=1 or noise.shape[1] not in (1,2,4) or noise.shape[2:]!=(3,160):raise ValueError('audio chunk requires explicit[1,N,3,160]noise,N1/2/4')
        return self._run_stream_graph('audio_full_chunk',self._readout_chunk,(memory,state,noise),use_cuda_graph)
