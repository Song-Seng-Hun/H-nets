"""One Vision-prefix/gated-Platon runtime; explicit new untrained adaptation.

The input text stream and AR talk continuation have separate functional caches.
Action ingestion is committed history; a proposed step never commits itself.
"""
import weakref
import torch
from torch import nn
from .model import HNetStage,softcap
from .fixed_hierarchy import level_state,encode_level,decode_level,memory_context
from .action_hierarchy import HierarchicalActionHead,HierarchicalActionConfig
from .gated_platon import GatedPlatonSlotFusion
from .vision_hit import VisionHiTConfig,PartialWindowVisionHiTConfig,VisionHiTEncoder,vision_config_from_dict
from .vision_geometry import LetterboxTransform
from .multimodal_session import MultimodalSession


class TextARStream:
    """Existing LM weights, no additional parameter registration/LM copy."""
    def __init__(self,lm):
        self._lm=weakref.ref(lm)
        if not isinstance(lm.body,HNetStage) or not isinstance(lm.body.inner,HNetStage) or isinstance(lm.body.inner.inner,HNetStage):raise ValueError('exactly two Text outer stages required')
    @property
    def levels(self):
        body=self._lm().body
        return (body,body.inner)
    def initial_state(self,batch=1):
        p=self._lm().embed.weight;dev=p.device
        dtype=torch.get_autocast_dtype(dev.type) if torch.is_autocast_enabled(dev.type) else p.dtype
        return tuple(level_state(m,batch,dev,dtype) for m in self.levels)
    def encode_step(self,ids,state,valid,*,use_cuda_graph=None):
        x=self._lm().embed(ids);tickets=[];new=[]
        for i,m in enumerate(self.levels):
            fn=lambda x,s,v,ids,m=m:encode_level(m,x,s,v,ids)
            x,valid,t,s=m._run_stream_graph('unified_text_encode',fn,(x,state[i],valid,ids if i==0 else None),use_cuda_graph)
            tickets.append(t);new.append(s)
        return x,valid,tuple(tickets),tuple(new)
    def readout_step(self,memory,previous_ids,state,valid,*,use_cuda_graph=None):
        z,emitted,tickets,state=self.encode_step(previous_ids,state,valid,use_cuda_graph=use_cuda_graph)
        m=self.levels[1]
        top=lambda z,mem,t,s:decode_level(m,memory_context(z,mem),t,s)
        h,s2=m._run_stream_graph('unified_text_top',top,(z,memory,tickets[1],state[1]),use_cuda_graph)
        lm=self._lm();m=self.levels[0]
        def bottom(h,t,s):
            h,new=decode_level(m,h,t,s);logits=lm.lm_head(h)
            if lm.cfg.lm_softcap>0:logits=softcap(logits,lm.cfg.lm_softcap)
            return logits,new
        logits,s1=m._run_stream_graph('unified_text_bottom',bottom,(h,tickets[0],state[0]),use_cuda_graph)
        return logits,(s1,s2)


    def readout_chunk(self,memory,previous_ids,state,valid,*,count=1,use_cuda_graph=None):
        """Sequential byte AR: each selected byte is the next step's input."""
        if type(count) is not int or not 1<=count<=4:raise ValueError('text chunk count must be1..4')
        logits=[];ids=[]
        for _ in range(count):
            scored,state=self.readout_step(memory,previous_ids,state,valid,use_cuda_graph=use_cuda_graph)
            previous_ids=scored[:,:,:256].argmax(-1)
            logits.append(scored);ids.append(previous_ids)
        return torch.cat(logits,1),torch.cat(ids,1),state


class UnifiedPlatonModel(nn.Module):
    """Explicit additive entrypoint; old MultimodalSession APIs remain unchanged.

    with_audio=False allocates no AudioHNet, audio state, vectors or tensors.
    Each tick consumes all32 Vision slots plus K=1/3 learned mix context slots.
    """
    def __init__(self,lm,*,with_audio=False,vision_cfg=None,action_cfg=None,max_center_tokens=256,use_cuda_graph=None,central_every_n_ticks=2,action_chunk_horizon=4,text_chunk_bytes=1,audio_flow_steps=8,pen_enabled=False):
        super().__init__()
        if type(with_audio) is not bool:raise ValueError('with_audio must be bool')
        if type(central_every_n_ticks) is not int or central_every_n_ticks not in (1,2,4):raise ValueError('central cadence must be1/2/4')
        if type(action_chunk_horizon) is not int or not 1<=action_chunk_horizon<=4 or type(text_chunk_bytes) is not int or not 1<=text_chunk_bytes<=4:raise ValueError('action horizon/text chunk must be1..4')
        if type(audio_flow_steps) is not int or audio_flow_steps not in (4,8):raise ValueError('audioFlow8reference/4diagnostic required')
        self.central_every_n_ticks=central_every_n_ticks;self.action_chunk_horizon=action_chunk_horizon;self.text_chunk_bytes=text_chunk_bytes
        self.lm=lm;self.with_audio=with_audio;self.use_cuda_graph=use_cuda_graph
        self.text=TextARStream(lm)
        action_cfg=action_cfg or HierarchicalActionConfig()
        self.aspect_preprocess=vision_cfg is None or isinstance(vision_cfg,dict)
        if isinstance(vision_cfg,dict):vision_cfg=vision_config_from_dict(vision_cfg)
        vision_cfg=vision_cfg or PartialWindowVisionHiTConfig(img_size=(448,768),t_patch=4,grouping_mode='fixed')
        dims=(lm.cfg.stages[0].dim,lm.cfg.stages[1].dim,lm.cfg.center.dim)
        if dims!=(action_cfg.d_lv1,action_cfg.d_lv2,action_cfg.d_lv3) or dims!=(vision_cfg.d_lv1,vision_cfg.d_lv2,vision_cfg.d_lv3):raise ValueError('all modalities must share the declared dimension ladder')
        if vision_cfg.t_patch!=4 or vision_cfg.grouping_mode!='fixed' or vision_cfg.num_slots!=32:raise ValueError('new fixed-hierarchy temporal4/32-slot Vision required')
        self.vision=VisionHiTEncoder(vision_cfg);self.action=HierarchicalActionHead(action_cfg)
        if type(pen_enabled) is not bool:raise ValueError('pen_enabled must be bool')
        self.pen_enabled=pen_enabled
        if pen_enabled:
            from .action_pen import with_pen_adapter
            self.action=with_pen_adapter(self.action,pen_enabled=True)
        self.fusion=GatedPlatonSlotFusion(dims[-1],with_audio=with_audio)
        self.audio=None
        if with_audio:
            from .audio_stream import AudioARStream
            self.audio=AudioARStream(dims=dims,flow_steps=audio_flow_steps)
        self.session=MultimodalSession(lm,vision_adapter=nn.Identity(),action_model=self.action,enable_platon=False,rolling_window=True,max_center_tokens=max_center_tokens,use_cuda_graph=use_cuda_graph)

    def initial_state(self):
        dev=self.lm.embed.weight.device
        state=dict(vision=None,text_in=self.text.initial_state(),text_out=self.text.initial_state(),
                   action=self.action.initial_state(),center=None,
                   previous_text=torch.full((1,1),self.lm.cfg.bos_id,device=dev,dtype=torch.long),tick=0,
                   central_memory=None,chunk_id=-1,chunk_offset=-1,action_remaining=0)
        if self.with_audio:
            state['audio']=self.audio.initial_state();state['audio_pending']=None
        return state

    def clear_cuda_graphs(self):
        self.session.clear_cuda_graphs();self.vision.clear_cuda_graphs();self.action.clear_cuda_graphs();self.fusion.clear_cuda_graphs()
        if self.audio is not None:self.audio.clear_cuda_graphs()

    def graph_stats(self):
        result=dict(center=self.session.cuda_graph_stats(),vision=self.vision.cuda_graph_stats(),action=self.action.cuda_graph_stats(),fusion=self.fusion.cuda_graph_stats(),text=[m.cuda_graph_stats() for m in self.text.levels])
        if self.audio is not None:result['audio']=self.audio.cuda_graph_stats()
        return result

    def step(self,images,text_ids,action_state,committed_step,state=None,*,text_valid=None,action_valid=None,mel=None,acoustic=None,audio_valid=None,audio_noise=None,emit_text=True,boundary=False):
        if type(emit_text) is not bool or type(boundary) is not bool:raise ValueError('emit_text/boundary must be host booleans')
        if images.ndim!=5 or images.shape[:3]!=(1,3,4):raise ValueError('one actual temporal4 clip required')
        geometry=LetterboxTransform.from_source(tuple(images.shape[-2:]),self.vision.cfg.img_hw) if self.aspect_preprocess else None
        if geometry is None and tuple(images.shape[-2:])!=self.vision.cfg.img_hw:raise ValueError('clip must match explicit Vision geometry')
        dev=self.lm.embed.weight.device
        if text_ids.shape!=(1,1) or text_ids.dtype!=torch.long:raise ValueError('one input byte/token per tick required')
        if not self.with_audio and any(x is not None for x in (mel,acoustic,audio_valid,audio_noise)):raise ValueError('audio inputs require with_audio=True')
        if self.with_audio:
            first_noise=audio_noise[:,0] if audio_noise is not None and audio_noise.ndim==4 else audio_noise
            self.audio.validate_tick(mel,acoustic,audio_valid,first_noise)
            if audio_noise.ndim==4 and audio_noise.shape!=(1,self.central_every_n_ticks,3,160):raise ValueError('explicit audio noise horizon must match central cadence')
            mel=mel.to(dev);acoustic=acoustic.to(dev);audio_valid=audio_valid.to(dev);audio_noise=audio_noise.to(dev)
        if state is None:
            self.session.reset();state=self.initial_state()
        # Static silence arm is selected at the CPU API boundary, never by reading a CUDA scalar.
        skip_text=(text_valid is False) or (torch.is_tensor(text_valid) and text_valid.device.type=='cpu' and text_valid.shape==(1,) and text_valid.dtype==torch.bool and not bool(text_valid[0]))
        def mask(value):
            if value is None:return torch.ones(1,device=dev,dtype=torch.bool)
            if type(value) is bool:return torch.full((1,),value,device=dev,dtype=torch.bool)
            if value.shape!=(1,) or value.dtype!=torch.bool:raise ValueError('one boolean input mask required')
            return value.to(dev)
        text_valid=mask(text_valid);action_valid=mask(action_valid);text_ids=text_ids.to(dev)
        byte_images=images.dtype==torch.uint8
        images=images.to(device=dev,dtype=self.vision.patch_embed.proj.weight.dtype)
        if byte_images:images=images/255.
        if geometry is not None:images=geometry.apply(images)
        packet,vision_state=self.vision.encode_stream_step(images,state['vision'],frame_id=state['tick'],use_cuda_graph=self.use_cuda_graph)
        prefix=packet.tokens
        features,legal=self.action.pack([action_state],[committed_step])
        az,av,at,astate=self.action.encode_step(features,state['action'],action_valid,use_cuda_graph=self.use_cuda_graph)
        if skip_text:
            tz=prefix.new_zeros(1,1,prefix.shape[-1]);tv=torch.zeros_like(text_valid);tstate=state['text_in']
        else:tz,tv,_,tstate=self.text.encode_step(text_ids,state['text_in'],text_valid,use_cuda_graph=self.use_cuda_graph)
        K=self.fusion.capacity
        def pad(x,v,active):
            tokens=torch.cat((x,x.new_zeros(1,K-x.size(1),x.size(-1))),1)
            valid=torch.cat((v.reshape(1,-1),v.new_zeros(1,K-v.numel())),1)
            return tokens,valid,(~active.reshape(1,1)).expand(1,K)
        parts=[pad(tz,tv,text_valid),pad(az,av,action_valid)]
        audio_state=None
        if self.audio is not None:
            auz,auv,audio_state=self.audio.encode_tick(mel,acoustic,audio_valid,state['audio'],use_cuda_graph=self.use_cuda_graph)
            parts.append((auz,auv,~audio_valid.any(1,keepdim=True).expand(1,K)))
        tokens=torch.stack([p[0] for p in parts],1);valid=torch.stack([p[1] for p in parts],1);idle=torch.stack([p[2] for p in parts],1)
        mixed,gates=self.fusion(tokens,valid,idle,use_cuda_graph=self.use_cuda_graph)
        center_input=torch.cat((prefix,mixed),1)
        wake=(self.central_every_n_ticks==1 or state['central_memory'] is None or boundary or state['tick']%self.central_every_n_ticks==0 or state['action_remaining']==0)
        offset=0 if wake else state['chunk_offset']+1
        chunk_id=state['tick'] if wake else state['chunk_id']
        self.session.center_state=state['center']
        def readout(memory):
            # Full current prefix/mix reaches lightweight readouts even between central updates.
            fresh=center_input if self.central_every_n_ticks>1 else None
            context=memory if fresh is None else torch.cat((memory,fresh),1)
            action_out,decoded_action=self.action.readout_step(context,az,at,astate,legal,use_cuda_graph=self.use_cuda_graph,fresh_memory=fresh)
            if emit_text:
                text_out,next_ids,tout_state=self.text.readout_chunk(context,state['previous_text'],state['text_out'],torch.ones_like(text_valid),count=self.text_chunk_bytes,use_cuda_graph=self.use_cuda_graph)
                previous=next_ids[:,-1:]
            else:
                text_out=prefix.new_empty(1,0,self.lm.embed.num_embeddings);next_ids=torch.empty(1,0,device=dev,dtype=torch.long)
                tout_state=state['text_out'];previous=state['previous_text']
            new=dict(vision=vision_state,text_in=tstate,text_out=tout_state,action=decoded_action,
                     center=self.session.center_state,previous_text=previous,tick=state['tick']+1,
                     central_memory=memory,chunk_id=chunk_id,chunk_offset=offset,
                     action_remaining=(self.action_chunk_horizon if wake else state['action_remaining'])-1)
            result=dict(action=action_out,text_logits=text_out,text_ids=next_ids,prefix=prefix,mixed=mixed,
                        gates=gates,memory=memory,readout_memory=context,center_input=center_input,modality_valid=valid,geometry=geometry,
                        central_wakeup=wake,text_emitted=emit_text,action_chunk_id=chunk_id,action_chunk_offset=offset,action_chunk_horizon=self.action_chunk_horizon)
            if self.audio is not None:
                if self.central_every_n_ticks==1:
                    noise=audio_noise[:,0] if audio_noise.ndim==4 else audio_noise
                    audio_out,decoded_audio=self.audio.readout_tick(context,audio_state,noise,use_cuda_graph=self.use_cuda_graph)
                    pending=None
                else:
                    if wake:
                        noise=audio_noise if audio_noise.ndim==4 else audio_noise[:,None].expand(-1,self.central_every_n_ticks,-1,-1)
                        rows,checkpoints=self.audio.readout_chunk(context,audio_state,noise,use_cuda_graph=self.use_cuda_graph)
                        pending=dict(rows=rows,checkpoints=checkpoints)
                        result['audio_chunk']=rows
                    else:pending=state['audio_pending']
                    audio_out={key:value[:,offset] for key,value in pending['rows'].items()}
                    forecast=pending['checkpoints'][offset]
                    # Commit only the elapsed50ms talk checkpoint; retain this tick's fresh listener.
                    decoded_audio=dict(audio_state,**{key:forecast[key] for key in ('talk_front','talk_levels','previous_patch','output_phase')})
                result['audio']=audio_out;new['audio']=decoded_audio;new['audio_pending']=pending
            result['state']=new
            return result
        stamp=self.session.stamp(state['tick']*50,frame_seq=state['tick'],target_version='unified')
        if wake:return self.session.step_unified_tokens(center_input,stamp,readout)
        return self.session.step_unified_outer(state['central_memory'],stamp,readout)
