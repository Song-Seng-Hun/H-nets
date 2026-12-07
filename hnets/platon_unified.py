"""One Vision-prefix/gated-Platon runtime; explicit new untrained adaptation.

The input text stream and AR talk continuation have separate functional caches.
Action ingestion is committed history; a proposed step never commits itself.
"""
import weakref
import torch
from torch import nn
from .model import HNetStage,softcap
from .fixed_hierarchy import level_state,encode_level,decode_level,memory_context
from .action_hnet_v3 import ActionHNetV3,ActionHNetV3Config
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


class UnifiedPlatonModel(nn.Module):
    """Explicit additive entrypoint; old MultimodalSession APIs remain unchanged.

    with_audio=False allocates no AudioHNet, audio state, vectors or tensors.
    Each tick consumes all32 Vision slots plus K=1/3 learned mix context slots.
    """
    def __init__(self,lm,*,with_audio=False,vision_cfg=None,action_cfg=None,max_center_tokens=256,use_cuda_graph=None):
        super().__init__()
        if type(with_audio) is not bool:raise ValueError('with_audio must be bool')
        self.lm=lm;self.with_audio=with_audio;self.use_cuda_graph=use_cuda_graph
        self.text=TextARStream(lm)
        action_cfg=action_cfg or ActionHNetV3Config()
        self.aspect_preprocess=vision_cfg is None or isinstance(vision_cfg,dict)
        if isinstance(vision_cfg,dict):vision_cfg=vision_config_from_dict(vision_cfg)
        vision_cfg=vision_cfg or PartialWindowVisionHiTConfig(img_size=(448,768),t_patch=4,grouping_mode='fixed')
        dims=(lm.cfg.stages[0].dim,lm.cfg.stages[1].dim,lm.cfg.center.dim)
        if dims!=(action_cfg.d_lv1,action_cfg.d_lv2,action_cfg.d_lv3) or dims!=(vision_cfg.d_lv1,vision_cfg.d_lv2,vision_cfg.d_lv3):raise ValueError('all modalities must share the declared dimension ladder')
        if vision_cfg.t_patch!=4 or vision_cfg.grouping_mode!='fixed' or vision_cfg.num_slots!=32:raise ValueError('new fixed-hierarchy temporal4/32-slot Vision required')
        self.vision=VisionHiTEncoder(vision_cfg);self.action=ActionHNetV3(action_cfg)
        self.fusion=GatedPlatonSlotFusion(dims[-1],with_audio=with_audio)
        self.audio=None
        if with_audio:
            from .audio_stream import AudioARStream
            self.audio=AudioARStream(dims=dims)
        self.session=MultimodalSession(lm,vision_adapter=nn.Identity(),action_model=self.action,enable_platon=False,rolling_window=True,max_center_tokens=max_center_tokens,use_cuda_graph=use_cuda_graph)

    def initial_state(self):
        dev=self.lm.embed.weight.device
        state=dict(vision=None,text_in=self.text.initial_state(),text_out=self.text.initial_state(),
                   action=self.action.initial_state(),center=None,
                   previous_text=torch.full((1,1),self.lm.cfg.bos_id,device=dev,dtype=torch.long),tick=0)
        if self.with_audio:state['audio']=self.audio.initial_state()
        return state

    def clear_cuda_graphs(self):
        self.session.clear_cuda_graphs();self.vision.clear_cuda_graphs();self.action.clear_cuda_graphs();self.fusion.clear_cuda_graphs()
        if self.audio is not None:self.audio.clear_cuda_graphs()

    def graph_stats(self):
        result=dict(center=self.session.cuda_graph_stats(),vision=self.vision.cuda_graph_stats(),action=self.action.cuda_graph_stats(),fusion=self.fusion.cuda_graph_stats(),text=[m.cuda_graph_stats() for m in self.text.levels])
        if self.audio is not None:result['audio']=self.audio.cuda_graph_stats()
        return result

    def step(self,images,text_ids,action_state,committed_step,state=None,*,text_valid=None,action_valid=None,mel=None,acoustic=None,audio_valid=None,audio_noise=None):
        if images.ndim!=5 or images.shape[:3]!=(1,3,4):raise ValueError('one actual temporal4 clip required')
        geometry=LetterboxTransform.from_source(tuple(images.shape[-2:]),self.vision.cfg.img_hw) if self.aspect_preprocess else None
        if geometry is None and tuple(images.shape[-2:])!=self.vision.cfg.img_hw:raise ValueError('clip must match explicit Vision geometry')
        dev=self.lm.embed.weight.device
        if text_ids.shape!=(1,1) or text_ids.dtype!=torch.long:raise ValueError('one input byte/token per tick required')
        if not self.with_audio and any(x is not None for x in (mel,acoustic,audio_valid,audio_noise)):raise ValueError('audio inputs require with_audio=True')
        if self.with_audio:
            self.audio.validate_tick(mel,acoustic,audio_valid,audio_noise)
            mel=mel.to(dev);acoustic=acoustic.to(dev);audio_valid=audio_valid.to(dev);audio_noise=audio_noise.to(dev)
        if state is None:
            self.session.reset();state=self.initial_state()
        text_valid=torch.ones(1,device=dev,dtype=torch.bool) if text_valid is None else text_valid
        action_valid=torch.ones(1,device=dev,dtype=torch.bool) if action_valid is None else action_valid
        text_ids=text_ids.to(dev);text_valid=text_valid.to(dev);action_valid=action_valid.to(dev)
        byte_images=images.dtype==torch.uint8
        images=images.to(device=dev,dtype=self.vision.patch_embed.proj.weight.dtype)
        if byte_images:images=images/255.
        if geometry is not None:images=geometry.apply(images)
        packet,vision_state=self.vision.encode_stream_step(images,state['vision'],frame_id=state['tick'],use_cuda_graph=self.use_cuda_graph)
        # Preserve the complete spatial prefix; no pooling or additive overwrite.
        prefix=packet.tokens
        features,legal=self.action.pack([action_state],[committed_step])
        az,av,at,astate=self.action.encode_step(features,state['action'],action_valid,use_cuda_graph=self.use_cuda_graph)
        tz,tv,_,tstate=self.text.encode_step(text_ids,state['text_in'],text_valid,use_cuda_graph=self.use_cuda_graph)
        K=self.fusion.capacity
        def pad(x,v,active):
            tokens=torch.cat((x,x.new_zeros(1,K-x.size(1),x.size(-1))),1)
            mask=torch.cat((v.reshape(1,-1),v.new_zeros(1,K-v.numel())),1)
            return tokens,mask,(~active.reshape(1,1)).expand(1,K)
        parts=[pad(tz,tv,text_valid),pad(az,av,action_valid)]
        audio_state=None
        if self.audio is not None:
            auz,auv,audio_state=self.audio.encode_tick(mel,acoustic,audio_valid,state['audio'],use_cuda_graph=self.use_cuda_graph)
            parts.append((auz,auv,~audio_valid.any(1,keepdim=True).expand(1,K)))
        tokens=torch.stack([p[0] for p in parts],1);valid=torch.stack([p[1] for p in parts],1);idle=torch.stack([p[2] for p in parts],1)
        mixed,gates=self.fusion(tokens,valid,idle,use_cuda_graph=self.use_cuda_graph)
        center_input=torch.cat((prefix,mixed),1)
        self.session.center_state=state['center']
        def readout(memory,encoded_action=astate,encoded_audio=audio_state):
            action_out,decoded_action=self.action.readout_step(memory,az,at,encoded_action,legal,use_cuda_graph=self.use_cuda_graph)
            text_out,tout_state=self.text.readout_step(memory,state['previous_text'],state['text_out'],torch.ones_like(text_valid),use_cuda_graph=self.use_cuda_graph)
            next_text=text_out[:,0,:256].argmax(-1,keepdim=True)  # BOS/MASK are inputs, never emitted bytes.
            new=dict(vision=vision_state,text_in=tstate,text_out=tout_state,action=decoded_action,
                     center=self.session.center_state,previous_text=next_text,tick=state['tick']+1)
            result=dict(action=action_out,text_logits=text_out,text_ids=next_text,prefix=prefix,mixed=mixed,
                        gates=gates,memory=memory,center_input=center_input,modality_valid=valid,geometry=geometry)
            if self.audio is not None:
                audio_out,decoded_audio=self.audio.readout_tick(memory,encoded_audio,audio_noise,use_cuda_graph=self.use_cuda_graph)
                result['audio']=audio_out;new['audio']=decoded_audio
            result['state']=new
            return result
        stamp=self.session.stamp(state['tick']*50,frame_seq=state['tick'],target_version='unified')
        return self.session.step_unified_tokens(center_input,stamp,readout)
