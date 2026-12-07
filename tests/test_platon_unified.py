"""Actual unified entrypoint, causal state and full-prefix boundaries."""
from dataclasses import is_dataclass
import torch
from hnets.model import HierarchicalHNetLM,HierarchicalHNetConfig,StageSpec,CenterSpec
from hnets.vision_hit import VisionHiTConfig
from hnets.action_hnet_v3 import ActionHNetV3Config
from hnets.action_v2 import ActionStateV2,ActionStepV2
from hnets.platon_unified import UnifiedPlatonModel


def make_model(with_audio=False):
    torch.set_num_threads(1);torch.manual_seed(37)
    lm=HierarchicalHNetLM(HierarchicalHNetConfig(stages=(StageSpec(64,head_dim=32,gate_rank=16,skip_dropout=0),StageSpec(128,head_dim=32,gate_rank=16,skip_dropout=0)),center=CenterSpec(192,head_dim=32,lattice_dim=16),n_depth_regs=2,attnres_dyn_rank=8))
    vision=VisionHiTConfig(img_size=32,patch_size=8,t_patch=4,d_lv1=64,d_lv2=128,d_lv3=192,heads_lv1=2,heads_lv2=4,heads_lv3=6,window_size=2,num_slots=32,grouping_mode='fixed',ffn_mult=2)
    action=ActionHNetV3Config(d_lv1=64,d_lv2=128,d_lv3=192,head_dim=32)
    return UnifiedPlatonModel(lm,with_audio=with_audio,vision_cfg=vision,action_cfg=action,use_cuda_graph=False).eval()


def flat(value):
    if torch.is_tensor(value):return [value]
    if is_dataclass(value):return flat(vars(value))
    if isinstance(value,dict):return sum((flat(v) for v in value.values()),[])
    if isinstance(value,(tuple,list)):return sum((flat(v) for v in value),[])
    return []


def test_noaudio_real_prefix_and_shared_lm_state_and_causal_reset():
    model=make_model();assert model.audio is None
    assert not any('audio' in n for n,_ in model.named_parameters())
    assert not any(n.startswith('text.') for n in model.state_dict())
    original={k:v.clone() for k,v in model.lm.state_dict().items()}
    frames=torch.rand(1,3,4,32,32);s=ActionStateV2(supported=(True,)*112);past=ActionStepV2('committed',0,5.,.3)
    with torch.no_grad():
        first=model.step(frames,torch.tensor([[65]]),s,past)
        assert first['memory'].shape==(1,33,192) and torch.equal(first['center_input'][:,:32],first['prefix'])
        assert 'audio' not in first['state'] and first['text_logits'].shape==(1,1,258)
        before=[t.clone() for t in flat(first['state'])]
        second=model.step(frames+.1,torch.tensor([[66]]),s,past,first['state'])
        assert all(torch.equal(a,b) for a,b in zip(before,flat(first['state'])))
        reset=model.step(frames,torch.tensor([[65]]),s,past)
        assert torch.equal(first['text_logits'],reset['text_logits'])
        assert torch.equal(first['action']['raw_channel_logits'],reset['action']['raw_channel_logits'])
        assert all(torch.equal(v,model.lm.state_dict()[k]) for k,v in original.items())
        chunk=model.action.materialize(second['action'],[s])[0];assert len(chunk.steps)==1


def test_noaudio_gradients_reach_both_new_hierarchy_levels_and_gate():
    model=make_model();model.lm.requires_grad_(False)
    out=model.step(torch.rand(1,3,4,32,32),torch.tensor([[65]]),ActionStateV2(),ActionStepV2('past',0))
    loss=out['action']['raw_channel_logits'].square().mean()+out['text_logits'].square().mean()
    loss.backward()
    assert model.vision.lv2_stage.block.qkv.weight.grad.abs().sum()>0
    assert model.action.levels[1].decoder[0].gdn.qkv_proj.weight.grad.abs().sum()>0
    assert model.fusion.gates['text'].weight.grad.abs().sum()>0
    assert all(p.grad is None for p in model.lm.parameters())


def test_readout_error_preserves_all_input_state_and_central_transaction(monkeypatch):
    import pytest
    model=make_model();frames=torch.rand(1,3,4,32,32);s=ActionStateV2();past=ActionStepV2('past',0)
    with torch.no_grad():first=model.step(frames,torch.tensor([[65]]),s,past)
    state=first['state'];before=[t.clone() for t in flat(state)];revision=model.session.revision;event=model.session.event_seq
    def fail(*a,**kw):raise RuntimeError('injected readout failure')
    monkeypatch.setattr(model.action,'readout_step',fail)
    with torch.no_grad(),pytest.raises(RuntimeError,match='injected readout'):
        model.step(frames+.1,torch.tensor([[66]]),s,past,state)
    assert all(torch.equal(a,b) for a,b in zip(before,flat(state)))
    assert model.session.center_state is state['center'] and model.session.revision==revision and model.session.event_seq==event


def test_full_audio_stride_pad_causality_and_real_session_both_levels():
    model=make_model(True);stream=model.audio
    with torch.no_grad():stream.core.decoder.flow_head.v_out.weight.normal_(0,.01)
    mel=torch.randn(1,5,80);ac=torch.randn(1,5,8);valid=torch.ones(1,5,dtype=torch.bool);noise=torch.randn(1,3,160)
    with torch.no_grad():
        state=stream.initial_state();old=[t.clone() for t in flat(state)]
        _,mask,padded=stream.encode_tick(mel,ac,torch.zeros_like(valid),state,use_cuda_graph=False)
        assert not mask.any() and all(torch.equal(a,b) for a,b in zip(old,flat(padded)))
        z,mask,encoded=stream.encode_tick(mel,ac,valid,state,use_cuda_graph=False)
        changed=mel.clone();changed[:,3:]+=20
        other,_,_=stream.encode_tick(changed,ac,valid,state,use_cuda_graph=False)
        assert mask[0,0] and torch.equal(z[:,0],other[:,0])
        memory=torch.randn(1,35,192)
        a,new=stream.readout_tick(memory,encoded,noise,use_cuda_graph=False)
        assert a['valid'].sum()==2 and new['output_phase'].item()==1
        noise2=noise.clone();noise2[:,2]+=100
        b,alternate=stream.readout_tick(memory,encoded,noise2,use_cuda_graph=False)
        assert torch.equal(a['mel'][:,:2],b['mel'][:,:2]) and all(torch.equal(x,y) for x,y in zip(flat(new),flat(alternate)))
        assert all(torch.equal(x,y) for x,y in zip(old,flat(state)))
        s=ActionStateV2();past=ActionStepV2('past',0);frames=torch.rand(1,3,4,32,32)
        first=model.step(frames,torch.tensor([[65]]),s,past,mel=mel,acoustic=ac,audio_valid=valid,audio_noise=noise)
        before=[t.clone() for t in flat(first['state'])]
        second=model.step(frames+.1,torch.tensor([[66]]),s,past,first['state'],mel=mel,acoustic=ac,audio_valid=valid,audio_noise=noise)
        assert first['memory'].shape==(1,35,192) and first['audio']['valid'].sum()==2 and second['audio']['valid'].sum()==3
        assert torch.equal(first['center_input'][:,:32],first['prefix'])
        assert all(torch.equal(x,y) for x,y in zip(before,flat(first['state'])))


def test_full_audio_gradients_reach_encoder_and_decoder_lv2():
    model=make_model(True);model.lm.requires_grad_(False)
    with torch.no_grad():model.audio.core.decoder.flow_head.v_out.weight.normal_(0,.01)
    out=model.step(torch.rand(1,3,4,32,32),torch.tensor([[65]]),ActionStateV2(),ActionStepV2('past',0),mel=torch.randn(1,5,80),acoustic=torch.randn(1,5,8),audio_valid=torch.ones(1,5,dtype=torch.bool),audio_noise=torch.randn(1,3,160))
    out['audio']['mel'].square().mean().backward()
    assert model.audio.core.encoder.lv2_blocks[0].gdn.qkv_proj.weight.grad.abs().sum()>0
    assert model.audio.core.decoder.lv2_blocks[0].gdn.qkv_proj.weight.grad.abs().sum()>0
    assert all(p.grad is None for p in model.lm.parameters())


def test_generated_text_emits_bytes_not_bos_or_mask(monkeypatch):
    model=make_model()
    def scored(memory,previous,state,valid,**kwargs):
        logits=memory.new_zeros(1,1,258);logits[:,:,257]=100
        return logits,state
    monkeypatch.setattr(model.text,'readout_step',scored)
    with torch.no_grad():out=model.step(torch.rand(1,3,4,32,32),torch.tensor([[65]]),ActionStateV2(),ActionStepV2('past',0))
    assert 0<=out['text_ids'][0,0]<256
