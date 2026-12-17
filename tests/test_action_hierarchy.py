"""New causal graph-ready path: real state/mask/reference gates, CPU first."""
from dataclasses import replace
import torch
from hnets.action_hierarchy import HierarchicalActionHead,HierarchicalActionConfig
from hnets.action import ActionState,ActionStep
from hnets.gated_platon import GatedPlatonSlotFusion
from hnets.fixed_hierarchy import level_state,encode_hierarchy,decode_hierarchy


def flat(value):
    if torch.is_tensor(value):return [value]
    if isinstance(value,dict):return sum((flat(v) for v in value.values()),[])
    if isinstance(value,tuple):return sum((flat(v) for v in value),[])
    return []


def test_action_v3_actual_ladder_depth_mask_and_gradients():
    torch.set_num_threads(1);torch.manual_seed(73)
    for depth in ((1,1),(2,2)):
        model=HierarchicalActionHead(HierarchicalActionConfig(enc_layers=depth,dec_layers=depth)).eval()
        state=model.initial_state();old=[v.clone() for v in flat(state)]
        memory=torch.randn(1,33,1024);s=ActionState(held=(True,)*112,supported=(True,)*112);step=ActionStep('executed',0,5.,.3)
        out=model(memory,[s],[step],state)
        assert out['encoded'].shape==(1,1,1024) and out['hidden'].shape==(1,1,384)
        assert all(torch.equal(a,b) for a,b in zip(old,flat(state)))
        masked=model(memory,[s],[step],state,valid=torch.tensor([False]))
        assert all(torch.equal(a,b) for a,b in zip(flat(state),flat(masked['state'])))
        assert not masked['commands'].any() and not masked['motion'].any()
        changed=model(memory,[replace(s,supported=(False,)*112,owned=(True,)*112)],[step],state)
        assert torch.equal(out['raw_channel_logits'],changed['raw_channel_logits']) and not changed['commands'].any()
        chunks=model.materialize(out,[s]);assert len(chunks[0].steps)==1 and chunks[0].action_format=='action-v2'
        if depth==(1,1):
            (out['raw_channel_logits'].square().mean()+out['residual'].square().mean()).backward()
            assert model.levels[0].encoder[0].gdn.qkv_proj.weight.grad.abs().sum()>0
            assert model.levels[1].decoder[0].gdn.qkv_proj.weight.grad.abs().sum()>0
        del model,out,masked,changed


def test_gated_fusion_masks_input_dependent_and_noaudio_allocation():
    torch.manual_seed(5)
    model=GatedPlatonSlotFusion(64,with_audio=False).eval()
    assert model.capacity==1 and not any('audio' in n for n,_ in model.named_parameters())
    x=torch.randn(1,2,1,64);valid=torch.tensor([[[True],[False]]]);idle=~valid
    a,g=model(x,valid,idle,use_cuda_graph=False)
    y=x.clone();y[:,1]=100
    b,_=model(y,valid,idle,use_cuda_graph=False);assert torch.equal(a,b)
    y[:,0]+=2
    c,h=model(y,valid,idle,use_cuda_graph=False);assert not torch.equal(a,c) and not torch.equal(g,h)
    full=GatedPlatonSlotFusion(64,with_audio=True)
    assert full.capacity==3 and 'audio' in full.modalities


def test_fixed_text_outer_matches_original_utf8_priors_masks_and_reset():
    from hnets.model import HierarchicalHNetLM,HierarchicalHNetConfig,StageSpec,CenterSpec
    torch.set_num_threads(1);torch.manual_seed(91)
    cfg=HierarchicalHNetConfig(stages=(StageSpec(64,head_dim=32,gate_rank=16,skip_dropout=0),StageSpec(128,head_dim=32,gate_rank=16,skip_dropout=0)),center=CenterSpec(192,head_dim=32),n_depth_regs=2,attnres_dyn_rank=8,vocab_size=270)
    lm=HierarchicalHNetLM(cfg).eval();levels=(lm.body,lm.body.inner)
    with torch.no_grad():
        levels[0].router.engram_prior.table_2g.weight.normal_(0,.5)
        levels[0].router.engram_prior.table_3g.weight.normal_(0,.5)
        state=tuple(level_state(m,1,torch.device('cpu'),torch.float32) for m in levels);cache=None
        seq=list('Ab 안녕'.encode())+[258,260,257,65]
        for index,token in enumerate(seq):
            if index==8:state=tuple(level_state(m,1,torch.device('cpu'),torch.float32) for m in levels);cache=None
            ids=torch.tensor([[token]]);valid=torch.tensor([index!=5])
            original=lm.forward_stream(ids,cache,valid_mask=valid[:,None],return_hidden=True,central_hook=lambda m,x,s,p,r:(x,s))
            cache=original['cache'];before=[t.clone() for t in flat(state)]
            z,emitted,tickets,encoded=encode_hierarchy(levels,lm.embed(ids),state,valid,ids)
            actual,new=decode_hierarchy(levels,z,tickets,encoded)
            assert torch.equal(actual,original['hidden']),index
            assert all(torch.equal(a,b) for a,b in zip(before,flat(state)))
            if not valid[0]:assert all(torch.equal(a,b) for a,b in zip(before,flat(new)))
            state=new



def test_action_observable_profile_dt_kind_and_wheel_units_are_preserved():
    model=HierarchicalActionHead(HierarchicalActionConfig(d_lv1=64,d_lv2=128,d_lv3=192,head_dim=32))
    s=ActionState(cursor_position_valid=False,last_executed=(1.,2.,3.),dt=.3);past=ActionStep('past',0)
    ui,_=model.pack([s],[past]);fps,_=model.pack([replace(s,profile='game_raw_counts')],[past])
    assert not torch.equal(ui,fps) and ui[0,0,233]==3 and ui[0,0,234]==.03
    idle,_=model.pack([replace(s,kind='IDLE')],[past]);assert not torch.equal(ui,idle)
