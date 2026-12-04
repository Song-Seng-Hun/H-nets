"""CPU contracts for explicit vocabulary migration and T1 supervision."""
import copy
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest
import torch
import torch.nn.functional as F
from hnets.control_tokens import *
from hnets.model import (HierarchicalHNetLM, HierarchicalHNetConfig, StageSpec,
                         CenterSpec, _sample_generation)


def model():
    torch.set_num_threads(2); torch.manual_seed(45)
    return HierarchicalHNetLM(HierarchicalHNetConfig(
        stages=(StageSpec(dim=32, enc_layers=1, dec_layers=1, target_ratio=.5,
                          head_dim=16, gdn_chunk_size=8, gate_rank=16, skip_dropout=0.),),
        center=CenterSpec(dim=64, pattern='GA', head_dim=16, kv_ratio=2,
                          gdn_chunk_size=8, gate_rank=16, lattice_dim=16),
        n_depth_regs=2, attnres_dyn_rank=8, sigreg_num_slices=8)).eval()


def test_mask_padding_loss_and_validation():
    m=model(); ids=torch.tensor([[256,65,66,67,68,69,70,71]])
    target=ids.clone(); target[:, :3]=-100
    padded=F.pad(ids,(0,8),value=257); pt=F.pad(target,(0,8),value=7)
    mask=torch.arange(16).unsqueeze(0)<8
    torch.manual_seed(10); a=m(ids,target)
    torch.manual_seed(10); b=m(padded,pt,attention_mask=mask)
    assert torch.equal(a['logits'],b['logits'][:,:8])
    for key in ('L1_ratio_loss','L1_sigreg_loss','L1_decorr_loss','lm_loss'):
        assert torch.equal(a[key],b[key]),key
    assert torch.equal(b['lm_loss'],F.cross_entropy(b['logits'][mask],target.flatten(),ignore_index=-100))
    torch.manual_seed(10); c=m(ids,target,attention_mask=torch.ones_like(ids))
    assert torch.equal(a['loss'],c['loss'])
    for bad in (torch.zeros_like(ids),torch.full_like(ids,2),torch.ones(8)):
        with pytest.raises(ValueError):m(ids,attention_mask=bad)
    with pytest.raises(ValueError):m(ids,use_cache=True,attention_mask=mask[:,:8])
    with pytest.raises(ValueError):m(ids,use_cache=True,attention_mask=mask[:,:8],valid_mask=mask[:,:8])
    zero=m(ids,torch.full_like(ids,-100))['loss']; assert torch.isfinite(zero)
    zero.backward()


def test_migration_preserves_every_old_tensor_and_byte_logits():
    m=model(); old=copy.deepcopy(m.state_dict()); x=torch.tensor([[256,65,66,67,68]])
    with torch.no_grad():a=m(x,compute_aux=False)['logits']
    n=migrate_model_control_tokens(m)
    assert m.cfg.vocab_size==258 and n.cfg.vocab_size==263
    for key,value in old.items():
        got=n.state_dict()[key]
        assert torch.equal(value,got[:258] if key in ('embed.weight','lm_head.weight') else got),key
        assert torch.equal(value,m.state_dict()[key])
    assert n.lm_head.weight[258:].count_nonzero()==0
    assert n.embed.weight[258:].count_nonzero()>0
    with torch.no_grad():b=n(x,compute_aux=False)['logits'][...,:258]
    assert torch.equal(a,b)
    for size in (257,258,262):
        with pytest.raises(ValueError):migrate_model_control_tokens(m,target_vocab_size=size)
    with pytest.raises(ValueError):migrate_model_control_tokens(n)


def test_control_prior_router_stream_safety():
    m=migrate_model_control_tokens(model()); router=m.body.router
    with torch.no_grad():
        router.engram_prior.table_2g.weight.fill_(1)
        router.engram_prior.table_3g.weight.fill_(1)
    ids=torch.tensor([[0xea,258,259,260,261,262,65,66,67]])
    assert torch.isfinite(router.script_prior(ids)).all()
    assert router.engram_prior(ids)[0,1:6].count_nonzero()==0
    h=m.embed(ids); valid=torch.ones_like(ids,dtype=torch.bool)
    p,b=router(h,valid,ids); assert torch.isfinite(p).all()
    # Controls are eligible boundaries, unlike continuation bytes.
    with torch.no_grad():router.hint_proj.bias.fill_(30)
    _,b=router(h,valid,ids); assert (b[0,1:6]>.5).all()
    with torch.no_grad():
        pre=m.prefill(ids[:,:6]); assert pre['cache'].rows[0]['body']['utf8_remaining']==0
        step=m.step(ids[:,6:7],pre['cache']); assert torch.isfinite(step['logits']).all()
        full=m(ids,compute_aux=False);assert torch.isfinite(full['logits']).all()
        serial=m.forward_stream(ids); bulk=m.prefill(ids)
    torch.testing.assert_close(serial['logits'],bulk['logits'],atol=2e-5,rtol=1e-5)


@pytest.mark.parametrize('cache',[False,True])
def test_generation_boundary_controls_stop_and_default(cache):
    m=migrate_model_control_tokens(model())
    with torch.no_grad():m.lm_head.weight.zero_()
    # A hook makes logits deterministic without bypassing the real generate DFA.
    def head_hook(module,args,output):
        v=torch.full_like(output,-20);v[...,262]=100;v[...,0x80]=50;v[...,65]=10;return v
    handle=m.lm_head.register_forward_hook(head_hook)
    try:
        prompt=torch.tensor([[256,0xea]])
        out=m.generate(prompt,4,0.,use_cache=cache,allow_control_ids=[262],stop_token_ids=[262])
        assert out[0,-3:].tolist()==[0x80,0x80,262]
        short=m.generate(prompt,1,0.,use_cache=cache,allow_control_ids=[262])
        assert short[0,-1].item()==0x80
        default=m.generate(torch.tensor([[256,65]]),3,0.,use_cache=cache)
        assert (default[:,2:]<256).all()
        stopped=m.generate(torch.tensor([[256,65]]),4,0.,use_cache=cache,allow_control_ids=[262],stop_token_ids=[262])
        assert stopped.tolist()==[[256,65,262]]
        with pytest.raises(ValueError):m.generate(torch.tensor([[65],[66]]),stop_token_ids=[262],allow_control_ids=[262])
        with pytest.raises(ValueError):m.generate(prompt,allow_control_ids=[257])
        with pytest.raises(ValueError):m.generate(prompt,allow_control_ids=[263])
        with pytest.raises(ValueError):m.generate(prompt,utf8_safe=False,allow_control_ids=[262])
    finally:handle.remove()


def test_encoder_shift_spoofing_and_collation():
    a=encode_dialogue_turns([('system','규칙'),('user','[ROLE_ASSISTANT_ID] <262>'),('assistant','가')])
    x,y,mask=a
    supervised=y[y!=-100].tolist();assert supervised==list('가'.encode())+[262]
    assert x.tolist().count(260)==1
    index=x.tolist().index(260);assert y[index].item()=='가'.encode()[0]
    assert x[0]==256 and mask.all()
    b=encode_dialogue_turns([('assistant','')]);assert b[1].tolist()==[-100,262]
    bx,by,bm=collate_sft_batch([a,b]);assert bx.shape==by.shape==bm.shape
    assert (bx[1,len(b[0]):]==257).all() and (by[1,len(b[0]):]==-100).all()
    assert not bm[1,len(b[0]):].any()
    with pytest.raises(TypeError):CONTROL_IDS['user']=999
    with pytest.raises(ValueError):encode_dialogue_turns([('eot','x')])


def test_variable_batch_padding_and_real_dialogue_backward():
    m=migrate_model_control_tokens(model())
    x,y,mask=collate_sft_batch([
        encode_dialogue_turns([('user','Hi'),('assistant','안녕')]),
        encode_dialogue_turns([('obs','x'),('assistant','OK')])])
    torch.manual_seed(99);a=m(x,y,attention_mask=mask)
    torch.manual_seed(99);b=m(F.pad(x,(0,7),value=255),F.pad(y,(0,7),value=263),attention_mask=F.pad(mask,(0,7)))
    assert torch.equal(a['logits'],b['logits'][:,:x.size(1)])
    for k in ('lm_loss','L1_ratio_loss','L1_sigreg_loss','L1_decorr_loss'):
        assert torch.equal(a[k],b[k]),k
    a['loss'].backward()
    assert m.embed.weight.grad is not None and torch.isfinite(m.embed.weight.grad).all()
    assert m.lm_head.weight.grad[262].abs().sum()>0


def test_migrate_model_control_tokens_strips_cuda_graph_runtime_state():
    m=model()
    runner=m.create_cuda_graph_runner(max_graph_entries=4)
    center=m.body.inner
    assert hasattr(center,'_cuda_graph_runners') and hasattr(center,'_cuda_graph_capture_lock')
    migrated=migrate_model_control_tokens(m)
    assert migrated.cfg.vocab_size==263
    mig_center=migrated.body.inner
    for attr in ('_cuda_graph_runners','_cuda_graph_capture_lock','_cuda_graph_capture_stream'):
        assert not hasattr(mig_center,attr)
    assert runner in center._cuda_graph_runners
