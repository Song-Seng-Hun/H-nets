"""CPU contracts for runtime tau, dual caches and fixed diagnostic byte metrics."""
import copy
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
import torch
from hnets import router_threshold_override, contrastive_logits, generate_contrastive, evaluate_bpe_robustness
from hnets.decoding_eval import BpeSample, DEFAULT_BPE_WEAKNESS_SUITE
from hnets.model import HierarchicalHNetLM,make_config,HNetStage
from hnets.control_tokens import migrate_model_control_tokens
from hnets.edit_layer import KnowledgeEditLayer,EditRecord


def model():
    torch.set_num_threads(2);torch.manual_seed(43)
    cfg=make_config([32,64],[1],[.5],center_pattern='GA',head_dim=16,n_depth_regs=2,attnres_dyn_rank=8,sigreg_num_slices=8)
    return HierarchicalHNetLM(cfg).eval()


def test_threshold_validation_nested_restore_and_state_dict():
    m=model();before=copy.deepcopy(m.state_dict());r=m.body.router
    assert r.boundary_threshold==.5 and not any('boundary_threshold' in k for k in before)
    with router_threshold_override(m,.4):
        assert r.boundary_threshold==.4
        with router_threshold_override(m,{0:.6}):assert r.boundary_threshold==.6
        assert r.boundary_threshold==.4
    assert r.boundary_threshold==.5
    with pytest.raises(RuntimeError):
        with router_threshold_override(m,.7):raise RuntimeError('deliberate')
    assert r.boundary_threshold==.5
    for tau in (float('nan'),float('inf'),0.,1.,-1.,{1:.5},{True:.5},{0:float('nan')},'0.5'):
        with pytest.raises(ValueError):
            with router_threshold_override(m,tau):pass
        assert r.boundary_threshold==.5
    for k,v in before.items():assert torch.equal(v,m.state_dict()[k])
    # Both cache-free and native streaming decisions respond to the same tau.
    with torch.no_grad():
        r.q_proj.weight.zero_();r.k_proj.weight.zero_();r.cos_scale.zero_();r.hint_proj.weight.zero_();r.hint_proj.bias.zero_()
        r.script_prior.weights.zero_();r.engram_prior.table_2g.weight.zero_();r.engram_prior.table_3g.weight.zero_()
    x=torch.tensor([[256,65,66,67]])
    for tau,expected in ((.4,4),(.6,1)):
        with router_threshold_override(m,tau),torch.no_grad():
            _,b=r(m.embed(x),torch.ones_like(x,dtype=torch.bool),x)
            out=m.prefill(x,return_trace=True)
        assert int(b.sum())==expected and sum(e['chosen'] for e in out['stream_trace'])==expected


def test_contrastive_formula_parity_counts_and_restore():
    f=torch.tensor([[1.,2.]]);c=torch.tensor([[3.,-2.]])
    assert contrastive_logits(f,c,0.) is f
    assert torch.equal(contrastive_logits(f,c,.3),f+.3*(f-c))
    for alpha in (-1,float('nan'),float('inf')):
        with pytest.raises(ValueError):contrastive_logits(f,c,alpha)
    m=model();x=torch.tensor([[256,*'가나다 hi'.encode()]])
    before=copy.deepcopy(m.state_dict());base=m.generate(x,5,0.,use_cache=True)
    result,diag=generate_contrastive(m,x,max_new_tokens=5,tau_fine=.5,tau_coarse=.5,alpha=0.)
    assert torch.equal(result,base);assert diag['steps']==5 and diag['fine_boundaries']==diag['coarse_boundaries']
    json.dumps(diag,allow_nan=False)
    for k,v in before.items():assert torch.equal(v,m.state_dict()[k])
    for r in (b.router for b in m.modules() if isinstance(b,HNetStage)):assert r.boundary_threshold==.5
    r=m.body.router
    with torch.no_grad():r.cos_scale.zero_();r.hint_proj.weight.zero_();r.hint_proj.bias.zero_()
    _,diag=generate_contrastive(m,torch.tensor([[256,*b'abcd']]),max_new_tokens=2,tau_fine=.4,tau_coarse=.6)
    assert diag['fine_boundaries']['L1']>diag['coarse_boundaries']['L1']
    ids,empty=generate_contrastive(m,x,max_new_tokens=0)
    assert torch.equal(ids,x) and empty['steps']==0 and empty['fine_boundaries']=={'L1':0}


def test_control_utf8_edit_gate_and_error_mode_restore():
    m=migrate_model_control_tokens(model());x=torch.tensor([[256,0xea]])
    def fixed_head(module,args,out):
        z=torch.full_like(out,-20);z[...,262]=100;z[...,0x80]=50;return z
    hook=m.lm_head.register_forward_hook(fixed_head)
    try:
        y,_=generate_contrastive(m,x,max_new_tokens=4,tau_fine=.5,tau_coarse=.5,alpha=0.,allow_control_ids=[262],stop_token_ids=[262])
        assert y[0,-3:].tolist()==[0x80,0x80,262]
        short,_=generate_contrastive(m,x,max_new_tokens=1,allow_control_ids=[262]);assert short[0,-1]==0x80
        default,_=generate_contrastive(m,torch.tensor([[256,65]]),max_new_tokens=2);assert (default[:,2:]<256).all()
    finally:hook.remove()
    layer=KnowledgeEditLayer();layer.add_edit(EditRecord('term',b'cue:','라단'.encode(),alpha=100.))
    prompt=torch.tensor([[256,*b'cue:']])
    y,_=generate_contrastive(m,prompt,max_new_tokens=6,edit_layer=layer)
    assert bytes(y[0,-6:].tolist()).decode()=='라단'
    # Stateful keyed continuation must not steal later bytes after a blocked entry.
    from hnets import extract_hidden_key
    key=extract_hidden_key(m,prompt,use_cache=True)
    layer.upsert_edit(EditRecord('term',b'cue:','라단'.encode(),alpha=100.,key_vector=key,min_cosine=.99))
    y,_=generate_contrastive(m,prompt,max_new_tokens=6,tau_fine=.5,tau_coarse=.5,alpha=0.,edit_layer=layer)
    assert bytes(y[0,-6:].tolist()).decode()=='라단'
    class Broken:
        def begin_generation(self,b):return None
        def apply_logits(self,*args,**kw):raise RuntimeError('injected edit failure')
    m.train()
    with pytest.raises(RuntimeError):generate_contrastive(m,prompt,edit_layer=Broken())
    assert m.training and m.body.router.boundary_threshold==.5
    with pytest.raises(ValueError):generate_contrastive(m,prompt,allow_control_ids=[257])
    with pytest.raises(ValueError):generate_contrastive(m,prompt.expand(2,-1),stop_token_ids=[262],allow_control_ids=[262])
    with pytest.raises(RuntimeError):generate_contrastive(m.eval(),prompt,use_cuda_graph=True)


def test_bpe_fixed_suite_finite_weighted_metrics_and_uniform_oracle():
    assert {s.category for s in DEFAULT_BPE_WEAKNESS_SUITE}=={'ko_clean','ko_nospace','ko_jamo_typo','code_mixed','spelling_count'}
    clean=[s.text for s in DEFAULT_BPE_WEAKNESS_SUITE if s.category=='ko_clean']
    nospace=[s.text for s in DEFAULT_BPE_WEAKNESS_SUITE if s.category=='ko_nospace']
    assert [t.replace(' ','') for t in clean]==nospace
    m=model();m.train();before=copy.deepcopy(m.state_dict())
    suite=tuple(BpeSample(str(i),c,t) for i,(c,t) in enumerate((('ko_clean','가 나'),('ko_nospace','가나'),('ko_jamo_typo','ㄱㅏㄴㅏ'),('code_mixed','a=1 # 값'),('spelling_count','Spell abc'))))
    out=evaluate_bpe_robustness(m,suite,thresholds=(.4,.6))
    assert m.training and m.body.router.boundary_threshold==.5
    json.dumps(out,allow_nan=False)
    for result in out['results']:
        cats=result['categories'];assert set(result['degradation_deltas'])=={'ko_nospace-ko_clean','ko_jamo_typo-ko_clean'}
        for stats in cats.values():
            assert math.isfinite(stats['bpb']) and stats['byte_count']>0
            assert stats['bpb']==stats['total_nll']/stats['byte_count']/math.log(2)
            assert all(0<=r<=1 for r in stats['boundary_ratios'].values())
    for k,v in before.items():assert torch.equal(v,m.state_dict()[k])
    with torch.no_grad():m.lm_head.weight.zero_()
    uniform=evaluate_bpe_robustness(m,suite,device="cpu:0")
    for stats in uniform['results'][0]['categories'].values():assert abs(stats['bpb']-math.log2(258))<2e-6
    with pytest.raises(ValueError):evaluate_bpe_robustness(m,suite,thresholds=(0.,))


def test_per_level_override_and_evaluation_failure_restore():
    cfg=make_config([16,32,48],[1,1],[.5,.5],center_pattern='GA',head_dim=16,n_depth_regs=2,attnres_dyn_rank=8,sigreg_num_slices=8)
    m=HierarchicalHNetLM(cfg).eval();routers={s.level_idx:s.router for s in m.modules() if isinstance(s,HNetStage)}
    with router_threshold_override(m,{1:.7}):
        assert routers[0].boundary_threshold==.5 and routers[1].boundary_threshold==.7
    assert all(r.boundary_threshold==.5 for r in routers.values())
    with pytest.raises(ValueError):
        with router_threshold_override(m,{0:.2,1:float('nan')}):pass
    assert all(r.boundary_threshold==.5 for r in routers.values())
    m.train()
    hook=m.lm_head.register_forward_hook(lambda module,args,out:torch.full_like(out,float('nan')))
    try:
        with pytest.raises(ValueError):evaluate_bpe_robustness(m,(BpeSample('bad','ko_clean','가'),),thresholds=(.8,))
        assert m.training and all(r.boundary_threshold==.5 for r in routers.values())
    finally:hook.remove()
