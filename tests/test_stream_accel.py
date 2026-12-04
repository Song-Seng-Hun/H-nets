"""Graph guards/lifecycle, prefix fidelity and rolling-window functional state."""
import copy
import os
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
import torch
from hnets.model import HierarchicalHNetLM,HierarchicalHNetConfig,StageSpec,CenterSpec
from hnets.multimodal_session import MultimodalSession,SessionConflict
from hnets.action_hnet import ActionHNet,ActionHNetConfig
from hnets.action_codec import ActionState

def tiny(depth='attnres'):
    torch.set_num_threads(2);torch.manual_seed(128)
    return HierarchicalHNetLM(HierarchicalHNetConfig(stages=(StageSpec(dim=32,enc_layers=1,dec_layers=1,target_ratio=.5,head_dim=16,gdn_chunk_size=8,gate_rank=16,skip_dropout=0.),),center=CenterSpec(dim=64,pattern='GGA',head_dim=16,kv_ratio=2,n_sinks=2,gdn_chunk_size=8,gate_rank=16,lattice_dim=16,depth_mode=depth),n_depth_regs=2,attnres_dyn_rank=8)).eval()

def test_graph_explicit_cpu_refusal_owner_and_apply_clear():
    m=tiny();r=m.create_cuda_graph_runner();ids=torch.tensor([[65]])
    with torch.no_grad(),pytest.raises(RuntimeError,match='CUDA'):
        m.forward_stream(ids,use_cuda_graph=True,graph_runner=r)
    with torch.no_grad(),pytest.raises(ValueError,match='different central'):
        tiny().forward_stream(ids,use_cuda_graph=True,graph_runner=r)
    r.entries['probe']=object();m.body.inner._apply(lambda x:x,recurse=False);assert not r.entries
    r.entries['probe']=object();m.clear_cuda_graphs();assert not r.entries
    with pytest.raises(ValueError):m.create_cuda_graph_runner(max_graph_entries=0)

def test_session_rolling_state_budget_and_reset_invalidates_graphs():
    m=tiny();s=MultimodalSession(m,max_center_tokens=4,rolling_window=True)
    state=ActionState()
    with torch.no_grad():
        for i in range(7):s.consume_action(state,s.stamp(i,source='cpu'))
    assert s.center_state['count']==4 and s.center_state['total_count']==7 and len(s.tape)==4
    assert all(b['lattice'].dtype==torch.float32 for b in s.center_state['blocks'])
    hard=MultimodalSession(m,max_center_tokens=1)
    with torch.no_grad():hard.consume_action(state,hard.stamp(0,source='cpu'))
    before=hard.center_state
    with torch.no_grad(),pytest.raises(SessionConflict):hard.consume_action(state,hard.stamp(1,source='cpu'))
    assert hard.center_state is before
    graph=MultimodalSession(m,use_cuda_graph=True);graph.graph_runner.entries['probe']=object();graph.reset();assert not graph.graph_runner.entries

@pytest.mark.parametrize('horizon',[4,8])
def test_action_first_step_prefix_preserves_logits_chunk_and_future_independence(horizon):
    torch.manual_seed(16);a=ActionHNet(ActionHNetConfig(d_center=64,hidden_dim=32,horizon=horizon)).eval();h=torch.randn(1,1,64)
    state=ActionState(supported=(True,)*63)
    with torch.no_grad():
        ref=a.generate_action_chunk(h,[state],commit_prefix=1);fast=a.generate_action_chunk(h,[state],commit_prefix=1,first_step_only=True)
        assert fast['chunks'][0].steps==ref['chunks'][0].steps[:1] and len(fast['chunks'][0].steps)==1
        for k in ('dx_logits','dy_logits','channel_logits','wheel_logits','text_commit_gate','cursor_after','feasible'):
            assert torch.equal(ref[k][:,:1],fast[k])
        a.decoder.step_embedding.weight[1:].add_(100.)
        assert a.generate_action_chunk(h,[state],commit_prefix=1,first_step_only=True)['chunks'][0].steps==fast['chunks'][0].steps
    assert a.cfg.horizon==horizon and a.decoder.cfg.horizon==horizon
    with pytest.raises(ValueError):a.generate_action_chunk(h,[state],first_step_only=True)

def test_action_prefix_keeps_future_text_payload_validation():
    a=ActionHNet(ActionHNetConfig(d_center=64,hidden_dim=32));h=torch.randn(1,1,64);st=ActionState(supported=(False,)*63,text_ready=True,text_focus=True)
    for flag in (False,True):
        count=[0]
        def later(module,args,out):
            t=count[0];count[0]+=1;return torch.full_like(out,-1 if t==0 else 1)
        hook=a.decoder.text_head.register_forward_hook(later)
        try:
            with pytest.raises(ValueError,match='TEXT_COMMIT selected without prepared payload'):
                a.generate_action_chunk(h,[st],commit_prefix=1,first_step_only=flag)
        finally:hook.remove()

def test_stream_stage_skips_non_boundary_projections_with_exact_parity():
    m = tiny()
    prompt = torch.tensor([[256, 65]])
    cont1 = torch.tensor([[0x80]])
    cont3 = torch.tensor([[0x80, 0x81, 0x82]])
    with torch.no_grad():
        base = m.prefill(prompt)
    calls = []
    hooks = [
        mod.register_forward_hook(lambda mod, inp, out, name=name: calls.append(name))
        for name, mod in (
            ('up_proj', m.body.up_proj),
            ('bottleneck_lift', m.body.bottleneck_lift),
            ('bottleneck_norm', m.body.bottleneck_norm),
            ('down_proj', m.body.down_proj),
        )
    ]
    try:
        for use_step, seg in ((True, cont1), (False, cont3)):
            calls.clear()
            with torch.no_grad():
                c_fast = copy.deepcopy(base['cache'])
                fast = m.step(seg, c_fast) if use_step else m.prefill(seg, cache=c_fast)
            assert calls == [], f'expected 0 projection calls on non-boundary eval step, got {calls}'
            with torch.enable_grad():
                c_ref = copy.deepcopy(base['cache'])
                ref = m.step(seg, c_ref) if use_step else m.prefill(seg, cache=c_ref)
            assert len(calls) == 4
            assert torch.equal(fast['logits'], ref['logits'].detach())
            assert torch.equal(fast['cache'].rows[0]['body']['dechunk'], ref['cache'].rows[0]['body']['dechunk'].detach())
            m.zero_grad(set_to_none=True)
            ref['logits'].sum().backward()
            assert m.body.router.hint_proj.weight.grad is not None
    finally:
        for h in hooks:
            h.remove()


@pytest.mark.skipif(os.environ.get('HNETS_GPU_TEST')!='1',reason='explicit GPU regression; CPU suite never allocates CUDA')
def test_cuda_inference_transition_budget_and_owned_state():
    m=HierarchicalHNetLM(HierarchicalHNetConfig(center=CenterSpec(dim=64,pattern='GGA',head_dim=16,lattice_dim=16,gate_rank=16),n_depth_regs=2,attnres_dyn_rank=8)).cuda().eval().requires_grad_(False)
    ids=torch.tensor([[256,65]],device='cuda');limited=m.create_cuda_graph_runner(max_graph_entries=1)
    with torch.autocast('cuda',dtype=torch.float16):
        m.generate(ids,max_new_tokens=4,temperature=0.,use_cache=True,use_cuda_graph=True,graph_runner=limited)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        ref=m.prefill(ids);got=m.prefill(ids,use_cuda_graph=True,graph_runner=limited)
        assert torch.equal(ref['logits'],got['logits'])
    assert len(limited.entries)==1 and limited.native_calls>0
    runner=m.create_cuda_graph_runner()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        out=m.prefill(ids,use_cuda_graph=True,graph_runner=runner)
        out=m.step(ids[:,:1],out['cache'],use_cuda_graph=True,graph_runner=runner)
        old=out['cache'].rows[0]['body']['blocks'][0]['mix']['S'];saved=old.clone()
        m.step(ids[:,:1],out['cache'],use_cuda_graph=True,graph_runner=runner)
        assert torch.equal(old,saved)
    m.to('cuda');assert not runner.entries and not limited.entries
