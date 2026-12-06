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
from hnets.vision_hit import CentralPrefixAdapter,VisionPacket

def assert_exact_tree(a,b):
    from torch.utils._pytree import tree_flatten
    aa,spec=tree_flatten(a);bb,other=tree_flatten(b)
    assert spec==other
    for x,y in zip(aa,bb):
        assert torch.equal(x,y) if torch.is_tensor(x) else x==y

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
    assert s.graph_runner is None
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


@pytest.mark.skipif(os.environ.get('HNETS_GPU_TEST')!='1',reason='explicit GPU regression; CPU suite never allocates CUDA')
def test_rolling_session_auto_graph_exact_state_and_grad_transition():
    """Auto selection must preserve rolling KV/rebases and old state, then permit gradients.

    Existing explicit-runner tests do not exercise the new default selection.
    """
    m=tiny().cuda()
    action=ActionHNet(ActionHNetConfig(d_center=64,hidden_dim=32)).cuda().eval()
    adapter=CentralPrefixAdapter(64).cuda().eval()
    auto=MultimodalSession(m,action_model=action,vision_adapter=adapter,max_center_tokens=4,rolling_window=True)
    native=MultimodalSession(m,action_model=action,vision_adapter=adapter,max_center_tokens=4,rolling_window=True,use_cuda_graph=False)
    assert auto.graph_runner is None and native.graph_runner is None
    state=ActionState()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        previous=None;saved=None
        for i in range(9):
            a=auto.consume_action(state,auto.stamp(i,source='gpu'))
            b=native.consume_action(state,native.stamp(i,source='gpu'))
            assert torch.equal(a['hidden'],b['hidden'])
            assert_exact_tree(auto.center_state,native.center_state)
            if previous is not None:
                assert_exact_tree(previous,saved)
            previous=auto.center_state;saved=copy.deepcopy(previous)
    assert auto.graph_runner.replays>0 and len(auto.graph_runner.entries)<=32
    assert native.graph_runner is None
    assert auto.center_state['count']==4 and auto.center_state['total_count']==9
    assert all(b['lattice'].dtype==torch.float32 for b in auto.center_state['blocks'])
    # A runner created by inference must not force a later grad/training event into capture.
    out=auto.consume_action(state,auto.stamp(9,source='grad'))
    assert out['hidden'].requires_grad
    out['hidden'].sum().backward()
    assert action.state_encoder.profile.weight.grad is not None
    replays=auto.graph_runner.replays
    m.train()
    with torch.no_grad():auto.consume_action(state,auto.stamp(10,source='train'))
    assert auto.graph_runner.replays==replays
    auto.reset();assert not auto.graph_runner.entries
    native.reset();m.eval()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        for i,n in enumerate((3,2,3)):
            packet=VisionPacket(torch.randn(1,n,64,device='cuda'),torch.ones(1,n,dtype=torch.bool,device='cuda'),torch.rand(1,n,2,device='cuda'),torch.ones(1,n,4,device='cuda')/4)
            a=auto.consume_vision(packet,auto.stamp(i,source='vision',frame_seq=i))
            b=native.consume_vision(packet,native.stamp(i,source='vision',frame_seq=i))
            assert torch.equal(a['hidden'],b['hidden'])
            assert_exact_tree(auto.center_state,native.center_state)
    assert auto.cuda_graph_stats()['replays']>0


@pytest.mark.skipif(os.environ.get('HNETS_GPU_TEST')!='1',reason='explicit GPU regression; CPU suite never allocates CUDA')
def test_auto_capture_failure_recovery_budget_and_error_boundaries(monkeypatch):
    """Pre-capture allocation failure recovers once; explicit/native/replay errors surface.

    Positive-path tests cannot catch repeated default event failures or silent budget fallback.
    """
    import warnings
    import hnets.stream_accel as accel
    m=tiny().cuda();action=ActionHNet(ActionHNetConfig(d_center=64,hidden_dim=32)).cuda().eval()
    def make(mode=None,budget=32):
        return MultimodalSession(m,action_model=action,max_center_tokens=4,rolling_window=True,use_cuda_graph=mode,max_graph_entries=budget)
    auto,native,explicit=make(),make(False),make(True)
    state=ActionState();original=accel._CapturedCall;attempts=[]
    def fail_capture(fn,args,stream):
        attempts.append(1)
        def allocation_failure(*a):raise torch.cuda.OutOfMemoryError('injected graph-owned allocation failure')
        with monkeypatch.context() as patch:
            patch.setattr(accel,'_tree',allocation_failure)
            return original(fn,args,stream)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        for s in (auto,native,explicit):s.consume_action(state,s.stamp(0,source='gpu'))
        old=auto.center_state;saved=copy.deepcopy(old)
        monkeypatch.setattr(accel,'_CapturedCall',fail_capture)
        with pytest.warns(RuntimeWarning,match='disabled until session.reset'):
            a=auto.consume_action(state,auto.stamp(1,source='gpu'))
        b=native.consume_action(state,native.stamp(1,source='gpu'))
        assert torch.equal(a['hidden'],b['hidden']);assert_exact_tree(auto.center_state,native.center_state)
        assert_exact_tree(old,saved)
        assert len(attempts)==1 and auto.cuda_graph_stats()['capture_failures']==1
        assert auto.cuda_graph_stats()['automatic_disabled'] and auto.cuda_graph_stats()['capture_failure_reason']
        with warnings.catch_warnings(record=True) as emitted:
            auto.consume_action(state,auto.stamp(2,source='gpu'))
        assert not emitted and len(attempts)==1
        before=explicit.center_state
        with pytest.raises(accel.GraphCaptureError):explicit.consume_action(state,explicit.stamp(1,source='gpu'))
        assert explicit.center_state is before and explicit.revision==1
        monkeypatch.setattr(accel,'_CapturedCall',original)
        auto.reset();assert not auto.cuda_graph_stats()['automatic_disabled'] and auto.cuda_graph_stats()['capture_failures']==0
        for i in range(2):auto.consume_action(state,auto.stamp(i,source='gpu'))
        assert auto.cuda_graph_stats()['replays']>0
        before=auto.center_state
        def bad_replay(self,args):raise RuntimeError('replay failure probe')
        monkeypatch.setattr(original,'__call__',bad_replay)
        with pytest.raises(RuntimeError,match='replay failure probe'):auto.consume_action(state,auto.stamp(2,source='gpu'))
        assert auto.center_state is before and not auto.cuda_graph_stats()['automatic_disabled']
        monkeypatch.undo()
        limited=make(budget=1)
        with pytest.warns(RuntimeWarning,match='cache budget reached'):
            for i in range(2):limited.consume_action(state,limited.stamp(i,source='gpu'))
        with warnings.catch_warnings(record=True) as emitted:limited.consume_action(state,limited.stamp(2,source='gpu'))
        stats=limited.cuda_graph_stats()
        assert not emitted and stats['entries']==1 and stats['native_calls']>0
        def bad_native(*a,**k):raise RuntimeError('native failure probe')
        monkeypatch.setattr('hnets.model._center_layer',bad_native)
        fresh=make()
        with pytest.raises(RuntimeError,match='native failure probe'):fresh.consume_action(state,fresh.stamp(0,source='gpu'))
        assert fresh.center_state is None and fresh.revision==0 and not fresh.cuda_graph_stats()['automatic_disabled']
        monkeypatch.undo()
        def bad_fallback(*args,graph_runner=None,**kwargs):
            if graph_runner is not None:raise accel.GraphAllocationError('allocation failure probe')
            raise RuntimeError('native fallback failure probe')
        monkeypatch.setattr('hnets.multimodal_session._stream_center',bad_fallback)
        fresh=make()
        with pytest.warns(RuntimeWarning,match='disabled until session.reset'),pytest.raises(RuntimeError,match='native fallback failure probe'):
            fresh.consume_action(state,fresh.stamp(0,source='gpu'))
        assert fresh.center_state is None and fresh.revision==0 and fresh.cuda_graph_stats()['automatic_disabled']


def _fatal_capture_probe():
    """Own process: PyTorch2.8 cannot generally heal an invalidated capture allocator."""
    import hnets.stream_accel as accel
    m=tiny().cuda();action=ActionHNet(ActionHNetConfig(d_center=64,hidden_dim=32)).cuda().eval()
    s=MultimodalSession(m,action_model=action,max_center_tokens=4,rolling_window=True)
    state=ActionState();original=accel._CapturedCall;attempts=[]
    def illegal(fn,args,stream):
        attempts.append(1)
        def unsupported(*inner):
            if torch.cuda.is_current_stream_capturing():inner[1].sum().item()
            return fn(*inner)
        return original(unsupported,args,stream)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        s.consume_action(state,s.stamp(0,source='gpu'));before=s.center_state
        accel._CapturedCall=illegal
        with pytest.raises(accel.GraphCaptureError,match='restart this process'):
            s.consume_action(state,s.stamp(1,source='gpu'))
        assert s.center_state is before and s.revision==1 and len(attempts)==1
        stats=s.cuda_graph_stats()
        assert stats['process_restart_required'] and stats['automatic_disabled'] and stats['capture_failures']==1
        with pytest.raises(accel.GraphCaptureError,match='restart this process'):
            s.consume_action(state,s.stamp(1,source='gpu'))
        with pytest.raises(accel.GraphCaptureError,match='restart this process'):s.reset()
        assert len(attempts)==1 and s.center_state is before and s.revision==1
    print('FATAL_CAPTURE_PROBE_PASS',flush=True)


@pytest.mark.skipif(os.environ.get('HNETS_GPU_TEST')!='1',reason='explicit GPU regression; CPU suite never allocates CUDA')
def test_fatal_capture_isolated_process_diagnosis_rollback_and_no_retry():
    """Fatal capture must never poison the test host or be mislabeled recovered."""
    import subprocess
    code=f"import runpy; runpy.run_path({str(Path(__file__).resolve())!r})['_fatal_capture_probe']()"
    result=subprocess.run([sys.executable,'-I','-B','-c',code],capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stdout+result.stderr
    assert 'FATAL_CAPTURE_PROBE_PASS' in result.stdout
