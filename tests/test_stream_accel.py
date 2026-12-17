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
from hnets.action_head import ActionHead,ActionHeadConfig
from hnets.action import ActionState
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
    torch.manual_seed(16);a=ActionHead(ActionHeadConfig(d_center=64,hidden_dim=32,horizon=horizon)).eval();h=torch.randn(1,1,64)
    state=ActionState(supported=(True,)*112)
    with torch.no_grad():
        ref=a.generate_action_chunk(h,[state],commit_prefix=1);fast=a.generate_action_chunk(h,[state],commit_prefix=1,first_step_only=True)
        assert len(fast['chunks'][0].steps)==1
        first, expected = fast['chunks'][0].steps[0], ref['chunks'][0].steps[0]
        assert (first.commands, first.wheel_y, first.text) == (expected.commands, expected.wheel_y, expected.text)
        assert (first.dx, first.dy) == pytest.approx((expected.dx, expected.dy), abs=1e-5)
        for k in ('coarse_logits','channel_logits','wheel_logits','text_commit_gate','feasible'):
            torch.testing.assert_close(ref[k][:,:1],fast[k],atol=1e-6,rtol=1e-5)
        a.decoder.step_embedding.weight[1:].add_(100.)
        assert a.generate_action_chunk(h,[state],commit_prefix=1,first_step_only=True)['chunks'][0].steps==fast['chunks'][0].steps
    assert a.cfg.horizon==horizon and a.decoder.cfg.horizon==horizon
    with pytest.raises(ValueError):a.generate_action_chunk(h,[state],first_step_only=True)

def test_action_prefix_requires_selected_text_payload():
    decoder=ActionHead(ActionHeadConfig(d_center=64,hidden_dim=32))
    hidden=torch.randn(1,1,64)
    state=ActionState(supported=(False,)*112,text_ready=True,text_focus=True)
    hook=decoder.decoder.text_head.register_forward_hook(lambda module,args,output: torch.ones_like(output))
    try:
        for flag in (False,True):
            with pytest.raises(ValueError,match='TEXT_COMMIT requires one prepared payload'):
                decoder.generate_action_chunk(hidden,[state],commit_prefix=1,first_step_only=flag)
    finally:
        hook.remove()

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
    action=ActionHead(ActionHeadConfig(d_center=64,hidden_dim=32)).cuda().eval()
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
    m=tiny().cuda();action=ActionHead(ActionHeadConfig(d_center=64,hidden_dim=32)).cuda().eval()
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
    m=tiny().cuda();action=ActionHead(ActionHeadConfig(d_center=64,hidden_dim=32)).cuda().eval()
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
    for probe in ('_fatal_capture_probe','_fatal_module_probe'):
        code=f"import runpy; runpy.run_path({str(Path(__file__).resolve())!r})[{probe!r}]()"
        result=subprocess.run([sys.executable,'-I','-B','-c',code],capture_output=True,text=True,timeout=60)
        assert result.returncode==0,result.stdout+result.stderr
        assert 'FATAL_CAPTURE_PROBE_PASS' in result.stdout


def _fatal_module_probe():
    """The shared module policy must preserve the same fatal capture boundary."""
    import hnets.stream_accel as accel
    m=ActionHead(ActionHeadConfig(d_center=64,hidden_dim=32)).cuda().eval()
    x=torch.randn(1,3,64,device='cuda');original=accel._CapturedCall;attempts=[]
    def illegal(fn,args,stream):
        attempts.append(1)
        def unsupported(*inner):
            if torch.cuda.is_current_stream_capturing():inner[0].sum().item()
            return fn(*inner)
        return original(unsupported,args,stream)
    accel._CapturedCall=illegal
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        with pytest.raises(accel.GraphCaptureError,match='restart this process'):
            m.generate_action_chunk(x,[ActionState()],commit_prefix=4)
        assert m.cuda_graph_stats()['process_restart_required'] and len(attempts)==1
        with pytest.raises(accel.GraphCaptureError,match='restart this process'):
            m(x,[ActionState()],use_cuda_graph=False)
        with pytest.raises(accel.GraphCaptureError,match='restart this process'):m.clear_cuda_graphs()
        assert len(attempts)==1
    print('FATAL_CAPTURE_PROBE_PASS',flush=True)


@pytest.mark.skipif(os.environ.get('HNETS_GPU_TEST')!='1',reason='explicit GPU regression; CPU suite never allocates CUDA')
def test_full_modal_graphs_mutable_states_delta_reset_and_grad_transitions():
    """New action/text/vision captures must update tensor inputs, preserve deltas and reset.

    Center-only tests cannot detect stale action snapshots, vision carry, or outer GDN state.
    """
    from dataclasses import asdict,replace
    from hnets.vision_hit import VisionHiTEncoder,VisionHiTConfig
    m=tiny().cuda();action=ActionHead(ActionHeadConfig(d_center=64,hidden_dim=32)).cuda().eval()
    vision=VisionHiTEncoder(VisionHiTConfig(img_size=64,d_lv1=32,d_lv2=64,d_lv3=64,heads_lv1=4,heads_lv2=4,heads_lv3=4,window_size=2,num_slots=4,n_registers=2)).cuda().eval()
    adapter=CentralPrefixAdapter(64).cuda().eval()
    auto=MultimodalSession(m,action_model=action,vision_adapter=adapter,rolling_window=True,max_center_tokens=8)
    native=MultimodalSession(m,action_model=action,vision_adapter=adapter,rolling_window=True,max_center_tokens=8,use_cuda_graph=False)
    av=bv=None;frame=None
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        for i in range(6):
            if i==3:auto.reset();native.reset();av=bv=None
            frame=torch.randn(1,3,64,64,device='cuda')
            ap,av=vision.encode_stream_step(frame,av,frame_id=i)
            bp,bv=vision.encode_stream_step(frame,bv,frame_id=i,use_cuda_graph=False)
            assert_exact_tree(asdict(ap),asdict(bp));assert_exact_tree(asdict(av),asdict(bv))
            ah=auto.consume_vision(ap,auto.stamp(i,source='vision',frame_seq=i))['hidden']
            bh=native.consume_vision(bp,native.stamp(i,source='vision',frame_seq=i))['hidden']
            assert torch.equal(ah,bh)
            held=tuple(j==i for j in range(len(ActionState().held)))
            state=replace(ActionState(),cursor_uv=(i/10,.3),held=held,owned=held,last_executed=(float(i),0.,0.))
            ac=auto.consume_action(state,auto.stamp(i,source='hands'))['hidden']
            bc=native.consume_action(state,native.stamp(i,source='hands'))['hidden']
            for horizon in (4,1):
                kw=dict(commit_prefix=horizon,first_step_only=horizon==1,bindings=[{'chunk_id':'fixed'}])
                a=action.generate_action_chunk(torch.cat([ah,ac],1),[state],**kw)
                b=action.generate_action_chunk(torch.cat([bh,bc],1),[state],use_cuda_graph=False,**kw)
                assert_exact_tree(a,b)
            ids=torch.tensor([[65,73,33,32]],device='cuda')
            a=auto.consume_text(ids,auto.stamp(i,source='text'));b=native.consume_text(ids,native.stamp(i,source='text'))
            assert torch.equal(a['logits'],b['logits'])
            assert_exact_tree(auto.center_state,native.center_state);assert_exact_tree(asdict(auto.text_cache),asdict(native.text_cache))
        replays=vision.cuda_graph_stats()['replays']
        ap,av=vision.encode_stream_step(frame,av,frame_delta_tau=1.,frame_id=10)
        bp,bv=vision.encode_stream_step(frame,bv,frame_delta_tau=1.,frame_id=10,use_cuda_graph=False)
        assert_exact_tree(asdict(ap),asdict(bp));assert_exact_tree(asdict(av),asdict(bv))
        changed=frame.clone();changed[:,:,:32,:32]+=1
        ap,av=vision.encode_stream_step(changed,av,window_delta_tau=.01,frame_id=11)
        bp,bv=vision.encode_stream_step(changed,bv,window_delta_tau=.01,frame_id=11,use_cuda_graph=False)
        assert_exact_tree(asdict(ap),asdict(bp));assert_exact_tree(asdict(av),asdict(bv))
        assert av.skipped_windows>0 and vision.cuda_graph_stats()['replays']==replays
    assert action.cuda_graph_stats()['replays']>0 and m.body.cuda_graph_stats()['replays']>0
    action_replays=action.cuda_graph_stats()['replays'];vision_replays=vision.cuda_graph_stats()['replays']
    action.train();vision.train();m.train()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        action.generate_action_chunk(ah,[ActionState()],commit_prefix=4)
        vision.encode_stream_step(frame)
    assert action.cuda_graph_stats()['replays']==action_replays and vision.cuda_graph_stats()['replays']==vision_replays
    action.eval();vision.eval();m.eval();auto.reset()
    with torch.autocast('cuda',dtype=torch.float16):
        out=action(ah.detach(),[ActionState()],use_cuda_graph=None)
        pkt,_=vision.encode_stream_step(frame)
        text=auto.consume_text(ids,auto.stamp(0,source='grad'))
        loss=out['angle_logits'].square().mean()+pkt.tokens.square().mean()+text['logits'].square().mean()
    assert out['angle_logits'].requires_grad and pkt.tokens.requires_grad and text['logits'].requires_grad
    loss.backward()
    assert action.cuda_graph_stats()['replays']==action_replays and vision.cuda_graph_stats()['replays']==vision_replays


@pytest.mark.skipif(os.environ.get('HNETS_GPU_TEST')!='1',reason='explicit GPU regression; CPU suite never allocates CUDA')
def test_module_graph_policy_safe_allocation_budget_and_lifecycle(monkeypatch):
    """Shared module dispatch needs its own allocation/warn/lifecycle coverage."""
    import warnings
    import hnets.stream_accel as accel
    m=ActionHead(ActionHeadConfig(d_center=64,hidden_dim=32)).cuda().eval()
    x=torch.ones(1,3,64,device='cuda');fn=lambda x:x+1
    with torch.no_grad():
        assert torch.equal(m._run_stream_graph('first',fn,(x,)),fn(x))
        runner=m._stream_graph_runner;runner.max_graph_entries=1
        with pytest.warns(RuntimeWarning,match='cache budget reached'):m._run_stream_graph('second',fn,(x,))
        with warnings.catch_warnings(record=True) as emitted:m._run_stream_graph('third',fn,(x,))
        assert not emitted and m.cuda_graph_stats()['native_calls']==2 and m.cuda_graph_stats()['entries']==1
        m.clear_cuda_graphs();runner.max_graph_entries=32
        def fail(*args):raise accel.GraphAllocationError('injected pre-capture graph allocation')
        monkeypatch.setattr(accel,'_CapturedCall',fail)
        with pytest.warns(RuntimeWarning,match='allocation failure'):out=m._run_stream_graph('allocation',fn,(x,))
        assert torch.equal(out,fn(x)) and m.cuda_graph_stats()['automatic_disabled']
        assert m.cuda_graph_stats()['capture_failures']==1
        with warnings.catch_warnings(record=True) as emitted:m._run_stream_graph('again',fn,(x,))
        assert not emitted and m.cuda_graph_stats()['capture_failures']==1
        with pytest.raises(RuntimeError,match='disabled after allocation failure'):m._run_stream_graph('explicit_disabled',fn,(x,),True)
        m.clear_cuda_graphs()
        with pytest.raises(accel.GraphAllocationError):m._run_stream_graph('explicit',fn,(x,),True)
        monkeypatch.undo();m.clear_cuda_graphs();m._run_stream_graph('healthy',fn,(x,))
        clone=copy.deepcopy(m);assert clone.cuda_graph_stats()['entries']==0
        m.to('cuda');assert m.cuda_graph_stats()['entries']==0


@pytest.mark.skipif(os.environ.get('HNETS_GPU_TEST')!='1',reason='explicit GPU regression; CPU suite never allocates CUDA')
@pytest.mark.parametrize('tpatch',[1,4])
def test_temporal_still_clip_carry_delta_and_graph_parity(tpatch):
    """Temporal normalization must preserve still/clip and native/graph state semantics."""
    from dataclasses import asdict
    from hnets.vision_hit import VisionHiTEncoder,VisionHiTConfig
    vision=VisionHiTEncoder(VisionHiTConfig(img_size=64,t_patch=tpatch,d_lv1=32,d_lv2=64,d_lv3=64,heads_lv1=4,heads_lv2=4,heads_lv3=4,window_size=2,num_slots=4,n_registers=2)).cuda().eval()
    av=bv=None
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        still=torch.randn(1,3,64,64,device='cuda');clip=still.unsqueeze(2).expand(-1,-1,tpatch,-1,-1)
        assert torch.equal(vision(still).tokens,vision(clip).tokens)
        for i,image in enumerate((still,torch.randn_like(clip),still,clip)):
            a,av=vision.encode_stream_step(image,av,frame_id=i)
            b,bv=vision.encode_stream_step(image,bv,frame_id=i,use_cuda_graph=False)
            assert_exact_tree(asdict(a),asdict(b));assert_exact_tree(asdict(av),asdict(bv))
        a,av=vision.encode_stream_step(clip,av,frame_delta_tau=.01)
        b,bv=vision.encode_stream_step(clip,bv,frame_delta_tau=.01,use_cuda_graph=False)
        assert av.skipped_windows==av.total_windows
        changed=clip.clone();changed[...,:32,:32]+=1
        a,av=vision.encode_stream_step(changed,av,window_delta_tau=.01)
        b,bv=vision.encode_stream_step(changed,bv,window_delta_tau=.01,use_cuda_graph=False)
        assert_exact_tree(asdict(a),asdict(b));assert_exact_tree(asdict(av),asdict(bv))
        assert av.skipped_windows>0
        vision.clear_cuda_graphs()
        a,av=vision.encode_stream_step(still,None);b,bv=vision.encode_stream_step(still,None,use_cuda_graph=False)
        assert_exact_tree(asdict(a),asdict(b));assert_exact_tree(asdict(av),asdict(bv))


@pytest.mark.parametrize('depth',['attnres','ldm'])
def test_full_window_center_dispatch_is_functional_and_exact(depth):
    from hnets.model import _stream_center
    m=tiny(depth).body.inner;x=torch.randn(1,3,64)
    class RecordingRunner:
        max_center_tokens=6
        def __init__(self):self.keys=[]
        def validate(self,center,value):assert center is m
        def run(self,key,fn,args):self.keys.append(key);return fn(*args)
    runner=RecordingRunner()
    with torch.no_grad():
        _,state=_stream_center(m,x,None,torch.arange(3),.5)
        saved=copy.deepcopy(state)
        reference,expected=_stream_center(m,x,state,torch.arange(3,6),.5)
        actual,observed=_stream_center(m,x,state,torch.arange(3,6),.5,graph_runner=runner)
        assert_exact_tree((actual,observed),(reference,expected))
        assert_exact_tree(state,saved)
        assert runner.keys==[('center_window',)]
        assert all(b['lattice'].dtype==torch.float32 for b in observed['blocks'])
        # Cold state is never sent to the full-window capture.
        runner.keys=[]
        cold,cs=_stream_center(m,x,None,torch.arange(3),.5,graph_runner=runner)
        native,ns=_stream_center(m,x,None,torch.arange(3),.5)
        assert_exact_tree((cold,cs),(native,ns))
        assert ('center_window',) not in runner.keys
