"""CPU invariants for opt-in SASH, functional KV rebasing and hybrid reset."""
import copy
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
import torch
from hnets import SashConfig
from hnets.model import HierarchicalHNetConfig,HierarchicalHNetLM,StageSpec,CenterSpec,StreamingState,_apply_rope,_rebase_rope,_stream_center
from hnets.multimodal_session import MultimodalSession,SessionConflict,_clone_hybrid
from hnets.action_codec import ActionState


def model():
    torch.set_num_threads(2);torch.manual_seed(973)
    return HierarchicalHNetLM(HierarchicalHNetConfig(stages=(StageSpec(dim=32,enc_layers=1,dec_layers=1,target_ratio=.5,head_dim=16,gdn_chunk_size=8,gate_rank=16,skip_dropout=0.),),
        center=CenterSpec(dim=64,pattern='GGA',head_dim=16,kv_ratio=2,n_sinks=2,gdn_chunk_size=8,gate_rank=16,lattice_dim=16),
        n_depth_regs=2,attnres_dyn_rank=8)).eval()


def session(*,checkpoint=True,upper=5,lower=3,episodes=2):
    return MultimodalSession(model(),max_center_tokens=upper+lower,
        sash_config=SashConfig(episodes,upper,lower,checkpoint))


def thought(s,n=2,tag=''):
    return s.commit_thought(tokens=torch.randn(1,n,64),stamp=s.stamp(s.event_seq+1),summary_tag=tag)


def lower(s,n=1):
    return s.consume_aligned_slot({'text':torch.randn(1,n,64)},s.stamp(s.event_seq+1))


def equal(a,b):
    if torch.is_tensor(a):assert torch.equal(a,b)
    elif isinstance(a,StreamingState):equal(a.rows,b.rows)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:equal(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    else:assert a==b


def fp32(s):
    for block in s.center_state['blocks']:
        assert block['lattice'].dtype==torch.float32
        if 'S' in block['mix']:assert block['mix']['S'].dtype==torch.float32


def test_config_defaults_exclusion_and_disabled_parity():
    for kw in ({'max_upper_tokens':0},{'max_upper_episodes':True},{'max_lower_tokens':-1},{'checkpoint_on_thought':1}):
        with pytest.raises(ValueError):SashConfig(**kw)
    m=model()
    with pytest.raises(ValueError):MultimodalSession(m,rolling_window=True,sash_config=SashConfig(),max_center_tokens=512)
    with pytest.raises(ValueError):MultimodalSession(m,sash_config=SashConfig(),max_center_tokens=511)
    a=MultimodalSession(m)
    b=MultimodalSession(m,sash_config=None,action_model=a.action_model,vision_adapter=a.vision_adapter,platon_fusion=a.platon_fusion)
    with torch.no_grad():
        for i in range(4):
            x=a.consume_action(ActionState(),a.stamp(i));y=b.consume_action(ActionState(),b.stamp(i))
            equal(x['hidden'],y['hidden']);equal(a.center_state,b.center_state)
    assert not a.sash_stats()['enabled']


def test_rope_per_key_rebase_and_upper_survives_lower_overflow():
    raw=torch.randn(1,2,8,16);positioned=_apply_rope(raw)
    indices=torch.tensor([0,1,5,6,7]);retained=positioned.index_select(2,indices)
    rebased=_rebase_rope(retained,torch.arange(5)-indices)
    assert torch.allclose(rebased,_apply_rope(raw.index_select(2,indices)),atol=5e-7,rtol=1e-6)
    s=session()
    with torch.no_grad():
        thought(s,2);saved=_clone_hybrid(s.upper_checkpoint)
        upper=s.center_state['blocks'][-1]['mix']['k'].clone()
        for _ in range(12):lower(s)
        assert s.upper_tokens==2 and s.lower_tokens==3 and s.center_state['count']==5
        assert s.sash_stats()['lower_evictions']==9 and s.center_state['total_count']==14
        assert torch.equal(upper,s.center_state['blocks'][-1]['mix']['k'][:,:,:2])
        equal(saved,s.upper_checkpoint);fp32(s)


@pytest.mark.parametrize('checkpoint',[True,False])
def test_sawtooth_hybrid_checkpoint_policy_pending_and_clones(checkpoint):
    s=session(checkpoint=checkpoint,lower=2)
    with torch.no_grad():
        thought(s,2);snapshot=_clone_hybrid(s.upper_checkpoint)
        for live,saved in zip(s.center_state['blocks'],s.upper_checkpoint['center_state']['blocks']):
            assert live['lattice'].data_ptr()!=saved['lattice'].data_ptr()
            if 'S' in live['mix']:assert live['mix']['S'].data_ptr()!=saved['mix']['S'].data_ptr()
        lower(s,2);latest=_clone_hybrid(s.center_state)
        # Independent native math reference after an Upper-boundary restore or KV-only reset.
        reference=session(checkpoint=checkpoint,lower=2)
        reference.center_state=_clone_hybrid(snapshot['center_state'] if checkpoint else latest)
        reference.center_state['total_count']=s.center_state['total_count']
        if not checkpoint:
            for block,upper in zip(reference.center_state['blocks'],snapshot['center_state']['blocks']):
                if 'k' in block['mix']:
                    for name in ('k','v','pending_v','rope_offset'):block['mix'][name]=_clone_hybrid(upper['mix'][name])
            reference.center_state['count']=2
        tokens=torch.randn(1,1,64)
        with reference._lock:
            reference._active=True;reference.upper_tokens=2;reference._sash_promoting=True
            try:expected=reference._append(tokens,'thought')
            finally:reference._active=False
        out=s.commit_thought(tokens=tokens,stamp=s.stamp(s.event_seq+1))
        assert torch.allclose(out['hidden'],expected,atol=1e-6,rtol=1e-5)
        assert s.lower_tokens==0 and s.upper_tokens==3 and s.center_state['total_count']==5
        mix=s.center_state['blocks'][-1]['mix']
        assert mix['k'].size(2)==3 and mix['v'].size(2)==2 and mix['pending_v'].size(2)==1
        fp32(s)
        # Empty all Lower before appending another full-size Lower event.
        lower(s,2);lower(s,2)
        assert s.center_state['blocks'][-1]['mix']['v'].size(2)==s.center_state['count']-1


def test_upper_whole_episode_limits_text_path_and_reset():
    s=session(upper=4,lower=3,episodes=2)
    with torch.no_grad():
        thought(s,2,'a');lower(s);thought(s,2,'b');lower(s);thought(s,2,'c')
        assert [e['summary_tag'] for e in s.upper_episodes]==['b','c']
        assert s.upper_tokens==4 and s.upper_evictions==1 and s.sawtooth_resets==3
        thought(s,3,'d')
        assert s.upper_tokens==3 and len(s.upper_episodes)==1 and s.upper_evictions==3
    text=session(upper=24,lower=4,episodes=1)
    with torch.no_grad():
        text.commit_thought(text_ids=torch.tensor([[65,66,67,68]]),stamp=text.stamp(1))
        assert text.upper_tokens>0 and text.text_cache is not None and text.lower_tokens==0
        saved=_clone_hybrid(text.upper_checkpoint)
        lower(text)
        text.consume_text(torch.tensor([[71,72]]),text.stamp(2),boundary_replay={0:torch.ones(1,6,dtype=torch.bool)})
        equal(saved,text.upper_checkpoint)
        text.commit_thought(text_ids=torch.tensor([[69,70]]),stamp=text.stamp(3))
        assert len(text.upper_episodes)==1 and text.upper_evictions==1 and text.center_state['total_count']>=text.upper_tokens+1
        fp32(text)
    text.reset();assert text.upper_checkpoint is None and text.center_state is None
    assert text.sash_stats()==dict(enabled=True,upper_episodes=0,upper_tokens=0,lower_tokens=0,total_tokens=0,sawtooth_resets=0,upper_evictions=0,lower_evictions=0)


def test_atomic_rollback_and_action_readout_after_thought(monkeypatch):
    s=session()
    with torch.no_grad():
        thought(s);lower(s)
        before=dict(center=s.center_state,cache=s.text_cache,checkpoint=s.upper_checkpoint,stats=s.sash_stats(),revision=s.revision,seq=s.event_seq,hidden=s.last_hidden,tape=s.tape)
        with pytest.raises(SessionConflict):thought(s,6)
        assert s.center_state is before['center'] and s.upper_checkpoint is before['checkpoint'] and s.sash_stats()==before['stats']
        with pytest.raises(SessionConflict):lower(s,4)
        def fail(*args):raise RuntimeError('injected post-write failure')
        mount=s._mount_leaf;monkeypatch.setattr(s,'_mount_leaf',fail)
        with pytest.raises(RuntimeError):thought(s,1)
        monkeypatch.setattr(s,'_mount_leaf',mount)
        assert s.center_state is before['center'] and s.text_cache is before['cache'] and s.last_hidden is before['hidden']
        assert s.upper_checkpoint is before['checkpoint'] and s.tape is before['tape'] and s.sash_stats()==before['stats']
        assert s.revision==before['revision'] and s.event_seq==before['seq']
        out=s.consume_action(ActionState(),s.stamp(s.event_seq+1));assert torch.equal(s.action_readout(),out['hidden'])
        fp32(s)


def test_all_lower_modal_dispatch_event_budget_and_graph_invalidation():
    from hnets.vision_hit import VisionPacket
    from hnets.audio_hnet import AudioCentralAdapter,AudioPacket
    s=MultimodalSession(model(),audio_adapter=AudioCentralAdapter(64,6),max_center_tokens=16,sash_config=SashConfig(3,8,8))
    with torch.no_grad():
        thought(s,2)
        s.consume_vision(VisionPacket(torch.randn(1,2,64),torch.ones(1,2,dtype=torch.bool),torch.rand(1,2,2),torch.ones(1,2,4)/4),s.stamp(2,frame_seq=1))
        s.consume_audio(AudioPacket(torch.randn(1,2,64),torch.ones(1,2,dtype=torch.bool),torch.tensor([[0,1]]),torch.zeros(1,2,6),torch.zeros(1,2,dtype=torch.bool)),s.stamp(3))
        s.consume_action(ActionState(),s.stamp(4))
        s.consume_text(torch.tensor([[65,66]]),s.stamp(5),boundary_replay={0:torch.ones(1,2,dtype=torch.bool)})
        lower(s,2)
        assert s.upper_tokens==2 and s.lower_tokens==8 and s.lower_evictions==1
        before=s.center_state;stats=s.sash_stats();cache=s.text_cache
        with pytest.raises(SessionConflict,match='single event'):
            s.consume_text(torch.tensor([[65]*9]),s.stamp(7),boundary_replay={0:torch.ones(1,11,dtype=torch.bool)})
        assert s.center_state is before and s.text_cache is cache and s.sash_stats()==stats
        class Spy:
            max_center_tokens=None
            def __init__(self):self.clears=0
            def validate(self,*args):pass
            def run(self,key,fn,args):return fn(*args)
            def clear(self):self.clears+=1
        spy=Spy();s.graph_runner=spy
        thought(s,1);assert spy.clears>0 and s.lower_tokens==0
        clears=spy.clears;s.reset();assert spy.clears>clears


def test_initial_lower_reset_and_fp32_states_under_cpu_bfloat16():
    s=session(lower=2)
    with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16):
        lower(s,2)
        assert s.upper_checkpoint is None and 'pending_v' in s.center_state['blocks'][-1]['mix']
        thought(s,1)
        assert s.lower_tokens==0 and s.center_state['count']==1
        assert s.center_state['blocks'][-1]['mix']['v'].size(2)==0
        fp32(s)
        lower(s,2);lower(s,2);thought(s,1)
        fp32(s)
        assert s.center_state['blocks'][-1]['mix']['k'].dtype==torch.bfloat16


def test_new_thought_reads_old_upper_before_whole_episode_eviction():
    s=session(upper=4,lower=1,episodes=2)
    with torch.no_grad():
        thought(s,4)
        tokens=torch.randn(1,4,64);before=_clone_hybrid(s.center_state)
        expected,_=_stream_center(s.center,tokens,before,torch.arange(4,8).reshape(1,-1),s.central_cum_ratio)
        out=s.commit_thought(tokens=tokens,stamp=s.stamp(2))
        assert torch.allclose(out['hidden'],expected,atol=1e-6,rtol=1e-5)
        assert s.upper_tokens==4 and s.upper_evictions==1 and len(s.upper_episodes)==1
        assert s.center_state['count']==4 and s.center_state['total_count']==8
