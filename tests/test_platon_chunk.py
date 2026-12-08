"""Chunk semantics at actual Text/Audio stream owners."""
import torch
from test_platon_unified import make_model,flat


def test_text_chunk_is_sequential_ar_and_preserves_input_cache():
    model=make_model();text=model.text;memory=torch.randn(1,33,192)
    state=text.initial_state();before=[t.clone() for t in flat(state)];previous=torch.tensor([[257]]);valid=torch.ones(1,dtype=torch.bool)
    with torch.no_grad():
        logits,ids,new=text.readout_chunk(memory,previous,state,valid,count=4,use_cuda_graph=False)
        manual=[];chosen=[];s=state;p=previous
        for _ in range(4):
            row,s=text.readout_step(memory,p,s,valid,use_cuda_graph=False)
            p=row[:,:,:256].argmax(-1);manual.append(row);chosen.append(p)
    assert torch.equal(logits,torch.cat(manual,1)) and torch.equal(ids,torch.cat(chosen,1))
    assert all(torch.equal(a,b) for a,b in zip(flat(new),flat(s)))
    assert all(torch.equal(a,b) for a,b in zip(before,flat(state)))


def test_audio_chunk_matches_continuous_tick_reference_and_checkpoint_resume():
    model=make_model(True);audio=model.audio
    with torch.no_grad():audio.core.decoder.flow_head.v_out.weight.normal_(0,.01)
    memory=torch.randn(1,35,192);noise=torch.randn(1,4,3,160);state=audio.initial_state();old=[t.clone() for t in flat(state)]
    with torch.no_grad():
        chunk,checkpoints=audio.readout_chunk(memory,state,noise,use_cuda_graph=False)
        s=state;rows=[]
        for i in range(4):
            row,s=audio.readout_tick(memory,s,noise[:,i],use_cuda_graph=False);rows.append(row)
            assert all(torch.equal(a,b) for a,b in zip(flat(s),flat(checkpoints[i])))
        resumed,next_state=audio.readout_tick(memory,checkpoints[0],noise[:,1],use_cuda_graph=False)
    for key in chunk:assert torch.equal(chunk[key],torch.stack([r[key] for r in rows],1))
    assert chunk['valid'].sum()==10 and torch.equal(resumed['mel'],rows[1]['mel'])
    assert all(torch.equal(a,b) for a,b in zip(flat(next_state),flat(checkpoints[1])))
    assert all(torch.equal(a,b) for a,b in zip(old,flat(state)))


def test_flow4_is_explicit_finite_diagnostic_with_same_weight_namespace():
    from hnets.audio_stream import AudioARStream
    torch.set_num_threads(1);a=AudioARStream(dims=(64,128,192),flow_steps=8);b=AudioARStream(dims=(64,128,192),flow_steps=4)
    b.load_state_dict(a.state_dict(),strict=True)
    assert a.flow_times.numel()==8 and b.flow_times.numel()==4
    with torch.no_grad():
        out,_=b.readout_chunk(torch.randn(1,35,192),b.initial_state(),torch.randn(1,2,3,160),use_cuda_graph=False)
    assert torch.isfinite(out['mel']).all() and out['valid'].sum()==5


def test_silent_tick_skips_both_text_paths_and_outer_freshvision_reacts(monkeypatch):
    model=make_model();s=__import__('hnets.action_v2',fromlist=['ActionStateV2']).ActionStateV2();past=__import__('hnets.action_v2',fromlist=['ActionStepV2']).ActionStepV2('past',0)
    def forbidden(*a,**k):raise AssertionError('silent text path executed')
    monkeypatch.setattr(model.text,'encode_step',forbidden);monkeypatch.setattr(model.text,'readout_step',forbidden)
    with torch.no_grad():
        initial=model.initial_state();old_text=[t.clone() for t in flat((initial['text_in'],initial['text_out']))]
        first=model.step(torch.zeros(1,3,4,32,32),torch.tensor([[65]]),s,past,initial,text_valid=False,emit_text=False)
        saved=[t.clone() for t in flat(first['state'])]
        a=model.step(torch.zeros(1,3,4,32,32),torch.tensor([[65]]),s,past,first['state'],text_valid=False,emit_text=False)
        b=model.step(torch.ones(1,3,4,32,32),torch.tensor([[65]]),s,past,first['state'],text_valid=False,emit_text=False)
    assert first['central_wakeup'] and not a['central_wakeup'] and not b['central_wakeup']
    assert a['state']['center']['total_count']==first['state']['center']['total_count']
    assert a['text_ids'].numel()==0 and torch.equal(a['state']['previous_text'],initial['previous_text'])
    assert all(torch.equal(x,y) for x,y in zip(old_text,flat((a['state']['text_in'],a['state']['text_out']))))
    assert not torch.equal(a['action']['raw_channel_logits'],b['action']['raw_channel_logits'])
    assert all(torch.equal(x,y) for x,y in zip(saved,flat(first['state'])))


def test_horizon_exhaustion_and_explicit_boundary_wake_and_reset():
    from hnets.action_v2 import ActionStateV2,ActionStepV2
    model=make_model();model.central_every_n_ticks=4;model.action_chunk_horizon=2
    frames=torch.randn(1,3,4,32,32);state=None;rows=[]
    with torch.no_grad():
        for i in range(4):
            out=model.step(frames,torch.tensor([[65]]),ActionStateV2(),ActionStepV2('past',0),state,text_valid=False,emit_text=False,boundary=i==3)
            rows.append(out);state=out['state']
        reset=model.step(frames,torch.tensor([[65]]),ActionStateV2(),ActionStepV2('past',0),text_valid=False,emit_text=False)
    assert [r['central_wakeup'] for r in rows]==[True,False,True,True]
    assert [r['action_chunk_offset'] for r in rows]==[0,1,0,0]
    assert torch.equal(reset['action']['raw_channel_logits'],rows[0]['action']['raw_channel_logits'])


def test_outer_readout_failure_keeps_center_and_all_caches(monkeypatch):
    import pytest
    from hnets.action_v2 import ActionStateV2,ActionStepV2
    model=make_model();frames=torch.randn(1,3,4,32,32);s=ActionStateV2();past=ActionStepV2('past',0)
    with torch.no_grad():first=model.step(frames,torch.tensor([[65]]),s,past)
    state=first['state'];old=[t.clone() for t in flat(state)];revision=model.session.revision
    def fail(*a,**k):raise RuntimeError('outer injected')
    monkeypatch.setattr(model.action,'readout_step',fail)
    with torch.no_grad(),pytest.raises(RuntimeError,match='outer injected'):model.step(frames,torch.tensor([[65]]),s,past,state)
    assert model.session.revision==revision and model.session.center_state is state['center']
    assert all(torch.equal(a,b) for a,b in zip(old,flat(state)))


def test_audio_forecast_commits_elapsed_talk_only_preserves_fresh_listen_and_early_replace():
    from hnets.action_v2 import ActionStateV2,ActionStepV2
    model=make_model(True);model.central_every_n_ticks=4
    frames=torch.randn(1,3,4,32,32);mel=torch.randn(1,5,80);ac=torch.randn(1,5,8);noise=torch.randn(1,4,3,160);state=None;rows=[]
    with torch.no_grad():
        for i in range(3):
            out=model.step(frames,torch.tensor([[65]]),ActionStateV2(),ActionStepV2('past',0),state,text_valid=False,emit_text=False,mel=mel,acoustic=ac,audio_valid=torch.full((1,5),i!=2,dtype=torch.bool),audio_noise=noise,boundary=i==2)
            rows.append(out);state=out['state']
    assert [int(r['audio']['valid'].sum()) for r in rows]==[2,3,2]
    assert [int(r['state']['audio']['listen_front']['count']) for r in rows]==[5,10,10]
    assert [int(r['state']['audio']['talk_front']['count']) for r in rows]==[4,10,14]
    assert [r['central_wakeup'] for r in rows]==[True,False,True]
    assert rows[2]['action_chunk_offset']==0


def test_legacy_n1_audio_noise_3d_matches_single_tick_chunk_and_reset():
    from hnets.action_v2 import ActionStateV2,ActionStepV2
    model=make_model(True);model.central_every_n_ticks=1
    with torch.no_grad():model.audio.core.decoder.flow_head.v_out.weight.normal_(0,.01)
    frames=torch.randn(1,3,4,32,32);mel=torch.randn(1,5,80);acoustic=torch.randn(1,5,8)
    noise=torch.randn(1,3,160);valid=torch.ones(1,5,dtype=torch.bool)
    def rollout(chunk_noise):
        state=None;rows=[]
        with torch.no_grad():
            for i in range(2):
                row=model.step(frames,torch.tensor([[65+i]]),ActionStateV2(),ActionStepV2('past',0),state,
                               mel=mel,acoustic=acoustic,audio_valid=valid,
                               audio_noise=noise[:,None] if chunk_noise else noise)
                assert row['central_wakeup'] and row['state']['audio_pending'] is None
                rows.append(row);state=row['state']
        return rows
    original=rollout(False);singleton=rollout(True);reset=rollout(False)
    assert [int(row['audio']['valid'].sum()) for row in original]==[2,3]
    for a,b,c in zip(original,singleton,reset):
        ta,tb,tc=flat(a),flat(b),flat(c)
        assert len(ta)==len(tb)==len(tc)
        assert all(torch.equal(x,y) and torch.equal(x,z) for x,y,z in zip(ta,tb,tc))
