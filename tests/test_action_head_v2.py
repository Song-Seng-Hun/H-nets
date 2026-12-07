from dataclasses import replace
import pytest
import torch
from hnets.action_head_v2 import ActionHNetV2,ActionV2Config
from hnets.action_v2 import ActionStateV2,MotionSpec,ActionChunkV2
from hnets.action_codec import ActionState


def model(horizon=4):
    torch.set_num_threads(1);torch.manual_seed(65)
    return ActionHNetV2(ActionV2Config(d_center=32,hidden_dim=32,horizon=horizon))


def targets():
    return dict(dx=torch.full((1,4),5.3),dy=torch.full((1,4),-.3),
        channels=torch.zeros(1,4,112,dtype=torch.long),wheel=torch.zeros(1,4,dtype=torch.long),
        text=torch.zeros(1,4,dtype=torch.long),channel_label_mask=torch.ones(1,4,112,dtype=torch.bool),
        training_capabilities=torch.ones(1,4,112,dtype=torch.bool))


def test_joint_grid_ties_square_corner_and_unconstrained_teacher_loss():
    m=model();d=m.decoder
    xy=torch.tensor([[[5.,.3],[32.,32.],[256.,256.],[-256.,-256.]]])
    ids=d.anchor_targets(xy)
    assert torch.equal(d.anchors[ids],torch.tensor([[[0.,0.],[0.,0.],[256.,256.],[-256.,-256.]]]))
    t=targets();t['dx'][0,0]=256;t['dy'][0,0]=256;t['channels'][0,0,63]=1
    with torch.no_grad():d.residual_head.weight.zero_();d.residual_head.bias.fill_(64)
    out=m.compute_action_losses(torch.randn(1,33,32),[ActionStateV2()],t)
    out['loss'].backward()
    assert out['loss'].isfinite() and d.residual_head.bias.grad.abs().sum()>0
    assert out['observed_targets']==448 and not out['commands'].any() # unknown caps stay false
    assert out['residual_clamped'].all()
    assert all(p.grad is None or p.grad.isfinite().all() for p in m.parameters())
    assert out['losses']['channels']>0 # observed F5 still supervised despite unsupported actuator
    force(m,64.,64.,anchor=80)
    corner=m(torch.randn(1,33,32),[ActionStateV2(profile='game_raw_counts',cursor_position_valid=False)])
    assert (corner['motion']==256).all() and corner['range_clamped'].all()


def test_known_false_training_capability_zero_gradient_despite_observed_label():
    m=model();t=targets();t['training_capabilities'][:,:,63]=False;t['channels'][:,:,63]=1
    out=m.compute_action_losses(torch.randn(1,33,32),[ActionStateV2()],t)
    out['loss'].backward()
    assert out['observed_targets']==448 and out['supervised_targets']==444 and out['masked_capability_targets']==4
    assert not m.decoder.channel_head.weight.grad.view(112,4,-1)[63].any()
    assert not m.decoder.channel_head.bias.grad.view(112,4)[63].any()


def test_authority_not_neural_input_but_legal_decode_still_enforced():
    m=model();force(m,5.,.3);x=torch.randn(1,33,32)
    held=[False]*112;held[3]=True
    a=ActionStateV2(held=tuple(held))
    owned=[False]*112;owned[3]=True;caps=[False]*112;caps[3]=True
    b=replace(a,owned=tuple(owned),supported=tuple(caps))
    with torch.no_grad():m.decoder.channel_head.bias.view(112,4)[3,2]=40
    first=m(x,[a]);second=m(x,[b])
    for key in ('coarse_logits','residual','unclamped_motion','raw_channel_logits','motion'):
        assert torch.equal(first[key],second[key]),key
    assert first['commands'][0,0,3]==0 and second['commands'][0,0,3]==2
    assert not first['feasible'][0,0,3,2] and second['feasible'][0,0,3,2]


def test_fps_goal_loss_ignores_padded_prefix_and_text_gate():
    m=model();force(m,5.,.3);x=torch.randn(1,33,32);t=targets()
    s=ActionStateV2(profile='game_raw_counts',cursor_position_valid=False)
    mask=torch.tensor([[True,False,False,False]])
    out=m.compute_action_losses(x,[s],t,valid_steps=mask)
    predicted=m.decoder.anchors[out['teacher_anchor']]+m.decoder.residual(out['hidden'],out['teacher_anchor']).float()
    expected=torch.nn.functional.smooth_l1_loss((predicted[:,0]-torch.stack((t['dx'][:,0],t['dy'][:,0]),-1))/256,torch.zeros(1,2))
    assert torch.equal(out['losses']['goal'],expected)
    assert out['losses']['text']==0 and not out['ui_goal_valid'].any()


def force(m,dx=-.3,dy=5.,anchor=40):
    with torch.no_grad():
        d=m.decoder;d.xy_head.weight.zero_();d.xy_head.bias.fill_(-20);d.xy_head.bias[anchor]=20
        d.residual_head.weight.zero_();d.residual_head.bias.copy_(torch.tensor([dx,dy]))
        d.channel_head.weight.zero_();d.channel_head.bias.view(112,4).fill_(-20)
        d.channel_head.bias.view(112,4)[:,0]=20;d.text_head.weight.zero_();d.text_head.bias.fill_(-20)


def test_signed_fps_continuous_chunks_no_33bins_and_h1_prefix():
    m=model();force(m)
    s=ActionStateV2(profile='game_raw_counts',cursor_position_valid=False)
    binding={'motion':MotionSpec('GAME_RAW_COUNTS','raw_count',coordinate_transform_id='raw-counts:fake-v1')}
    out=m.generate_action_chunk(torch.randn(1,33,32),[s],bindings=[binding],use_cuda_graph=False)
    assert type(out['chunks'][0]) is ActionChunkV2
    assert out['chunks'][0].steps[0].dx==pytest.approx(-.3) and out['chunks'][0].steps[0].dy==5.
    assert out['cumulative_counts'][0,-1,0]<-1 and out['cumulative_counts'][0,-1,1]==20
    one=m.generate_action_chunk(torch.randn(1,33,32),[s],bindings=[binding],commit_prefix=1,first_step_only=True,use_cuda_graph=False)
    assert one['motion'].shape==(1,1,2) and len(one['chunks'][0].steps)==1
    with pytest.raises(ValueError,match='explicit raw-count'):m.generate_action_chunk(torch.randn(1,1,32),[s],use_cuda_graph=False)


def test_version_capabilities_pending_and_foreign_owned_causal_scan():
    m=model();force(m,0,0)
    with pytest.raises(ValueError,match='ActionStateV2'):m(torch.randn(1,1,32),[ActionState()])
    # Repeated DOWN on somebody else's held key must not acquire ownership for a later UP.
    with torch.no_grad():
        bias=m.decoder.channel_head.bias.view(112,4);bias[3,0]=-20;bias[3,1]=30;bias[4,3]=30
    held=[False]*112;held[3]=True;pending=[False]*112;pending[4]=True;held[4]=True
    caps=[False]*112;caps[3]=caps[4]=True
    s=ActionStateV2(held=tuple(held),pending_tap=tuple(pending),supported=tuple(caps))
    out=m(torch.randn(1,33,32),[s])
    assert (out['commands'][0,:,3]==1).all()
    assert not out['feasible'][0,:,3,2].any()
    assert out['commands'][0,0,4]==0 and out['commands'][0,1,4]==3
    assert not out['commands'][0,:,63:].any()


def test_profile_objective_fps_not_uv_and_padding_masks():
    m=model();x=torch.randn(1,33,32);t=targets()
    s=ActionStateV2(profile='game_raw_counts',cursor_position_valid=False)
    a=m.compute_action_losses(x,[s],t)
    b=m.compute_action_losses(x,[replace(s,cursor_uv=(1.,1.))],t)
    assert torch.equal(a['losses']['goal'],b['losses']['goal']) and a['losses']['goal']>0
    z=m.compute_action_losses(x,[s],t,valid_steps=torch.zeros(1,4,dtype=torch.bool))
    assert z['loss']==0 and not z['motion'].any()
    t['dx']=torch.ones(1,4,dtype=torch.bool)
    with pytest.raises(ValueError,match='invalid v2 target'):m.compute_action_losses(x,[s],t)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA opt-in')
def test_cuda_nonzero_native_auto_reset_replay_exact():
    import os
    if os.environ.get('HNETS_GPU_TEST')!='1':pytest.skip('GPU opt-in')
    m=model().cuda().eval();force(m)
    x=torch.randn(1,33,32,device='cuda');s=ActionStateV2()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        a=m(x,[s],use_cuda_graph=False);b=m(x,[s],use_cuda_graph=None)
        for k in a:
            if torch.is_tensor(a[k]):assert torch.equal(a[k],b[k]),k
        assert b['motion'].abs().sum()>0
        held=[False]*112;held[3]=True;caps=[False]*112;caps[3]=True
        changed=replace(s,held=tuple(held),supported=tuple(caps))
        c=m(x,[changed],use_cuda_graph=None);d=m(x,[changed],use_cuda_graph=False)
        for k in c:
            if torch.is_tensor(c[k]):assert torch.equal(c[k],d[k]),k
        m.clear_cuda_graphs()
        e=m(x,[s],use_cuda_graph=None)
        for k in a:
            if torch.is_tensor(a[k]):assert torch.equal(a[k],e[k]),k
