"""CPU contracts for masked slots-only latent prediction and frozen EMA teacher."""
import copy
import inspect
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
import torch
from hnets import VisionJEPAConfig,VisionJEPAPredictor,VisionJEPAModel,block_patch_mask,update_ema
from hnets.vision_hit import VisionHiTConfig


def configs(mode='fixed'):
    v=VisionHiTConfig(img_size=32,patch_size=4,d_lv1=16,d_lv2=32,d_lv3=48,
        heads_lv1=2,heads_lv2=4,heads_lv3=6,window_size=2,num_slots=8,ffn_mult=2.,
        encoder_downsample='pixelunshuffle',grouping_mode=mode,grouping_spatial_scale=2.,grouping_spatial_decay=.25)
    j=VisionJEPAConfig(predictor_dim=32,predictor_heads=4,predictor_depth=2,ssl_dim=16,sigreg_num_slices=8)
    return v,j


def model(mode='fixed'):
    torch.set_num_threads(2);torch.manual_seed(323)
    return VisionJEPAModel(*configs(mode))


def test_block_masks_bounds_determinism_and_validation():
    for grid in ((8,8),(2,2),(1,2)):
        a=block_patch_mask(4,grid,generator=torch.Generator().manual_seed(10))
        b=block_patch_mask(4,grid,generator=torch.Generator().manual_seed(10))
        assert torch.equal(a,b) and a.dtype==torch.bool and a.shape==(4,grid[0]*grid[1])
        counts=a.sum(1);assert (counts>=1).all() and (counts<grid[0]*grid[1]).all()
        assert (counts<=int(grid[0]*grid[1]*.75)).all()
    a=block_patch_mask(3,(8,8),min_masked=20,num_blocks=1,scale=(.01,.01),generator=torch.Generator().manual_seed(1))
    assert (a.sum(1)==20).all()
    for kw in ({'batch_size':0},{'grid_hw':(1,1)},{'num_blocks':0},{'scale':(.2,.1)},{'scale':(0.,.2)},
               {'aspect_ratio':(0.,2.)},{'min_masked':64},{'min_masked':50},{'max_mask_ratio':1.},{'generator':'bad'}):
        args=dict(batch_size=2,grid_hw=(8,8));args.update(kw)
        with pytest.raises(ValueError):block_patch_mask(**args)


@pytest.mark.parametrize('mode',['fixed','dynamic_merge'])
def test_teacher_isolation_gradient_flow_and_ema(mode):
    m=model(mode).train();assert m.training and not m.teacher.training
    assert all(not p.requires_grad for p in m.teacher.parameters())
    image=torch.rand(2,3,32,32)
    teacher_before=copy.deepcopy(m.teacher.state_dict())
    loss,metrics,outputs=m.forward_with_outputs(image,generator=torch.Generator().manual_seed(9))
    assert loss.ndim==0 and torch.isfinite(loss)
    assert set(metrics)=={'jepa_loss','sigreg_loss','aux_loss','mask_ratio','total_loss','h1_sigreg_loss'}
    assert all(torch.is_tensor(v) and not v.requires_grad for v in metrics.values())
    expected=(metrics['jepa_loss']+m.jepa_cfg.sigreg_weight*metrics['sigreg_loss']
              +m.jepa_cfg.aux_weight*metrics['aux_loss']+m.jepa_cfg.h1_sigreg_weight*metrics['h1_sigreg_loss'])
    torch.testing.assert_close(loss.detach(),expected)
    mask=outputs['target_mask']
    assert outputs['pred_h1'].shape==(2,64,16) and not outputs['target_h1'].requires_grad
    assert (mask.sum(1)>0).all() and (mask.sum(1)<64).all()
    loss.backward()
    assert all(p.grad is None for p in m.teacher.parameters())
    params=[m.student.patch_embed.proj.weight,m.predictor.blocks[0].kv_proj.weight,
            m.predictor.mask_token,m.predictor.head[1].weight,m.ssl_proj[1].weight]
    if mode=='dynamic_merge':params += [m.student.grouper.key_proj.weight,m.student.grouper.slot_queries]
    for p in params:assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
    for k,v in teacher_before.items():assert torch.equal(v,m.teacher.state_dict()[k])
    # Controlled weight delta: EMA is a smooth explicit update, not a forward side effect.
    name,s=next(iter(m.student.named_parameters()));t=dict(m.teacher.named_parameters())[name]
    old=t.detach().clone()
    with torch.no_grad():s.add_(.1)
    expected=.5*old+.5*s.detach();m.update_ema(.5)
    torch.testing.assert_close(t,expected);assert not torch.equal(t,old)
    assert all(p.grad is None for p in m.teacher.parameters())


@pytest.mark.parametrize('mode',['fixed','dynamic_merge'])
def test_strict_no_target_pixel_leakage(mode):
    m=model(mode).eval();image=torch.rand(2,3,32,32,requires_grad=True)
    mask=block_patch_mask(2,(8,8),generator=torch.Generator().manual_seed(17))
    pixels=mask.view(2,8,8).repeat_interleave(4,1).repeat_interleave(4,2)[:,None].expand_as(image)
    loss,_,a=m.forward_with_outputs(image,target_mask=mask)
    altered=image.detach().clone();altered[pixels]=999.
    _,_,b=m.forward_with_outputs(altered,target_mask=mask)
    assert torch.equal(a['student_images'],b['student_images'])
    assert torch.equal(a['student_packet'].tokens,b['student_packet'].tokens)
    assert torch.equal(a['student_packet'].slot_coords,b['student_packet'].slot_coords)
    assert torch.equal(a['pred_h1'],b['pred_h1'])
    # Teacher targets may legitimately change: only student information is invariant.
    loss.backward();assert image.grad[pixels].abs().sum()==0 and image.grad[~pixels].abs().sum()>0
    assert all(p.grad is None for p in m.teacher.parameters())


def test_predictor_slots_only_batch_independence_and_forward_validation():
    v,j=configs();p=VisionJEPAPredictor(v,j).eval()
    x=torch.randn(2,8,48,requires_grad=True);coords=torch.rand(2,8,2);mask=torch.zeros(2,64,dtype=torch.bool)
    mask[:,:30]=True
    a=p(x,coords,(8,8),mask);other=x.detach().clone();other[1]+=10
    b=p(other,coords,(8,8),mask)
    assert torch.equal(a[0],b[0]) and not torch.equal(a[1],b[1])
    assert '.item(' not in inspect.getsource(VisionJEPAPredictor.forward)
    a.square().mean().backward();assert x.grad.abs().sum()>0
    with pytest.raises(ValueError):p(x,coords,(8,8),mask.float())
    with pytest.raises(ValueError):VisionJEPAConfig(predictor_dim=30)
    m=model().train();m.teacher.train() # explicit external mode is restored after target evaluation
    loss,_=m(torch.rand(1,3,32,32),generator=torch.Generator().manual_seed(2))
    assert m.training and m.teacher.training and torch.isfinite(loss)
    for bad in (torch.zeros(1,64,dtype=torch.bool),torch.ones(1,64,dtype=torch.bool),torch.ones(1,63,dtype=torch.bool)):
        with pytest.raises(ValueError):m(torch.rand(1,3,32,32),target_mask=bad)


def test_standalone_ema_validation_endpoints_and_no_partial_update():
    s=torch.nn.Sequential(torch.nn.Linear(2,2),torch.nn.Linear(2,2))
    t=copy.deepcopy(s).requires_grad_(False)
    for val in (-1.,1.1,float('nan')):
        with pytest.raises(ValueError):update_ema(s,t,val)
    with pytest.raises(ValueError):update_ema(s,s,.5)
    before=copy.deepcopy(t.state_dict());wrong=torch.nn.Sequential(torch.nn.Linear(2,2),torch.nn.Linear(3,3))
    with pytest.raises(ValueError):update_ema(wrong,t,.5)
    for k,v in before.items():assert torch.equal(v,t.state_dict()[k])
    with torch.no_grad():s[0].weight.add_(1)
    update_ema(s,t,1.);assert torch.equal(before['0.weight'],t[0].weight)
    update_ema(s,t,0.);assert torch.equal(s[0].weight,t[0].weight)


def test_cpu_autocast_and_torch_free_package_import():
    m=model('dynamic_merge');x=torch.rand(2,3,32,32)
    with torch.autocast('cpu',dtype=torch.bfloat16):loss,metrics=m(x,generator=torch.Generator().manual_seed(11))
    assert loss.dtype==torch.float32 and torch.isfinite(loss)
    loss.backward();assert torch.isfinite(m.ssl_proj[1].weight.grad).all()
    root=str(Path(__file__).resolve().parents[1])
    subprocess.run([sys.executable,'-I','-B','-c',f"import sys;sys.path.insert(0,{root!r});import hnets;assert 'torch' not in sys.modules"],check=True)


def test_visible_h1_sigreg_background_registers_and_ema():
    """Visible-only regularizer must train h1 without reading hidden pixels; registers retain K."""
    from dataclasses import replace
    v,j=configs('dynamic_merge');v=replace(v,grouping_bg_sink=True,grouping_dc_residual=False,n_registers=4)
    for bad in (-1.,float('nan'),float('inf'),True):
        with pytest.raises(ValueError):replace(j,h1_sigreg_weight=bad)
    m=VisionJEPAModel(v,replace(j,h1_sigreg_weight=.1)).train()
    x=torch.rand(2,3,32,32,requires_grad=True)
    mask=block_patch_mask(2,(8,8),generator=torch.Generator().manual_seed(19))
    rng=torch.get_rng_state()
    loss,metrics,a=m.forward_with_outputs(x,target_mask=mask)
    assert metrics['h1_sigreg_loss']>0 and torch.isfinite(loss)
    expected=metrics['jepa_loss']+.1*metrics['sigreg_loss']+.01*metrics['aux_loss']+.1*metrics['h1_sigreg_loss']
    torch.testing.assert_close(loss.detach(),expected)
    a['student_cache'].h1.retain_grad()
    loss.backward()
    assert a['student_packet'].tokens.shape==(2,8,48)
    for p in (m.student.patch_embed.proj.weight,m.student.lv3_registers):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
    assert all(p.grad is None for p in m.teacher.parameters())
    pixels=mask.view(2,8,8).repeat_interleave(4,1).repeat_interleave(4,2)[:,None].expand_as(x)
    assert x.grad[pixels].abs().sum()==0 and x.grad[~pixels].abs().sum()>0
    changed=x.detach().clone();changed[pixels]=999.
    torch.set_rng_state(rng)
    _,other,b=m.forward_with_outputs(changed,target_mask=mask)
    assert torch.equal(a['pred_h1'],b['pred_h1']) and torch.equal(a['student_packet'].tokens,b['student_packet'].tokens)
    assert torch.equal(metrics['h1_sigreg_loss'],other['h1_sigreg_loss'])
    reg=m.teacher.lv3_registers.detach().clone()
    with torch.no_grad():m.student.lv3_registers.add_(.1)
    m.update_ema(.5)
    torch.testing.assert_close(m.teacher.lv3_registers,reg*.5+m.student.lv3_registers*.5)


def test_h1_sigreg_disabled_has_no_extra_rng_or_parameters():
    """Disabled option must preserve objective/RNG and checkpoint parameter names."""
    from dataclasses import replace
    v,j=configs('dynamic_merge');a=VisionJEPAModel(v,replace(j,h1_sigreg_weight=0.))
    b=VisionJEPAModel(v,replace(j,h1_sigreg_weight=0.))
    b.load_state_dict(a.state_dict(),strict=True)
    x=torch.rand(2,3,32,32);mask=block_patch_mask(2,(8,8))
    rng=torch.get_rng_state();loss,metrics=a(x,target_mask=mask);after=torch.get_rng_state()
    torch.set_rng_state(rng);other,other_metrics=b(x,target_mask=mask)
    assert torch.equal(loss,other) and torch.equal(after,torch.get_rng_state())
    assert metrics['h1_sigreg_loss'].item()==0 and other_metrics['h1_sigreg_loss'].item()==0
