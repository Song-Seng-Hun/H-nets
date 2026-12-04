"""Rectangular cache, JEPA/ROI and supported decoder contracts; CPU only."""
from dataclasses import replace
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
import torch
from hnets.vision_hit import VisionHiTConfig,VisionHiTEncoder,VisionHiTAutoEncoder,VisionHiTDecoder,crop_and_resize_rois
from hnets.vision_jepa import VisionJEPAConfig,VisionJEPAModel,block_patch_mask


def cfg(size=(96,160),**kw):
    base=dict(img_size=size,patch_size=8,window_size=4,d_lv1=16,d_lv2=32,d_lv3=64,
        heads_lv1=2,heads_lv2=4,heads_lv3=4,num_slots=8,ffn_mult=2.)
    base.update(kw)
    return VisionHiTConfig(**base)


def test_config_geometry_and_square_tuple_equivalence():
    """Reject invalid geometry early and preserve scalar square API/weights/outputs."""
    torch.set_num_threads(2)
    assert VisionHiTConfig().img_size==256 and VisionHiTConfig().img_hw==(256,256)
    for size in ((96,160),(128,224),(192,320),(256,448)):
        assert cfg(size).img_hw==size
    for size in (0,-1,True,32.,(96,),[96,160],(0,160),(96,False),(96,159),(88,160)):
        with pytest.raises(ValueError):cfg(size)
    for kw in ({'grouping_mode':'fixed'},{'with_decoder':True}):
        with pytest.raises(ValueError):cfg(**kw)
    with pytest.raises(ValueError):VisionHiTDecoder(cfg())
    with pytest.raises(ValueError):VisionHiTAutoEncoder(cfg())
    for mode in ('fixed','dynamic_merge'):
        torch.manual_seed(97);a=VisionHiTEncoder(cfg(64,grouping_mode=mode)).eval()
        torch.manual_seed(97);b=VisionHiTEncoder(cfg((64,64),grouping_mode=mode)).eval()
        assert a.state_dict().keys()==b.state_dict().keys()
        assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
        x=torch.rand(2,3,64,64)
        with torch.no_grad():
            p,c=a.encode_with_cache(x);q,d=b.encode_with_cache(x)
            assert torch.equal(p.tokens,q.tokens) and torch.equal(c.h2,d.h2)


@pytest.mark.parametrize('size',[(96,160),(128,224)])
def test_rectangular_encoder_cache_roi_and_batch_independence(size):
    """Incompatible unused Lv2 must not crash, and ROI maps must respect two axes."""
    torch.set_num_threads(2);torch.manual_seed(91)
    c=cfg(size);e=VisionHiTEncoder(c).eval();x=torch.rand(2,3,*size)
    p,cache=e.encode_with_cache(x)
    gh,gw=(n//8 for n in size)
    assert p.tokens.shape==(2,8,64) and cache.grid_lv1==(gh,gw) and cache.grid_lv2==(gh//2,gw//2)
    assert cache.h2 is None and cache.h1.shape==(2,gh*gw,16)
    assert cache.attn_weights.shape==(2,8,(gh//2)*(gw//2))
    assert cache.lv1_assign.shape==(2,8,gh*gw)
    assert torch.equal(e(x).tokens,p.tokens) and torch.isfinite(cache.aux_loss)
    assert (p.slot_coords>=0).all() and (p.slot_coords<=1).all()
    changed=x.clone();changed[1]=torch.rand_like(changed[1])
    assert torch.equal(p.tokens[0],e(changed).tokens[0])
    assert torch.equal(e.encode_with_rois(x)[0].tokens,p.tokens)
    assert len(e.encode_with_rois(x,[],max_rois=0))==1
    full=torch.rand(2,3,size[0]+16,size[1]+32)
    shared=[(.1,.2,.5,.8),(.3,.1,.9,.7)]
    for boxes in (shared,torch.tensor([shared,[(.2,.1,.8,.7),(.1,.3,.7,.9)]])):
        views=e.encode_with_rois(full,boxes)
        crops=crop_and_resize_rois(full,boxes,size)
        assert len(views)==3 and crops.shape==(2,2,3,*size)
        all_boxes=torch.as_tensor(boxes)
        if all_boxes.ndim==2:all_boxes=all_boxes[None].expand(2,-1,-1)
        for m in range(2):
            local=e(crops[:,m]);box=all_boxes[:,m]
            expected=box[:,None,:2]+local.slot_coords*(box[:,None,2:]-box[:,None,:2])
            torch.testing.assert_close(views[m+1].slot_coords,expected,atol=1e-6,rtol=0)
            torch.testing.assert_close(views[m+1].tokens,local.tokens,atol=1e-6,rtol=1e-5)
            assert views[m+1].view_id==m+1


@pytest.mark.parametrize('size',[(96,160),(128,224)])
def test_rectangular_jepa_mask_gradients_no_leak_and_ema(size):
    """Native rectangular targets/masks must train h1 without hidden-pixel leakage."""
    torch.set_num_threads(2);torch.manual_seed(112)
    c=cfg(size);j=VisionJEPAConfig(predictor_dim=32,predictor_heads=4,ssl_dim=16,sigreg_num_slices=8)
    m=VisionJEPAModel(c,j).train();x=torch.rand(2,3,*size,requires_grad=True)
    gh,gw=(n//8 for n in size)
    mask=block_patch_mask(2,(gh,gw),generator=torch.Generator().manual_seed(12))
    loss,metrics,a=m.forward_with_outputs(x,target_mask=mask)
    assert torch.isfinite(loss) and metrics['h1_sigreg_loss']>0
    assert a['pred_h1'].shape==(2,gh*gw,16) and a['student_cache'].h2 is None
    loss.backward()
    for p in (m.student.patch_embed.proj.weight,m.student.lv3_registers,m.predictor.head[1].weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
    assert all(p.grad is None for p in m.teacher.parameters())
    pixels=mask.reshape(2,gh,gw).repeat_interleave(8,1).repeat_interleave(8,2)[:,None].expand_as(x)
    assert x.grad[pixels].abs().sum()==0
    corrupt=x.detach().clone();corrupt[pixels]=999.
    _,_,b=m.forward_with_outputs(corrupt,target_mask=mask)
    assert torch.equal(a['pred_h1'],b['pred_h1']) and torch.equal(a['student_packet'].tokens,b['student_packet'].tokens)
    old=m.teacher.patch_embed.proj.weight.detach().clone()
    with torch.no_grad():m.student.patch_embed.proj.weight.add_(.1)
    m.update_ema(.5)
    torch.testing.assert_close(m.teacher.patch_embed.proj.weight,.5*old+.5*m.student.patch_embed.proj.weight)
    with pytest.raises(ValueError):m(torch.rand(2,3,size[1],size[0]))


@pytest.mark.parametrize('mode',['fixed','dynamic_merge'])
def test_compatible_rectangular_decoder_and_flow_shape(mode):
    """Rectangular decoder/flow must retain compatible Lv2 cache and native output shape."""
    torch.set_num_threads(2);torch.manual_seed(32)
    c=cfg((64,96),window_size=2,with_decoder=True,grouping_mode=mode)
    m=VisionHiTAutoEncoder(c).eval();x=torch.rand(1,3,64,96)
    p,cache=m.encoder.encode_with_cache(x)
    assert cache.h2.shape==(1,24,32)
    for skip in (False,True):assert m.decoder(p.tokens,cache,allow_skip=skip).shape==x.shape
    rec,_,mask=m.masked_reconstruct(x,generator=torch.Generator().manual_seed(9))
    assert rec.shape==x.shape and mask.shape==(1,96)
    rec.square().mean().backward();assert torch.isfinite(m.encoder.patch_embed.proj.weight.grad).all()
    assert m.sample_images(1,steps=1).shape==x.shape
    # A decoder with another valid config must reject encoder-only unsupported cache.
    _,bad_cache=VisionHiTEncoder(cfg()).encode_with_cache(torch.rand(1,3,96,160))
    with pytest.raises(ValueError):m.decoder(p.tokens,bad_cache)
