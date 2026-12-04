"""Original-frame sampling, full-frame coordinates, budget and adapter contracts."""
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
import torch
import torch.nn.functional as F
from hnets import crop_and_resize_rois,merge_vision_packets
from hnets.vision_hit import VisionHiTConfig,VisionHiTEncoder,CentralPrefixAdapter
from test_vision_hit import _tiny_lm


def encoder(mode='dynamic_merge'):
    torch.set_num_threads(2);torch.manual_seed(641)
    return VisionHiTEncoder(VisionHiTConfig(img_size=32,patch_size=4,window_size=2,
        d_lv1=16,d_lv2=32,d_lv3=64,heads_lv1=2,heads_lv2=4,heads_lv3=4,
        num_slots=4,ffn_mult=2.,grouping_mode=mode)).eval()


def test_pixel_center_crops_detail_gradients_and_input_validation():
    """Downsampled-away detail must survive crops taken from original pixels."""
    full=torch.zeros(2,3,128,128)
    checker=((torch.arange(32)[:,None]+torch.arange(32)[None,:])%2)*2.-1.
    full[:,:,32:64,32:64]=checker
    full.requires_grad_()
    boxes=[(.25,.25,.5,.5)]
    roi=crop_and_resize_rois(full,boxes,32)
    assert roi.shape==(2,1,3,32,32)
    assert torch.equal(roi[:,0],checker.expand(2,3,-1,-1))
    global_view=F.interpolate(full,size=(32,32),mode='bilinear',align_corners=False)
    assert global_view.abs().sum()==0 and roi.abs().mean()==1
    roi.square().mean().backward()
    assert torch.isfinite(full.grad).all() and full.grad[:,:,32:64,32:64].abs().sum()>0
    assert full.grad[:,:,:32].abs().sum()==0
    # Full-frame identity and affine ramp verify edge-box / pixel-center geometry.
    ramp=torch.arange(8,dtype=torch.float64)[None,None,None,:].expand(1,1,6,8).clone().requires_grad_()
    assert torch.equal(crop_and_resize_rois(ramp,[(0,0,1,1)],(6,8))[:,0],ramp)
    assert torch.autograd.gradcheck(lambda x:crop_and_resize_rois(x,[(.2,.1,.8,.9)],(2,3)),(ramp,))
    assert crop_and_resize_rois(full,[],(16,24)).shape==(2,0,3,16,24)
    for bad in ([(float('nan'),0,1,1)],[(0,0,float('inf'),1)],[(.5,0,.5,1)],
                [(-.1,0,1,1)],[(0,0,1.1,1)],[(0,1,1,0)],torch.zeros(3,1,4),torch.zeros(2,4,3)):
        with pytest.raises(ValueError):crop_and_resize_rois(full,bad,32)
    for bad in (0,True,(32,0),(1,2,3)):
        with pytest.raises(ValueError):crop_and_resize_rois(full,boxes,bad)
    with pytest.raises(ValueError):crop_and_resize_rois(full[0],boxes,32)
    with pytest.raises(ValueError):crop_and_resize_rois(full.to(torch.int32),boxes,32)


@pytest.mark.parametrize('mode',['fixed','dynamic_merge'])
def test_original_roi_encoding_coordinates_batch_independence_and_caps(mode):
    """Per-image ROI coordinates and shared weights must not mix batch rows."""
    e=encoder(mode);full=torch.rand(2,3,64,96)
    boxes=torch.tensor([[[.1,.2,.5,.8]],[[.4,.1,.9,.6]]])
    packets=e.encode_with_rois(full,boxes,frame_id=3,capture_time=1.,available_at=2.,source_id='test')
    crops=crop_and_resize_rois(full,boxes,32);local=e(crops[:,0])
    expected=boxes[:,0,None,:2]+local.slot_coords*(boxes[:,0,None,2:]-boxes[:,0,None,:2])
    assert torch.allclose(packets[1].slot_coords,expected,atol=1e-5,rtol=1e-5)
    assert torch.allclose(packets[1].tokens,local.tokens,atol=1e-5,rtol=1e-5) and packets[1].view_id==1
    assert torch.equal(packets[1].crop_box,boxes[:,0])
    assert (packets[1].slot_coords>boxes[:,0,None,:2]).all()
    assert (packets[1].slot_coords<boxes[:,0,None,2:]).all()
    assert packets[0].view_id==0 and packets[0].crop_box==(0.,0.,1.,1.)
    assert packets[1].frame_id==3 and packets[1].source_id=='test'
    other=full.clone();other[1]=torch.rand_like(other[1])
    changed=e.encode_with_rois(other,boxes)
    for p,q in zip(packets,changed):
        assert torch.equal(p.tokens[0],q.tokens[0]) and torch.equal(p.slot_coords[0],q.slot_coords[0])
    resized=F.interpolate(full,size=(32,32),mode='bilinear',align_corners=False)
    ref_global=e(resized)
    assert torch.allclose(packets[0].tokens,ref_global.tokens,atol=1e-5,rtol=1e-5)
    assert torch.equal(e.encode_with_rois(resized,None)[0].tokens,ref_global.tokens)
    direct=e(torch.rand(1,3,32,32))
    assert direct.view_id==0 and direct.crop_box==(0.,0.,1.,1.)
    for empty in (None,[],torch.empty(2,0,4)):
        assert len(e.encode_with_rois(full,empty,max_rois=0))==1
    assert e.encode_with_rois(full,[(0,0,.5,.5)])[1].crop_box==(0.,0.,.5,.5)
    with pytest.raises(ValueError):e.encode_with_rois(full,[(0,0,1,1)]*5)
    with pytest.raises(ValueError):e.encode_with_rois(full,max_rois=-1)


def test_merge_metadata_attention_masks_and_invalid_contracts():
    """Merging must retain slot ordering/masks and refuse mismatched frame metadata."""
    e=encoder();a,b=e.encode_with_rois(torch.rand(1,3,64,64),[(0,0,.5,.5)])
    b=replace(b,valid=torch.tensor([[True,False,True,True]]),available_at=3.)
    merged=merge_vision_packets([a,b])
    assert merged.tokens.shape==(1,8,64) and merged.view_id==-1 and merged.available_at==3.
    assert torch.equal(merged.valid,torch.cat([a.valid,b.valid],1))
    assert torch.equal(merged.attn_weights,torch.cat([a.attn_weights,b.attn_weights],1))
    assert merge_vision_packets([a]) is a
    assert merge_vision_packets([a,replace(b,attn_weights=None)]).attn_weights is None
    assert merge_vision_packets([replace(a,attn_weights=None),b]).attn_weights is None
    assert merge_vision_packets([a,replace(b,attn_weights=b.attn_weights[...,:2])]).attn_weights is None
    for bad in (replace(b,frame_id=9),replace(b,source_id='other'),replace(b,tokens=b.tokens.expand(2,-1,-1)),
                replace(b,tokens=b.tokens[...,:32]),replace(b,valid=b.valid.float()),replace(b,slot_coords=b.slot_coords[:,:2])):
        with pytest.raises(ValueError):merge_vision_packets([a,bad])
    with pytest.raises(ValueError):merge_vision_packets([])


def test_merged_prefix_frozen_center_gradients_and_high_res_encoder_signal():
    """Both views train shared encoder through a frozen real center; invalid mask survives."""
    e=encoder();lm=_tiny_lm(64).eval().requires_grad_(False);center=lm.body.inner
    adapter=CentralPrefixAdapter(64).eval()
    full=torch.rand(2,3,64,64,requires_grad=True)
    packets=e.encode_with_rois(full,[(.25,.25,.75,.75)])
    for p in packets:p.tokens.retain_grad()
    packets[1]=replace(packets[1],valid=torch.tensor([[True,False,True,True],[True,True,True,True]]))
    merged=merge_vision_packets(packets);projected=adapter.project_vision(merged)
    assert projected.shape==(2,8,64) and projected[0,5].abs().sum()==0
    text=torch.randn(2,3,64);valid=torch.ones(2,3,dtype=torch.bool)
    out,_=adapter.forward_center(center,merged,text,valid)
    out.square().mean().backward()
    for p in packets:assert p.tokens.grad is not None and torch.isfinite(p.tokens.grad).all() and p.tokens.grad.abs().sum()>0
    assert full.grad.abs().sum()>0 and e.patch_embed.proj.weight.grad.abs().sum()>0
    assert all(p.grad is None for p in lm.parameters())
    direct,_=center(text,valid=valid,observed_ids=None,byte_pos=torch.arange(3)[None].expand(2,-1),cum_ratio=1.)
    plain,_=adapter.forward_center(center,None,text,valid)
    assert torch.equal(direct,plain)
    # Explicit high-frequency source image: global view zero, ROI encoder sees detail.
    detail=torch.zeros(1,3,128,128);xy=torch.arange(32)
    detail[:,:,32:64,32:64]=((xy[:,None]+xy[None,:])%2)*2.-1.
    views=e.encode_with_rois(detail,[(.25,.25,.5,.5)])
    blank=e(torch.zeros(1,3,32,32))
    assert torch.allclose(views[0].tokens,blank.tokens,atol=1e-5,rtol=1e-5)
    assert (views[1].tokens-blank.tokens).abs().max()>1e-2


def test_roi_exports_do_not_eagerly_import_torch():
    """Adding lazy exports must preserve torch-free package startup."""
    root=str(Path(__file__).resolve().parents[1])
    subprocess.run([sys.executable,'-I','-B','-c',f"import sys;sys.path.insert(0,{root!r});import hnets;assert 'torch' not in sys.modules;assert 'crop_and_resize_rois' in hnets.__all__"],check=True)
