"""CPU invariants for opt-in HiT v0.2, masked skips and FP32 objectives."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
import torch
from hnets.vision_hit import VisionHiTConfig,VisionHiTAutoEncoder,WindowVisionStage
from hnets import charbonnier_loss,edge_gradient_loss,fft_amplitude_loss,vision_recon_loss,compute_psnr,compute_ssim


def cfg(**kw):
    params = dict(
        img_size=32, patch_size=4, d_lv1=16, d_lv2=32, d_lv3=48,
        heads_lv1=2, heads_lv2=4, heads_lv3=6, window_size=2, num_slots=4,
        ffn_mult=2., with_decoder=True,
    )
    params.update(kw)
    return VisionHiTConfig(**params)


def ae(**kw):
    torch.set_num_threads(2);torch.manual_seed(413)
    return VisionHiTAutoEncoder(cfg(**kw)).eval()


def test_default_config_and_refine_identity():
    default=VisionHiTConfig()
    assert default.decoder_upsample=='pixelshuffle' and default.decoder_shifted_window and default.decoder_pixel_refine
    m=ae(decoder_pixel_refine=False);refined=ae(decoder_pixel_refine=True)
    # Deliberate additive-module comparison: only newly introduced refine keys
    # may be absent, and all shared weights come from the same original model.
    state=refined.load_state_dict(m.state_dict(),strict=False)
    assert not state.unexpected_keys
    assert set(state.missing_keys)=={'decoder.pixel_refine.0.weight','decoder.pixel_refine.0.bias','decoder.pixel_refine.2.weight','decoder.pixel_refine.2.bias'}
    image=torch.rand(2,3,32,32)
    with torch.no_grad():
        original,_=m.reconstruct(image);other,_=refined.reconstruct(image)
    assert (original-other).abs().max().item()==0.
    assert not refined.decoder.pixel_refine[-1].weight.count_nonzero()
    for bad in ({'decoder_upsample':'nearest'},{'decoder_pixel_refine':1},{'decoder_shifted_window':'true'}):
        with pytest.raises(ValueError):cfg(**bad)


@pytest.mark.parametrize('allow_skip',[False,True])
def test_all_upgrades_gradients_and_batch_independence(allow_skip):
    m=ae(decoder_upsample='pixelshuffle',decoder_shifted_window=True,decoder_pixel_refine=True)
    image=torch.rand(2,3,32,32)
    m.train();rec,pkt=m.reconstruct(image,allow_skip=allow_skip)
    assert rec.shape==image.shape and pkt.tokens.shape==(2,4,48)
    loss,_=vision_recon_loss(rec,image);loss.backward()
    params=(m.encoder.patch_embed.proj.weight,m.decoder.lv2_to_lv1[1].weight,
            m.decoder.lv2_shifted_stage.block.qkv.weight,m.decoder.lv1_shifted_stage.block.qkv.weight,
            m.decoder.pixel_head.weight,m.decoder.pixel_refine[-1].weight)
    for p in params:assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
    # Zero final conv deliberately blocks first refine conv gradients at step 0.
    assert m.decoder.pixel_refine[0].weight.grad.abs().sum()==0
    m.eval()
    with torch.no_grad():
        batch,_=m.reconstruct(image,allow_skip=allow_skip)
        separate=torch.cat([m.reconstruct(row[None],allow_skip=allow_skip)[0] for row in image])
    torch.testing.assert_close(batch,separate,atol=1e-5,rtol=1e-5)
    assert m.decoder.lv2_to_lv1[1].out_features==4*m.cfg.d_lv1


def test_shifted_window_blocks_wrap_but_crosses_interior_seam():
    torch.set_num_threads(2);torch.manual_seed(4)
    shifted=WindowVisionStage(16,2,window_size=4,shift_size=2).eval()
    plain=WindowVisionStage(16,2,window_size=4).eval();plain.load_state_dict(shifted.state_dict(),strict=True)
    x=torch.randn(2,64,16);changed=x.clone();changed[0,0]+=torch.arange(16)*.3
    with torch.no_grad():
        a=shifted(x,(8,8));b=shifted(changed,(8,8))
        assert torch.equal(a[0,63],b[0,63]) # opposite corner must not wrap
        assert torch.equal(a[1],b[1]) # no batch leakage
        for source,dest in ((3*8,3*8+7),(3,7*8+3)):
            edge=x.clone();edge[0,source]+=torch.arange(16)*.3
            out=shifted(edge,(8,8));assert torch.equal(a[0,dest],out[0,dest])
        seam=x.clone();seam[0,3*8+3]+=torch.arange(16)*.3
        c=shifted(seam,(8,8));pa=plain(x,(8,8));pb=plain(seam,(8,8))
        assert (a[0,3*8+4]-c[0,3*8+4]).abs().max()>1e-5
        assert torch.equal(pa[0,3*8+4],pb[0,3*8+4])
    for bad in (-1,4):
        with pytest.raises(ValueError):WindowVisionStage(16,2,4,shift_size=bad)


def test_masked_reconstruct_pixel_invariance_skip_masks_and_gradients():
    m=ae(decoder_upsample='pixelshuffle',decoder_shifted_window=True,decoder_pixel_refine=True)
    image=torch.rand(2,3,32,32,requires_grad=True)
    captured=[]
    hook=m.encoder.patch_embed.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach().clone()))
    try:
        rec,pkt,mask=m.masked_reconstruct(image,generator=torch.Generator().manual_seed(19))
        assert mask.shape==(2,64) and mask.dtype==torch.bool and (mask.sum(1)==32).all()
        pixels=mask.view(2,8,8).repeat_interleave(4,1).repeat_interleave(4,2)[:,None].expand_as(image)
        assert not captured[0][pixels].count_nonzero()
        changed=image.detach().clone();changed[pixels]=1000
        rec2,pkt2,mask2=m.masked_reconstruct(changed,generator=torch.Generator().manual_seed(19))
        assert torch.equal(mask,mask2) and torch.equal(captured[0],captured[1])
        assert torch.equal(rec,rec2) and torch.equal(pkt.tokens,pkt2.tokens)
        loss,_=vision_recon_loss(rec,image.detach());loss.backward()
        assert image.grad[pixels].abs().sum()==0 and image.grad[~pixels].abs().sum()>0
        for p in (m.encoder.patch_embed.proj.weight,m.decoder.pixel_head.weight):
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
    finally:hook.remove()
    # Hold bottleneck and unpool attention fixed, so cache probes isolate skip
    # paths rather than the legitimate encoder -> slots path.
    with torch.no_grad():p,c=m.encoder.encode_with_cache(image.detach())
    h1=c.h1.detach().clone().requires_grad_(True);h2=c.h2.detach().clone().requires_grad_(True)
    probe=replace(c,h1=h1,h2=h2,attn_weights=c.attn_weights.detach())
    m.decoder(p.tokens.detach(),probe,skip_mask_lv1=~mask).square().mean().backward()
    mask_lv2=(~mask).view(2,4,2,4,2).all(dim=(2,4)).reshape(2,16)
    assert h1.grad[mask].abs().sum()==0 and h2.grad[~mask_lv2].abs().sum()==0
    assert h1.grad[~mask].abs().sum()>0
    no_mask=m.masked_reconstruct(image.detach(),mask_ratio=0.,generator=torch.Generator().manual_seed(3))[2]
    assert not no_mask.any()
    for ratio in (-.1,1.,float('nan')):
        with pytest.raises(ValueError):m.masked_reconstruct(image,mask_ratio=ratio)


def test_fp32_losses_components_and_degenerate_images():
    torch.manual_seed(10);pred=torch.rand(2,3,16,20,requires_grad=True);target=torch.rand_like(pred)
    total,parts=vision_recon_loss(pred,target)
    assert total.dtype==torch.float32 and all(isinstance(v,float) for v in parts.values())
    expected=parts['charbonnier']+.2*parts['edge']+.05*parts['fft']
    assert parts['total']==pytest.approx(expected,rel=1e-6)
    assert torch.equal(total,charbonnier_loss(pred,target)+.2*edge_gradient_loss(pred,target)+.05*fft_amplitude_loss(pred,target))
    total.backward();assert torch.isfinite(pred.grad).all() and pred.grad.abs().sum()>0
    ramp=torch.tensor([[[[0.,1.],[2.,3.]]]])
    assert edge_gradient_loss(ramp,torch.zeros_like(ramp)).item()==3.
    point=torch.ones(1,1,1,1,requires_grad=True)
    assert edge_gradient_loss(point,point).item()==0
    assert charbonnier_loss(point,point).item()==pytest.approx(.001)
    assert fft_amplitude_loss(point,point).item()==0
    low=torch.rand(1,3,8,8,dtype=torch.bfloat16,requires_grad=True)
    with torch.autocast('cpu',dtype=torch.bfloat16):mixed,_=vision_recon_loss(low,torch.zeros_like(low))
    assert mixed.dtype==torch.float32;mixed.backward();assert torch.isfinite(low.grad).all()
    for kwargs in ({'edge_weight':-1},{'fft_weight':float('nan')}):
        with pytest.raises(ValueError):vision_recon_loss(pred,target,**kwargs)
    with pytest.raises(ValueError):vision_recon_loss(pred,target[:,:2])


def test_metrics_identical_noise_order_and_tiny_constant():
    torch.manual_seed(12);target=torch.rand(2,3,24,28)
    noise=torch.randn_like(target)
    small=target+.01*noise;heavy=target+.2*noise
    assert compute_psnr(target,target)>compute_psnr(small,target)>compute_psnr(heavy,target)
    assert compute_ssim(target,target)==pytest.approx(1.,abs=1e-6)
    assert compute_ssim(target,target)>compute_ssim(small,target)>compute_ssim(heavy,target)
    assert compute_psnr(target,target)==pytest.approx(80.,abs=1e-5)
    for shape in ((1,1,1,1),(1,3,2,4)):
        zeros=torch.zeros(shape)
        assert compute_ssim(zeros,zeros)==pytest.approx(1.)
    with pytest.raises(ValueError):compute_ssim(target,target,window_size=4)
    with pytest.raises(ValueError):compute_psnr(target,target,data_range=0)
    json.dumps(dict(psnr=compute_psnr(small,target),ssim=compute_ssim(small,target)),allow_nan=False)


def test_plain_import_stays_torch_free():
    root=str(Path(__file__).resolve().parents[1])
    subprocess.run([sys.executable,'-I','-B','-c',f"import sys;sys.path.insert(0,{root!r});import hnets;assert 'torch' not in sys.modules"],check=True)


def test_zero_shift_window_disables_additional_decoder_stages():
    m=ae(window_size=1);other=ae(window_size=1,decoder_shifted_window=True)
    assert other.decoder.lv1_shifted_stage is None and other.decoder.lv2_shifted_stage is None
    assert set(m.state_dict())==set(other.state_dict())
    image=torch.rand(1,3,32,32)
    with torch.no_grad():
        a,_=m.reconstruct(image);b,_=other.reconstruct(image)
    assert torch.equal(a,b)


def test_encoder_pixelunshuffle_preserves_subpatch_distinctness_and_parity():
    with pytest.raises(ValueError):
        VisionHiTConfig(img_size=32, patch_size=4, window_size=2, encoder_downsample="bad")
    m = ae(grouping_mode="fixed", encoder_downsample="pixelunshuffle", decoder_upsample="pixelshuffle", decoder_shifted_window=True, decoder_pixel_refine=True)
    assert m.encoder.lv1_to_lv2[1].in_features == 4 * m.cfg.d_lv1
    x = torch.rand(2, 3, 32, 32, requires_grad=True)
    rec, pkt = m.reconstruct(x, allow_skip=False)
    pkt_fwd = m.encoder(x)
    assert torch.allclose(pkt.tokens, pkt_fwd.tokens, atol=1e-6)
    loss, _ = vision_recon_loss(rec, x.detach(), fft_weight=0.0)
    loss.backward()
    assert m.encoder.lv1_to_lv2[1].weight.grad is not None and torch.isfinite(m.encoder.lv1_to_lv2[1].weight.grad).all()
    assert m.encoder.lv1_to_lv2[1].weight.grad.abs().sum() > 0
