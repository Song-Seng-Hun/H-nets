from dataclasses import asdict
import pytest
import torch
from hnets.vision_geometry import LetterboxTransform
from hnets.vision_hit import VisionHiTConfig,PartialWindowVisionHiTConfig,WindowVisionStage,VisionHiTEncoder


def test_letterbox_native_aspect_inverse_and_content():
    g=LetterboxTransform.from_source((1080,1920))
    assert g.resized_hw==(432,768) and g.pad_ltrb==(0,8,0,8)
    assert g.content_bounds==(0,8,768,440)
    for xy in [(0,0),(1920,1080),(456.25,789.5)]:
        assert g.canvas_to_source(*g.source_to_canvas(*xy))==pytest.approx(xy)
    assert g.canvas_uv_to_source_uv(*g.source_uv_to_canvas_uv(.3,.8))==pytest.approx((.3,.8))
    native=LetterboxTransform.from_source((432,768))
    image=torch.ones(1,3,4,432,768)
    out=native.apply(image)
    assert out.shape==(1,3,4,448,768)
    assert torch.equal(out[:,:,:,8:440],image)
    assert torch.count_nonzero(out[:,:,:,:8])==0 and torch.count_nonzero(out[:,:,:,440:])==0


def test_partial_optin_preserves_legacy_schema_and_divisible_bitpath():
    with pytest.raises(ValueError,match='Lv2'):
        VisionHiTConfig(img_size=(448,768),grouping_mode='fixed')
    cfg=PartialWindowVisionHiTConfig(img_size=(448,768),grouping_mode='fixed')
    assert cfg.img_hw==(448,768)
    assert set(asdict(cfg))==set(asdict(VisionHiTConfig()))
    with pytest.raises(ValueError,match='encoder-only'):
        PartialWindowVisionHiTConfig(img_size=(448,768),grouping_mode='fixed',with_decoder=True)
    torch.manual_seed(96)
    stage=WindowVisionStage(16,2).eval();x=torch.randn(1,16*16,16)
    assert torch.equal(stage(x,(16,16)),stage.forward_partial(x,(16,16)))


def test_partial_mask_no_leak_allpad_finite_and_gradient():
    torch.manual_seed(97)
    stage=WindowVisionStage(16,2,allow_partial_windows=True).eval()
    x=torch.randn(2,14*24,16,requires_grad=True)
    mask=torch.ones(2,14*24,dtype=torch.bool);mask[0,20:180]=False;mask[1]=False
    y=stage.forward_partial(x,(14,24),mask)
    changed=x.detach().clone();changed[~mask]=float('nan')
    z=stage.forward_partial(changed,(14,24),mask)
    assert torch.isfinite(y).all() and torch.isfinite(z).all()
    assert torch.equal(y,z) and torch.count_nonzero(y[~mask])==0
    y.square().sum().backward();assert x.grad[mask].abs().sum()>0
    assert torch.count_nonzero(x.grad[~mask])==0
    assert torch.equal(stage(x.detach(),(14,24)),stage.forward_partial(x.detach(),(14,24)))


def test_actual_rect_encoder_forward_cache_and_stream_use_lv2():
    torch.set_num_threads(1);torch.manual_seed(98)
    cfg=PartialWindowVisionHiTConfig(img_size=(448,768),t_patch=4,grouping_mode='fixed',d_lv1=16,d_lv2=32,d_lv3=64,heads_lv1=2,heads_lv2=4,heads_lv3=8,ffn_mult=2)
    model=VisionHiTEncoder(cfg).eval();seen=[]
    hook=model.lv2_stage.register_forward_pre_hook(lambda m,args:seen.append(args[1]))
    clip=torch.randn(1,3,4,448,768)
    with torch.no_grad():
        direct=model(clip)
        cached,cache=model.encode_with_cache(clip)
        streamed,state=model.encode_stream_step(clip,None,use_cuda_graph=False)
    hook.remove()
    assert seen==[(14,24)]*3
    assert direct.tokens.shape==(1,32,64)
    assert torch.equal(direct.tokens,cached.tokens) and torch.equal(direct.tokens,streamed.tokens)
    assert torch.isfinite(streamed.tokens).all()


def test_new_recipe_json_roundtrip_is_consumed_by_unified_constructor():
    import json
    from hnets.vision_hit import vision_config_from_dict
    cfg=PartialWindowVisionHiTConfig(img_size=(448,768),t_patch=4,grouping_mode='fixed')
    recipe=json.loads(json.dumps(cfg.to_dict()))
    loaded=vision_config_from_dict(recipe)
    assert loaded==cfg and loaded.allow_partial_windows
    with pytest.raises(ValueError):vision_config_from_dict(dict(format='unknown',config=recipe['config']))
    from test_platon_unified import make_model
    m=make_model()
    # Constructor consumes versioned recipe directly; matching toy widths retain actual geometry.
    toy=PartialWindowVisionHiTConfig(img_size=(448,768),t_patch=4,grouping_mode='fixed',d_lv1=64,d_lv2=128,d_lv3=192,heads_lv1=2,heads_lv2=4,heads_lv3=6)
    from hnets.platon_unified import UnifiedPlatonModel
    restored=UnifiedPlatonModel(m.lm,vision_cfg=json.loads(json.dumps(toy.to_dict())),action_cfg=m.action.cfg,use_cuda_graph=False)
    assert restored.aspect_preprocess and restored.vision.cfg==toy
