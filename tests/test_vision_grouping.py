"""CPU contracts for opt-in direct Lv1 content grouping and symmetric decode."""
from dataclasses import replace
import inspect
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
import torch
from hnets.vision_hit import VisionHiTConfig,VisionHiTAutoEncoder,DynamicHiTGrouper,make_grid_coords
from hnets import group_boundary_mask,vision_recon_loss


def cfg(**kw):
    params = dict(
        img_size=32, patch_size=4, d_lv1=16, d_lv2=32, d_lv3=48,
        heads_lv1=2, heads_lv2=4, heads_lv3=6, window_size=2, num_slots=8, ffn_mult=2.,
        encoder_downsample='pixelunshuffle', decoder_upsample='pixelshuffle',
        decoder_shifted_window=True, decoder_pixel_refine=True,
    )
    params.update(kw)
    return VisionHiTConfig(**params)


def ae(mode='dynamic_merge',**kw):
    torch.set_num_threads(2);torch.manual_seed(829)
    return VisionHiTAutoEncoder(cfg(grouping_mode=mode,**kw)).eval()


def test_fixed_defaults_and_config_validation():
    default = VisionHiTConfig()
    assert default.grouping_mode == 'dynamic_merge' and default.grouping_dc_residual is True and default.n_registers == 4
    m=ae('fixed');assert m.encoder.grouper is None and m.decoder.lv3_to_lv1 is None
    assert not any('grouper' in k or 'lv3_to_lv1' in k for k in m.state_dict())
    with torch.no_grad():pkt,c=m.encoder.encode_with_cache(torch.rand(1,3,32,32))
    assert c.lv1_assign is None and c.group_ids is None and c.aux_loss is None
    assert pkt.attn_weights.shape==(1,8,16)
    for kw in ({'grouping_mode':'bad'},{'grouping_temperature':0},{'grouping_temperature':float('nan')},{'grouping_temperature':True}):
        with pytest.raises(ValueError):cfg(**kw)


@pytest.mark.parametrize('allow_skip',[False,True])
def test_dynamic_gradients_shapes_and_no_raw_skip_bypass(allow_skip):
    m=ae();image=torch.rand(2,3,32,32)
    pkt,c=m.encoder.encode_with_cache(image)
    assert pkt.tokens.shape==(2,8,48) and pkt.attn_weights.shape==(2,8,64)
    assert c.lv1_assign.shape==(2,8,64) and c.attn_weights.shape==(2,8,16)
    assert c.group_ids.shape==(2,64) and c.group_ids.dtype==torch.long
    assert c.group_ids.min()>=0 and c.group_ids.max()<8
    torch.testing.assert_close(c.lv1_assign.sum(1),torch.ones(2,64),atol=1e-6,rtol=0)
    torch.testing.assert_close(pkt.attn_weights.sum(-1),torch.ones(2,8),atol=1e-6,rtol=0)
    coords=make_grid_coords(8,8,image.device,image.dtype).expand(2,-1,-1)
    oracle=(c.lv1_assign/c.lv1_assign.sum(-1,keepdim=True).clamp_min(1e-6))@coords
    torch.testing.assert_close(pkt.slot_coords,oracle,atol=1e-6,rtol=0)
    assert c.aux_loss.ndim==0 and torch.isfinite(c.aux_loss) and c.aux_loss>=0 and c.aux_loss.requires_grad
    rec=m.decoder(pkt.tokens,c,allow_skip=allow_skip)
    loss,_=vision_recon_loss(rec,image);(loss+.01*c.aux_loss).backward()
    for name,p in m.encoder.grouper.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0,name
    for p in (m.decoder.lv3_to_lv1[1].weight,m.encoder.patch_embed.proj.weight,m.decoder.pixel_head.weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
    if not allow_skip:
        poisoned=replace(c,h1=torch.full_like(c.h1,float('nan')),h2=torch.full_like(c.h2,float('nan')))
        with torch.no_grad():original=m.decoder(pkt.tokens,c,allow_skip=False);other=m.decoder(pkt.tokens,poisoned,allow_skip=False)
        assert torch.equal(original,other)
    with pytest.raises(ValueError):m.decoder(pkt.tokens,replace(c,lv1_assign=None),allow_skip=allow_skip)


def test_batch_independence_and_content_spatial_adaptation():
    m=ae();x=torch.rand(2,3,32,32);other=x.clone();other[1]=torch.rand_like(other[1])
    with torch.no_grad():
        p,c=m.encoder.encode_with_cache(x);q,d=m.encoder.encode_with_cache(other)
        a=m.decoder(p.tokens,c,allow_skip=False);b=m.decoder(q.tokens,d,allow_skip=False)
    assert torch.equal(a[0],b[0]) and torch.equal(c.lv1_assign[0],d.lv1_assign[0])
    with torch.no_grad():direct=m.encoder(x)
    assert torch.equal(direct.tokens,p.tokens) and torch.equal(direct.attn_weights,p.attn_weights)
    assert not torch.equal(c.lv1_assign[1],d.lv1_assign[1])
    assert '.item(' not in inspect.getsource(DynamicHiTGrouper.forward)
    # Under uniform content/prototypes, the spatial term forms coherent quadrants.
    g=DynamicHiTGrouper(16,32,4).eval()
    with torch.no_grad():g.slot_queries.zero_()
    coords=make_grid_coords(8,8,torch.device('cpu'),torch.float32)
    with torch.no_grad():_,_,_,ids,_=g(torch.ones(1,64,16),coords)
    expected=torch.zeros(8,8,dtype=torch.long);expected[:4,4:]=1;expected[4:,:4]=2;expected[4:,4:]=3
    assert torch.equal(ids.reshape(8,8),expected)


def test_dynamic_masked_reconstruct_invariance_and_gradients(monkeypatch):
    m=ae();images=torch.rand(2,3,32,32,requires_grad=True)
    caches=[];inputs=[];native=m.encoder.encode_with_cache
    def capture(images,**kw):
        pkt,c=native(images,**kw);inputs.append(images.detach().clone());caches.append(c);return pkt,c
    monkeypatch.setattr(m.encoder,'encode_with_cache',capture)
    rec,pkt,mask=m.masked_reconstruct(images,generator=torch.Generator().manual_seed(7))
    pixels=mask.view(2,8,8).repeat_interleave(4,1).repeat_interleave(4,2)[:,None].expand_as(images)
    changed=images.detach().clone();changed[pixels]=999.
    rec2,_,mask2=m.masked_reconstruct(changed,generator=torch.Generator().manual_seed(7))
    assert torch.equal(mask,mask2) and torch.equal(inputs[0],inputs[1]) and torch.equal(rec,rec2)
    loss,_=vision_recon_loss(rec,images.detach());(loss+.01*caches[0].aux_loss).backward()
    assert images.grad[pixels].abs().sum()==0
    for p in (m.encoder.grouper.key_proj.weight,m.decoder.lv3_to_lv1[1].weight,m.encoder.patch_embed.proj.weight,m.decoder.pixel_head.weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0


def test_exact_four_neighbor_boundary_overlay_and_torch_free_import():
    ids=torch.tensor([[[0,0,1,1],[0,0,1,1],[0,0,1,1]]]).reshape(1,12)
    expected=torch.zeros(1,1,3,4,dtype=torch.bool);expected[:,:,:,1:3]=True
    out=group_boundary_mask(ids,(3,4));assert torch.equal(out,expected)
    assert out.dtype==torch.bool and not group_boundary_mask(torch.zeros(2,1,dtype=torch.long),(1,1)).any()
    horizontal=group_boundary_mask(torch.tensor([[0,0,1,1]]),(2,2));assert horizontal.all()
    with pytest.raises(ValueError):group_boundary_mask(ids,(2,4))
    with pytest.raises(ValueError):group_boundary_mask(ids.float(),(3,4))
    root=str(Path(__file__).resolve().parents[1])
    subprocess.run([sys.executable,'-I','-B','-c',f"import sys;sys.path.insert(0,{root!r});import hnets;assert 'torch' not in sys.modules"],check=True)


@pytest.mark.parametrize('temperature',[1e-300,1e300])
def test_extreme_positive_temperature_stays_finite(temperature):
    g=DynamicHiTGrouper(16,32,4,temperature)
    h=torch.randn(1,16,16,requires_grad=True)
    coords=make_grid_coords(4,4,torch.device('cpu'),torch.float32)
    slots,centers,assign,_,aux=g(h,coords)
    assert torch.isfinite(slots).all() and torch.isfinite(centers).all() and torch.isfinite(assign).all() and torch.isfinite(aux)
    torch.testing.assert_close(assign.sum(1),torch.ones(1,16),atol=1e-6,rtol=0)


def test_group_rel_pos_and_detached_skip_distill():
    from dataclasses import replace
    cfg = VisionHiTConfig(img_size=32, patch_size=4, window_size=2, d_lv1=16, d_lv2=32, d_lv3=48,
                          heads_lv1=2, heads_lv2=4, heads_lv3=4, num_slots=4, with_decoder=True,
                          grouping_mode='dynamic_merge', decoder_group_rel_pos=True)
    m = VisionHiTAutoEncoder(cfg)
    assert m.decoder.group_rel_pos is not None
    x = torch.randn(2, 3, 32, 32)
    pkt, cache = m.encoder.encode_with_cache(x)
    rec_s, feat_s = m.decoder(pkt.tokens, cache, allow_skip=False, return_features=True)
    assert rec_s.shape == x.shape and feat_s.shape == (2, 64, 16)
    cache_det = replace(cache, h1=cache.h1.detach(), h2=cache.h2.detach(),
                        attn_weights=cache.attn_weights.detach(), lv1_assign=cache.lv1_assign.detach())
    rec_t, feat_t = m.decoder(pkt.tokens.detach(), cache_det, allow_skip=True, return_features=True)
    # Teacher loss with detached cache must not backprop into encoder
    rec_t.square().mean().backward()
    assert m.encoder.patch_embed.proj.weight.grad is None
    assert m.decoder.lv1_skip.weight.grad is not None and m.decoder.lv1_skip.weight.grad.abs().sum() > 0
    m.zero_grad()
    # Student reconstruction + detached-teacher feature distillation trains encoder & group_rel_pos
    loss = (rec_s - x).abs().mean() + (feat_s - feat_t.detach()).square().mean()
    loss.backward()
    assert m.encoder.patch_embed.proj.weight.grad is not None and m.encoder.patch_embed.proj.weight.grad.abs().sum() > 0
    assert m.decoder.group_rel_pos[-1].weight.grad is not None and m.decoder.group_rel_pos[-1].weight.grad.abs().sum() > 0


def test_low_spatial_penalty_and_decay_allows_long_range_content_grouping():
    for bad in ({'grouping_spatial_scale': -1.0}, {'grouping_spatial_decay': 1.5}, {'grouping_spatial_decay': -0.1}):
        with pytest.raises(ValueError):
            cfg(**bad)
    # Distant patch with content matching top-left cluster (0) jumps across the grid when spatial penalty is low & decayed,
    # whereas high spatial penalty keeps it trapped in its local corner (3).
    torch.manual_seed(0)
    coords = make_grid_coords(4, 4, torch.device('cpu'), torch.float32)
    h = torch.zeros(1, 16, 16)
    h[:, :, 0] = 1.0
    h[:, [0, 1, 4, 5], 0] = 0.0; h[:, [0, 1, 4, 5], 1] = 10.0  # top-left quadrant foreground
    h[:, 15, 0] = 0.0; h[:, 15, 1] = 10.0  # single distant pixel in bottom-right with same foreground content
    g_low = DynamicHiTGrouper(16, 32, 4, temperature=0.5, spatial_scale=0.5, spatial_decay=0.1).eval()
    g_high = DynamicHiTGrouper(16, 32, 4, temperature=0.5, spatial_scale=16.0, spatial_decay=1.0).eval()
    with torch.no_grad():
        g_low.slot_queries.zero_()
        g_high.load_state_dict({k: v for k, v in g_low.state_dict().items() if k != 'log_spatial_scale'}, strict=False)
        _, _, _, ids_low, _ = g_low(h, coords)
        _, _, _, ids_high, _ = g_high(h, coords)
    assert int(ids_low[0, 15]) == int(ids_low[0, 0])
    assert int(ids_high[0, 15]) != int(ids_high[0, 0])


def test_background_global_summary_and_mass_balance():
    """Distant background must be retained globally, without forced 1/K mass."""
    for bad in ({'grouping_bg_sink': 1}, {'grouping_bg_sink': True, 'grouping_mode': 'fixed'},
                {'grouping_bg_sink': True, 'grouping_mode': 'dynamic_merge', 'num_slots': 1}):
        with pytest.raises(ValueError):cfg(**bad)
    with pytest.raises(ValueError):DynamicHiTGrouper(4,4,1,bg_sink=True)
    g=DynamicHiTGrouper(4,4,2,temperature=.2,spatial_scale=16.,bg_sink=True)
    with torch.no_grad():
        g.key_proj.weight.copy_(torch.eye(4));g.value_proj.weight.copy_(torch.eye(4))
        g.slot_queries.zero_();g.slot_queries[0,1]=1;g.slot_queries[1,0]=1
    h=torch.zeros(1,5,4);h[0,:4,0]=1;h[0,4,1]=1
    coords=torch.tensor([[[0.,0.],[1.,0.],[0.,1.],[1.,1.],[0.,.5]]])
    groups,centers,a,ids,aux=g(h,coords)
    assert torch.equal(ids,torch.tensor([[1,1,1,1,0]]))
    # Preserving weighted pool and centroid, with all N patches in mass denominator.
    values=g.value_proj(g.in_norm(h));means=a/a.sum(-1,keepdim=True).clamp_min(1e-6)
    torch.testing.assert_close(groups,means@values)
    torch.testing.assert_close(centers,means@coords)
    assert groups[0,-1,0]>groups[0,-1,1] and aux<1e-5
    # More than .85 background invokes the gentle cap, not uniform 1/K forcing.
    all_bg=h[:,:4].repeat(1,5,1);xy=coords[:,:4].repeat(1,5,1)
    _,_,a,_,penalty=g(all_bg,xy)
    mass_bg=a[:,-1].mean(1)
    torch.testing.assert_close(penalty,torch.relu(mass_bg-.85).square().mean())
    assert mass_bg.item()>.85 and penalty>0


@pytest.mark.parametrize('allow_skip',[False,True])
def test_background_registers_decoder_and_masked_path(allow_skip):
    """Registers may not enlarge K or break symmetric/masked decoding gradients."""
    m=ae(grouping_bg_sink=True,n_registers=4)
    x=torch.rand(2,3,32,32,requires_grad=True)
    p,c=m.encoder.encode_with_cache(x)
    assert p.tokens.shape==(2,8,48) and c.lv1_assign.shape==(2,8,64)
    with torch.no_grad():assert torch.equal(m.encoder(x).tokens,p.tokens)
    rec=m.decoder(p.tokens,c,allow_skip=allow_skip)
    (rec.square().mean()+.1*c.aux_loss).backward()
    for name,param in m.encoder.grouper.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum()>0,name
    reg=m.encoder.lv3_registers
    assert reg.grad is not None and torch.isfinite(reg.grad).all() and reg.grad.abs().sum()>0
    # Existing strict pixel-masking path also covers the combined register/bg route.
    m.zero_grad();x.grad=None
    out,pkt,mask=m.masked_reconstruct(x,generator=torch.Generator().manual_seed(7))
    pixels=mask.view(2,8,8).repeat_interleave(4,1).repeat_interleave(4,2)[:,None].expand_as(x)
    changed=x.detach().clone();changed[pixels]=999.
    other,_,_=m.masked_reconstruct(changed,generator=torch.Generator().manual_seed(7))
    assert torch.equal(out,other) and pkt.tokens.shape==(2,8,48)
    out.square().mean().backward();assert x.grad[pixels].abs().sum()==0


def test_dc_residual_slot0_contract_and_gradients():
    """Slot 0 holds global DC mean; slots 1..K-1 hold residual detail clusters."""
    for bad in (
        {"grouping_dc_residual": 1},
        {"grouping_dc_residual": True, "grouping_mode": "fixed"},
        {"grouping_dc_residual": True, "grouping_mode": "dynamic_merge", "num_slots": 1},
        {"grouping_dc_residual": True, "grouping_bg_sink": True, "grouping_mode": "dynamic_merge"},
    ):
        with pytest.raises(ValueError):
            cfg(**bad)
    with pytest.raises(ValueError):
        DynamicHiTGrouper(4, 4, 2, bg_sink=True, dc_residual=True)

    g = DynamicHiTGrouper(4, 4, 4, temperature=0.5, spatial_scale=2.0, spatial_decay=0.25, dc_residual=True)
    h = torch.randn(2, 16, 4)
    coords = torch.rand(2, 16, 2)
    groups, centers, assign, ids, aux = g(h, coords)
    assert groups.shape == (2, 4, 4) and centers.shape == (2, 4, 2) and assign.shape == (2, 4, 16)
    # Slot 0 is exact global mean in value space and coordinate centroid.
    values = g.value_proj(g.in_norm(h))
    torch.testing.assert_close(groups[:, 0], values.mean(dim=1), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(centers[:, 0], coords.mean(dim=1), atol=1e-5, rtol=1e-5)
    # Assignment columns sum to 1 (0.5 DC + 0.5 residual detail), ids cover 1..K-1.
    torch.testing.assert_close(assign.sum(dim=1), torch.ones(2, 16), atol=1e-5, rtol=1e-5)
    assert int(ids.min().item()) >= 1 and int(ids.max().item()) <= 3
    assert torch.isfinite(aux) and aux.item() >= 0.0

    # End-to-end AE + registers + decoder + gradients (zero dead parameters).
    m = ae(grouping_dc_residual=True, n_registers=4)
    x = torch.rand(2, 3, 32, 32, requires_grad=True)
    pkt, cache = m.encoder.encode_with_cache(x)
    assert pkt.tokens.shape == (2, 8, 48) and cache.lv1_assign.shape == (2, 8, 64)
    with torch.no_grad():
        assert torch.equal(m.encoder(x).tokens, pkt.tokens)
    rec = m.decoder(pkt.tokens, cache, allow_skip=False)
    (rec.square().mean() + 0.1 * cache.aux_loss).backward()
    for name, param in m.encoder.grouper.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0, name
