"""Wide mouse lattice: compatibility, coverage, bounds and configuration guards."""
import subprocess,types,shutil
from dataclasses import replace
import pytest,torch
from hnets.action_hierarchy import HierarchicalActionHead,HierarchicalActionConfig
from hnets.action import ActionState,ActionStep,MotionSpec

def cfg(**kw):return HierarchicalActionConfig(d_lv1=64,d_lv2=128,d_lv3=192,head_dim=32,**kw)

@pytest.mark.parametrize('axis,layout', [((256.,256.),'uniform9'),((768.,448.),'multiscale13'),((768.,768.),'multiscale13')])
def test_wide_motion_coverage_materialization_and_normalization(axis,layout):
    torch.set_num_threads(1);m=HierarchicalActionHead(cfg(motion_axis_range=axis,anchor_layout=layout)).eval()
    assert m.anchors.shape==((81 if layout=='uniform9' else 169),2)
    for i,r in enumerate(axis):
        knots=m.anchors[:,i].unique(sorted=True);half=m.anchor_half[:,i].unique()
        assert knots[0]==-r and knots[-1]==r and 0 in knots and half.min()>0
        # Adjacent cells cover every point (including nonuniform transitions).
        intervals=sorted(set(zip(m.anchors[:,i].tolist(),m.anchor_half[:,i].tolist())))
        assert all(a+ha>=b-hb for (a,ha),(b,hb) in zip(intervals,intervals[1:]))
    state=ActionState(supported=(True,)*112,width=axis[0],height=axis[1],last_executed=(*axis,0.))
    past=ActionStep('past',0,*axis)
    f,_=m.pack([state],[past]);assert f[0,0,229:233].tolist()==[1.,1.,1.,1.]
    with torch.no_grad():
        m.residual_head.weight.zero_();m.residual_head.bias.fill_(1e6)
        out=m(torch.randn(1,3,192),[state],[past])
    assert (out['motion'].abs()<=torch.tensor(axis)).all()
    motion=MotionSpec(axis_range=axis);assert m.materialize(out,[state],motion=motion)[0].motion==motion
    if axis!=(256.,256.):
        with pytest.raises(ValueError,match='MotionSpec'):m.materialize(out,[state])

@pytest.mark.parametrize('kw',[dict(motion_axis_range=(0,1)),dict(motion_axis_range=(True,1)),dict(motion_axis_range=(float('nan'),1)),dict(motion_axis_range=(2**21,1)),dict(anchor_layout='other')])
def test_bad_motion_config(kw):
    with pytest.raises(ValueError):cfg(**kw)

def test_uniform_defaults_exact_original_state_rng_and_readout():
    # Frozen pre-change implementation, no hand-mirrored reference math.
    if shutil.which('git') is None:pytest.skip('original-source reference requires git history')
    reference=subprocess.run(['git','show','e4825b3:hnets/action_hnet_v3.py'],cwd=__import__('pathlib').Path(__file__).parents[1],text=True,capture_output=True)
    if reference.returncode:pytest.skip('frozen original commit e4825b3 is absent from this checkout')
    # Adapt only historical import and class names. The original reference math
    # and checkpoint parameter names must stay intact.
    source=reference.stdout
    for previous,current in (
        ('action_head_v2','action_head'),('action_v2','action'),
        ('V2TrajectoryDecoder','ActionTrajectoryDecoder'),
        ('ActionStateV2','ActionState'),('ActionStepV2','ActionStep'),
        ('ActionChunkV2','ActionChunk'),('ActionHNetV3Config','HierarchicalActionConfig'),
        ('ActionHNetV3','HierarchicalActionHead'),
        ('CHANNELS_V2','PHYSICAL_CHANNELS'),('MODIFIERS_V2','PHYSICAL_MODIFIERS'),
    ):
        source=source.replace(previous,current)
    module=types.ModuleType('hnets._old_motion_reference');module.__package__='hnets'
    import sys
    sys.modules[module.__name__]=module
    exec(compile(source,'original-action-hnet-v3','exec'),module.__dict__)
    torch.set_num_threads(1);torch.manual_seed(131);a=module.HierarchicalActionHead(module.HierarchicalActionConfig(d_lv1=64,d_lv2=128,d_lv3=192,head_dim=32)).eval();rng=torch.get_rng_state()
    torch.manual_seed(131);b=HierarchicalActionHead(cfg()).eval();assert torch.equal(rng,torch.get_rng_state())
    assert a.state_dict().keys()==b.state_dict().keys() and all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    s=ActionState(supported=(True,)*112);past=ActionStep('p',0,4.,-2.);mem=torch.randn(1,3,192)
    with torch.no_grad():
        x=a(mem,[s],[past]);y=b(mem,[s],[past])
    for k in ('hidden','coarse_logits','residual','raw_channel_logits','commands','motion','wheel_logits'):
        assert torch.equal(x[k],y[k]),k
