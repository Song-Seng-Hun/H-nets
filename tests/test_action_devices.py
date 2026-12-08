"""Device contracts, default112 identity, opt-in pen gradients; CPU only."""
import json,subprocess,sys
from dataclasses import replace
import pytest
from hnets.action_devices import *

def test_pen_pointer_bounds_and_mouse_mask():
    p=PenValues.from_pointer(pressure=512,tilt_x=-45,tilt_y=90,rotation=359,in_contact=True,in_range=True)
    assert p.normalized(PEN_ENABLED)==(.5,-.5,1.,1.,1.,1.,0.,0.)
    assert p.normalized()==(0.,)*8 and len(desktop120((True,)*112))==120
    assert decode_device_values('desktop',encode_device_values('desktop',p))==p
    for kwargs in ({'pen_pressure':float('nan')},{'pen_in_contact':True},{'pen_tilt_y':1.01},{'pen_barrel':1}):
        with pytest.raises(ValueError):PenValues(**kwargs)
    with pytest.raises(ValueError):PenValues.from_pointer(pressure=1025,tilt_x=0,tilt_y=0,rotation=0,in_contact=False,in_range=True)

def test_gamepad_vr_roundtrip_and_artifact_fingerprint():
    for device,value in [('gamepad',GamepadValues((-.5,1.,0.,0.),(.2,.3))),('vr_6dof',VRValues(left_hand=Pose6D((1.,2.,3.))))]:
        assert decode_device_values(device,encode_device_values(device,value))==value
        spec=SPECS[device];artifact=DeviceArtifact(device,spec.schema_id,spec.schema_hash,(True,)*len(spec.names))
        assert DeviceArtifact.from_dict(artifact.to_dict())==artifact
        with pytest.raises(ValueError):replace(artifact,schema_hash='0'*64)
        with pytest.raises(ValueError):replace(artifact,central_dim=512)
    with pytest.raises(ValueError):GamepadValues((2.,0.,0.,0.))
    with pytest.raises(ValueError):Pose6D(quaternion=(0.,0.,0.,0.))
    with pytest.raises(ValueError):VRValues(coordinate_frame='unknown')

def test_lazy_device_import_has_no_torch():
    code="import sys;from hnets import PenValues,ActionSwitchCoordinator;assert 'torch' not in sys.modules"
    subprocess.run([sys.executable,'-B','-c',code],check=True)

def tiny_action():
    import torch
    from hnets.action_hnet_v3 import ActionHNetV3,ActionHNetV3Config
    torch.set_num_threads(1);torch.manual_seed(123)
    return ActionHNetV3(ActionHNetV3Config(64,128,192,head_dim=32))

def test_default_factory_exact_model_rng_keys_and_forward():
    import torch
    from hnets.action_pen import with_pen_adapter
    from hnets.action_v2 import ActionStateV2,ActionStepV2
    base=tiny_action().eval();rng=torch.get_rng_state().clone();keys=tuple(base.state_dict())
    model=with_pen_adapter(base)
    assert model is base and tuple(model.state_dict())==keys and torch.equal(rng,torch.get_rng_state())
    args=(torch.randn(1,4,192),[ActionStateV2()],[ActionStepV2('past',0)])
    with torch.no_grad():a=base(*args);b=model(*args)
    assert torch.equal(a['raw_channel_logits'],b['raw_channel_logits']) and a['raw_channel_logits'].shape==(1,112,4)

def test_pen_adapter_gradients_mask_inactive_and_base_parity():
    import torch
    from hnets.action_pen import with_pen_adapter,PenActionState,pen_loss
    from hnets.action_v2 import ActionStateV2,ActionStepV2
    base=tiny_action();model=with_pen_adapter(base,pen_enabled=True)
    p=PenValues(.4,.1,-.2,.8,True,True)
    args=(torch.randn(1,4,192),[PenActionState(ActionStateV2(),p,PEN_ENABLED)],[ActionStepV2('past',0)])
    out=model(*args);targets=torch.tensor([p.normalized(PEN_ENABLED)])
    zero=pen_loss(out,targets,torch.zeros(1,8,dtype=torch.bool));assert zero.item()==0
    loss=pen_loss(out,targets,torch.ones(1,8,dtype=torch.bool));loss.backward()
    assert model.pen_head.weight.grad.abs().sum()>0 and model.pen_in.weight.grad.abs().sum()>0
    with torch.no_grad():
        out=model(*args,valid=torch.tensor([False]));assert not out['pen_values'].any() and not out['pen_mask'].any()
        features,_=model.pack([PenActionState(ActionStateV2(),p,NO_PEN)],[ActionStepV2('past',0)])
        baseline,_=base.pack([ActionStateV2()],[ActionStepV2('past',0)])
        assert torch.equal(features,baseline)

def test_platon_opt_in_pen_real_forward():
    import torch
    from hnets.action_pen import with_pen_adapter,PenActionState
    from hnets.action_v2 import ActionStateV2,ActionStepV2
    from test_platon_unified import make_model
    model=make_model();model.action=with_pen_adapter(model.action,pen_enabled=True);model.pen_enabled=True
    out=model.step(torch.rand(1,3,4,32,32),torch.tensor([[65]]),PenActionState(ActionStateV2()),ActionStepV2('past',0))
    assert out['action']['pen_values'].shape==(1,8)
    out['action']['pen_logits'].square().mean().backward()
    assert model.action.pen_head.weight.grad is not None


def test_canonical_hotswap_registry_host_release_order_failure_and_epoch():
    from types import SimpleNamespace
    events=[];now=[1000];authority=object();central=object()
    class Executor:
        live=False
        def __init__(self,device):
            spec=SPECS[device];self.schema_id=spec.schema_id;self.capabilities=(True,)*len(spec.names);self.fail=False
        def is_quiescent(self):return True
        def release_all(self):
            events.append('release')
            return ReleaseReceipt(not self.fail,('owned',) if self.fail else ())
        def execute(self,command):return True
    def pair(device):
        spec=SPECS[device]
        a=SimpleNamespace(schema_id=spec.schema_id,central_dim=1024,reset=lambda:events.append('reset'),decode=lambda:'decoded')
        return ActionPair(a,Executor(device),DeviceArtifact(device,spec.schema_id,spec.schema_hash,(True,)*len(spec.names)))
    pairs={d:pair(d) for d in ('gamepad','vr_6dof')}
    def factory(target):events.append('factory');return pairs[target]
    c=ActionSwitchCoordinator(factory,host_authority=authority,allowed_targets=pairs,cooldown_ms=50,clock=lambda:now[0],central_owner=central)
    with pytest.raises(PermissionError):c.system1_signal(2)
    with pytest.raises(PermissionError):c.system2_switch('gamepad',authority=object())
    with pytest.raises(PermissionError):c.system2_switch('desktop',authority=authority)
    e=c.system2_switch('gamepad',authority=authority);c.arm_system1(True,authority=authority)
    with pytest.raises(PermissionError,match='cooldown'):c.system1_signal(3)
    now[0]+=50;events.clear();new=c.system1_signal(3)
    assert events==['release','factory','reset'] and c.central_owner is central
    with pytest.raises(PermissionError):c.dispatch(None,epoch=e)
    assert c.decode(epoch=new)=='decoded' and c.dispatch(None,epoch=new)
    with pytest.raises(PermissionError):ActionPairRegistry().validate(pairs['gamepad'],native=True)
    pairs['vr_6dof'].executor.fail=True;now[0]+=50
    with pytest.raises(RuntimeError,match='cleanup'):c.system2_switch('gamepad',authority=authority)
    assert c.state=='stopped' and c.device=='vr_6dof'
    pairs['vr_6dof'].executor.fail=False;pairs['gamepad'].adapter.schema_id='bad';now[0]+=50
    with pytest.raises(ValueError,match='schema'):c.system2_switch('gamepad',authority=authority)
    assert c.state=='stopped' and c.central_owner is central


def test_outer_session_owns_only_outer_decode_state():
    from types import SimpleNamespace
    from hnets.action_pen import OuterActionSession
    sentinel=object();seen=[]
    class Model:
        cfg=SimpleNamespace(d_lv3=1024)
        def initial_state(self):return object()
        def __call__(self,memory,states,steps,state):
            assert memory is sentinel and state is seen[-1]
            return dict(state=object())
    outer=OuterActionSession(Model(),reset_callback=seen.append)
    outer.reset();old=outer.state;out=outer.decode(sentinel,[],[])
    assert outer.state is out['state'] and outer.state is not old and len(seen)==1
