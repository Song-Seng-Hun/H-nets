"""Canonical torch-free device contracts (H-nets owner; byte-vendored in leGamer).

KBM remains112 categorical commands. Pen is8 typed sidecar values, not8 keys.
No native input, model load, authority from text, or dependency on Torch/Qt.
"""
from dataclasses import dataclass,asdict,fields
import hashlib,json,math,threading,time
from .action_registry import PHYSICAL_CHANNELS

PEN_FIELDS=('pen_pressure','pen_tilt_x','pen_tilt_y','pen_rotation','pen_in_contact','pen_in_range','pen_barrel','pen_eraser')
NO_PEN=(False,)*8
PEN_ENABLED=(True,)*8
PEN_BOUNDS=((0.,1.),(-1.,1.),(-1.,1.),(0.,1.))
GAMEPAD_BUTTONS=('dpad_up','dpad_down','dpad_left','dpad_right','start','back','left_thumb','right_thumb','left_shoulder','right_shoulder','a','b','x','y')

def numbers(values,count,lo=None,hi=None):
    if not isinstance(values,tuple) or len(values)!=count or any(type(x) not in (int,float) or not math.isfinite(x) or lo is not None and x<lo or hi is not None and x>hi for x in values):raise ValueError('invalid finite coordinate vector')
    return values

def bits(values,count):
    if not isinstance(values,tuple) or len(values)!=count or any(type(x) is not bool for x in values):raise ValueError('explicit boolean capability vector required')
    return values

@dataclass(frozen=True)
class PenValues:
    pen_pressure:float=0.
    pen_tilt_x:float=0.
    pen_tilt_y:float=0.
    pen_rotation:float=0.
    pen_in_contact:bool=False
    pen_in_range:bool=False
    pen_barrel:bool=False
    pen_eraser:bool=False
    def __post_init__(self):
        for name,(lo,hi) in zip(PEN_FIELDS,PEN_BOUNDS):numbers((getattr(self,name),),1,lo,hi)
        bits(tuple(getattr(self,n) for n in PEN_FIELDS[4:]),4)
        if self.pen_in_contact and not self.pen_in_range:raise ValueError('pen contact requires in-range tracking')
    def to_dict(self):return asdict(self)
    @classmethod
    def from_dict(cls,value):
        if not isinstance(value,dict) or set(value)!=set(PEN_FIELDS):raise ValueError('complete pen8 schema required')
        return cls(**value)
    def normalized(self,capabilities=NO_PEN):
        bits(capabilities,8)
        return tuple(float(getattr(self,n)) if ok else 0. for n,ok in zip(PEN_FIELDS,capabilities))
    @classmethod
    def from_pointer(cls,*,pressure,tilt_x,tilt_y,rotation,in_contact,in_range,barrel=False,eraser=False):
        for x,lo,hi in ((pressure,0,1024),(tilt_x,-90,90),(tilt_y,-90,90),(rotation,0,359)):
            if type(x) is not int or not lo<=x<=hi:raise ValueError('POINTER_PEN_INFO field outside Windows bounds')
        return cls(pressure/1024,tilt_x/90,tilt_y/90,rotation/359,in_contact,in_range,barrel,eraser)

def desktop120(kbm112,pen=NO_PEN):return bits(kbm112,112)+bits(pen,8)

@dataclass(frozen=True)
class GamepadValues:
    sticks:tuple=(0.,0.,0.,0.)
    triggers:tuple=(0.,0.)
    buttons:tuple=(False,)*14
    def __post_init__(self):numbers(self.sticks,4,-1,1);numbers(self.triggers,2,0,1);bits(self.buttons,14)

@dataclass(frozen=True)
class Pose6D:
    position:tuple=(0.,0.,0.)
    quaternion:tuple=(0.,0.,0.,1.)
    def __post_init__(self):
        numbers(self.position,3);numbers(self.quaternion,4,-1,1)
        if abs(sum(x*x for x in self.quaternion)-1)>1e-4:raise ValueError('unit xyzw quaternion required')

@dataclass(frozen=True)
class VRValues:
    hmd:Pose6D=Pose6D()
    left_hand:Pose6D=Pose6D()
    right_hand:Pose6D=Pose6D()
    triggers:tuple=(0.,0.)
    grips:tuple=(0.,0.)
    sticks:tuple=(0.,0.,0.,0.)
    buttons:tuple=(False,)*14
    coordinate_frame:str='local-stage-metres-xyzw-v1'
    def __post_init__(self):
        if any(type(x) is not Pose6D for x in (self.hmd,self.left_hand,self.right_hand)):raise ValueError('typed hmd/hand poses required')
        numbers(self.triggers,2,0,1);numbers(self.grips,2,0,1);numbers(self.sticks,4,-1,1);bits(self.buttons,14)
        if self.coordinate_frame!='local-stage-metres-xyzw-v1':raise ValueError('explicit VR frame conversion required')

@dataclass(frozen=True)
class DeviceSpec:
    device:str
    schema_id:str
    names:tuple
    native_mask:tuple
    native_supported:bool
    @property
    def schema_hash(self):
        body=dict(id=self.schema_id,names=self.names,pen_bounds=PEN_BOUNDS if self.device=='desktop' else None,central_dim=1024)
        return hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':')).encode()).hexdigest()

SPECS={
 'desktop':DeviceSpec('desktop','kbm_pen-v1',tuple(PHYSICAL_CHANNELS)+PEN_FIELDS,(True,)*112+NO_PEN,True),
 'gamepad':DeviceSpec('gamepad','xinput_analog-v1',('lx','ly','rx','ry','lt','rt')+GAMEPAD_BUTTONS,(False,)*20,False),
 'vr_6dof':DeviceSpec('vr_6dof','openvr_6dof-v1',tuple(f'{p}_{v}' for p in ('hmd','left_hand','right_hand') for v in ('x','y','z','qx','qy','qz','qw'))+('lt','rt','lg','rg','lsx','lsy','rsx','rsy')+tuple(f'button{i}' for i in range(14)),(False,)*43,False),
}

@dataclass(frozen=True)
class DeviceArtifact:
    device:str
    schema_id:str
    schema_hash:str
    capabilities:tuple
    central_dim:int=1024
    trained:bool=False
    def __post_init__(self):
        if self.device not in SPECS or type(self.central_dim) is not int or self.central_dim!=1024 or type(self.trained) is not bool:raise ValueError('device artifact/central1024 contract mismatch')
        spec=SPECS[self.device];bits(self.capabilities,len(spec.names))
        if (self.schema_id,self.schema_hash)!=(spec.schema_id,spec.schema_hash):raise ValueError('device schema fingerprint mismatch')
    @classmethod
    def from_dict(cls,value):
        if not isinstance(value,dict) or set(value)!={f.name for f in fields(cls)}:raise ValueError('complete device artifact required')
        v=dict(value);v['capabilities']=tuple(v['capabilities']);return cls(**v)
    def to_dict(self):return json.loads(json.dumps(asdict(self)))

@dataclass(frozen=True)
class ReleaseReceipt:
    success:bool
    remaining:tuple=()
    def __post_init__(self):
        if type(self.success) is not bool or not isinstance(self.remaining,tuple):raise ValueError('typed release receipt required')
        if self.success and self.remaining:raise ValueError('cleanup success cannot retain owned outputs')

@dataclass(frozen=True)
class ActionPair:
    adapter:object
    executor:object
    artifact:DeviceArtifact

class ActionPairRegistry:
    def validate(self,pair,*,native=False):
        if type(pair) is not ActionPair or type(pair.artifact) is not DeviceArtifact:raise ValueError('typed adapter/executor pair required')
        a=pair.artifact;s=SPECS[a.device]
        if (pair.adapter.schema_id,pair.executor.schema_id)!=(s.schema_id,s.schema_id) or pair.adapter.central_dim!=1024:raise ValueError('adapter/executor schema or Platon width mismatch')
        if not pair.executor.is_quiescent():raise ValueError('incoming executor is not quiescent')
        available=bits(pair.executor.capabilities,len(s.names))
        if any(want and not have for want,have in zip(a.capabilities,available)):raise ValueError('executor capability mismatch')
        if native and (not s.native_supported or pair.executor.live is not True or not a.trained or any(want and not have for want,have in zip(a.capabilities,s.native_mask))):raise PermissionError('no verified live driver/artifact for this capability profile')
        return pair

class ActionSwitchCoordinator:
    """Single-owner atomic pair gate. Distributed IPC switching needs its own protocol.

    Only this owner dispatches adapter outputs. Epochs invalidate old proposals;
    a failed cleanup/validation/reset leaves dispatch stopped, never auto-resumed.
    The central memory owner is never reset, copied or replaced here.
    """
    TOKENS={1:'desktop',2:'gamepad',3:'vr_6dof'}
    def __init__(self,pair_factory,*,host_authority,allowed_targets,cooldown_ms=500,native=False,clock=None,central_owner=None):
        if type(host_authority) is not object or type(native) is not bool or type(cooldown_ms) is not int or cooldown_ms<0:raise ValueError('opaque host authority and switch configuration required')
        targets=frozenset(allowed_targets)
        if not targets<=SPECS.keys():raise ValueError('unknown allowed target')
        self.factory=pair_factory;self._authority=host_authority;self.allowed_targets=targets;self.cooldown_ms=cooldown_ms;self.native=native
        self.clock=clock or (lambda:time.monotonic_ns()//1_000_000);self.central_owner=central_owner
        self.registry=ActionPairRegistry();self._pair=None;self.state='stopped';self.epoch=0;self.last_switch=None;self._system1_armed=False;self.lock=threading.RLock()
    @property
    def device(self):return None if self._pair is None else self._pair.artifact.device
    @property
    def system1_armed(self):return self._system1_armed
    def arm_system1(self,enabled,*,authority):
        if authority is not self._authority or type(enabled) is not bool:raise PermissionError('host arming required')
        with self.lock:self._system1_armed=enabled
    def system2_switch(self,target,*,authority):
        if authority is not self._authority:raise PermissionError('System2 host tool authority required')
        return self._switch(target)
    def system1_signal(self,token):
        if type(token) is not int or token not in self.TOKENS:raise ValueError('unknown switch signal')
        with self.lock:
            if not self.system1_armed:raise PermissionError('System1 switching is not host-armed')
            return self._switch(self.TOKENS[token])
    def _switch(self,target):
        with self.lock:
            if target not in self.allowed_targets:raise PermissionError('target is not whitelisted')
            now=self.clock()
            if self.last_switch is not None and now-self.last_switch<self.cooldown_ms:raise PermissionError('switch cooldown')
            self.last_switch=now;self.epoch+=1;self.state='stopped'
            if self._pair is not None:
                receipt=self._pair.executor.release_all()
                if type(receipt) is not ReleaseReceipt or not receipt.success or receipt.remaining:raise RuntimeError('outgoing cleanup incomplete; pair retained stopped')
            incoming=self.factory(target)
            self.registry.validate(incoming,native=self.native)
            incoming.adapter.reset()  # No central-owner call or state traversal.
            self._pair=incoming;self.state='active'
            return self.epoch
    def decode(self,*args,epoch,**kwargs):
        """Decode only through the current pair, under the same epoch gate."""
        with self.lock:
            if type(epoch) is not int or self.state!='active' or epoch!=self.epoch:raise PermissionError('stopped or stale pair epoch')
            try:return self._pair.adapter.decode(*args,**kwargs)
            except Exception:
                self.state='stopped';self.epoch+=1;self._pair.executor.release_all()
                raise
    def dispatch(self,command,*,epoch):
        with self.lock:
            if type(epoch) is not int or self.state!='active' or epoch!=self.epoch:raise PermissionError('stopped or stale pair epoch')
            if self._pair.executor.live and not self.native:raise PermissionError('coordinator native execution is not armed')
            self.state='stopped';ok=False
            try:
                ok=self._pair.executor.execute(command) is True
                return ok
            finally:
                if ok:self.state='active'
                else:
                    self.epoch+=1;self._pair.executor.release_all()


def encode_device_values(device,value):
    expected={'desktop':PenValues,'gamepad':GamepadValues,'vr_6dof':VRValues}
    if device not in expected or type(value) is not expected[device]:raise ValueError('device value type mismatch')
    return json.dumps(dict(schema=SPECS[device].schema_id,values=asdict(value)),allow_nan=False,separators=(',',':'))

def decode_device_values(device,payload):
    v=json.loads(payload)
    if device not in SPECS or not isinstance(v,dict) or set(v)!={'schema','values'} or v['schema']!=SPECS[device].schema_id:raise ValueError('device schema mismatch')
    values=v['values']
    cls={'desktop':PenValues,'gamepad':GamepadValues,'vr_6dof':VRValues}[device]
    if not isinstance(values,dict) or set(values)!={f.name for f in fields(cls)}:raise ValueError('complete device state required')
    if device=='desktop':return PenValues.from_dict(values)
    values=dict(values)
    for key in ('sticks','triggers','buttons')+ (('grips',) if device=='vr_6dof' else ()):values[key]=tuple(values[key])
    if device=='vr_6dof':
        for key in ('hmd','left_hand','right_hand'):
            pose=values[key]
            if not isinstance(pose,dict) or set(pose)!={'position','quaternion'}:raise ValueError('complete pose required')
            values[key]=Pose6D(tuple(pose['position']),tuple(pose['quaternion']))
    return cls(**values)
