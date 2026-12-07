"""Versioned continuous carrier; no model head, OS access or implicit v1 conversion."""
from dataclasses import dataclass,field,fields,asdict,replace
from typing import ClassVar
import json,math
from . import action_codec as v1
from .action_registry import CHANNELS_V2,MODIFIERS_V2,CHANNEL_TABLE_ID,CHANNEL_TABLE_HASH
assert CHANNELS_V2[:63]==v1.CHANNELS
FALSE112=(False,)*112
TRUE112=(True,)*112

def mask(value,name):
    if not isinstance(value,tuple) or len(value)!=112 or any(type(v) is not bool for v in value):
        raise ValueError(name+' requires112 booleans')

def number(value):
    if type(value) not in (int,float) or not math.isfinite(value):
        raise ValueError('finite numeric motion required (bool is not motion)')
    return value

@dataclass(frozen=True)
class MotionSpec:
    motion_profile: str='UI_PIXEL'
    motion_unit: str='physical_px'
    axis_range: tuple=(256.,256.)
    coordinate_transform_id: str='client-physical:identity-v1'
    def __post_init__(self):
        units={'UI_PIXEL':'physical_px','GAME_RAW_COUNTS':'raw_count'}
        if self.motion_profile not in units or self.motion_unit!=units[self.motion_profile]:raise ValueError('motion profile/unit mismatch')
        if not isinstance(self.axis_range,tuple) or len(self.axis_range)!=2 or any(not 0<number(x)<=2**20 for x in self.axis_range):raise ValueError('invalid per-axis motion range')
        prefix='client-physical:' if self.motion_profile=='UI_PIXEL' else 'raw-counts:'
        if not isinstance(self.coordinate_transform_id,str) or not self.coordinate_transform_id.startswith(prefix) or len(self.coordinate_transform_id)<=len(prefix):raise ValueError('explicit matching coordinate transform required')
    @property
    def profile(self):return 'ui_client_px' if self.motion_profile=='UI_PIXEL' else 'game_raw_counts'

@dataclass(frozen=True)
class ActionStateV2(v1.ActionState):
    _n_channels: ClassVar[int]=112
    held: tuple=FALSE112
    pending_tap: tuple=FALSE112
    owned: tuple=FALSE112
    supported: tuple=FALSE112
    profile: str='ui_client_px'
    action_format: str='action-v2'
    def __post_init__(self):
        super().__post_init__()
        if self.action_format!='action-v2' or self.profile not in ('ui_client_px','game_raw_counts'):raise ValueError('v2 state profile/format mismatch')

@dataclass(frozen=True)
class ActionStepV2(v1.ActionStep):
    _n_channels: ClassVar[int]=112
    _continuous: ClassVar[bool]=True
    dx: float=0.0
    dy: float=0.0
    commands: tuple=(0,)*112
    action_format: str='action-v2'
    def __post_init__(self):
        super().__post_init__()
        if self.action_format!='action-v2' or not isinstance(self.step_id,str) or not self.step_id:raise ValueError('v2 step format/identity mismatch')

def _header(value):
    if value.action_format!='action-v2' or value.channel_table_id!=CHANNEL_TABLE_ID or value.channel_table_hash!=CHANNEL_TABLE_HASH:raise ValueError('v2 format/registry mismatch')
    if not isinstance(value.motion,MotionSpec) or value.profile!=value.motion.profile:raise ValueError('profile/motion mismatch')
    if type(value.dt_ms) is not int or value.dt_ms not in (50,100):raise ValueError('v2 supports50/100ms action grid')

def _step_range(step,motion,dt_ms):
    if type(step) is not ActionStepV2:raise ValueError('explicit v2 step required')
    if step.offset_ms%dt_ms:raise ValueError('off-grid v2 step')
    if abs(step.dx)>motion.axis_range[0] or abs(step.dy)>motion.axis_range[1]:raise ValueError('motion outside declared per-axis range')

@dataclass(frozen=True)
class ActionChunkV2(v1.ActionChunk):
    _schema: ClassVar[str]='action-v2'
    _step_type: ClassVar[type]=ActionStepV2
    schema: str='action-v2'
    profile: str='ui_client_px'
    action_format: str='action-v2'
    channel_table_id: str=CHANNEL_TABLE_ID
    channel_table_hash: str=CHANNEL_TABLE_HASH
    motion: MotionSpec=field(default_factory=MotionSpec)
    capabilities: tuple=FALSE112
    label_mask: tuple=FALSE112
    dt_ms: int=50
    def __post_init__(self):
        super().__post_init__();_header(self)
        mask(self.capabilities,'capabilities');mask(self.label_mask,'label_mask')
        for s in self.steps:
            _step_range(s,self.motion,self.dt_ms)
            if any(c and not a for c,a in zip(s.commands,self.capabilities)):raise ValueError('command outside declared capabilities')

@dataclass(frozen=True)
class ActionLabelV2:
    """Observation-only target. No lease/commit/source authority and never executable."""
    step: ActionStepV2
    observed_label_mask: tuple=FALSE112
    actuator_capabilities: tuple | None=None
    motion: MotionSpec=field(default_factory=MotionSpec)
    profile: str='ui_client_px'
    dt_ms: int=50
    action_format: str='action-v2'
    record_format: str='action-label-v2'
    channel_table_id: str=CHANNEL_TABLE_ID
    channel_table_hash: str=CHANNEL_TABLE_HASH
    def __post_init__(self):
        _header(self);_step_range(self.step,self.motion,self.dt_ms)
        if self.record_format!='action-label-v2':raise ValueError('unknown label record format')
        mask(self.observed_label_mask,'observed label mask')
        if self.actuator_capabilities is not None:mask(self.actuator_capabilities,'actuator capabilities')
        if any(c and not known for c,known in zip(self.step.commands,self.observed_label_mask)):raise ValueError('active label on unobserved channel')

def _object(value,cls):
    if not isinstance(value,dict) or set(value)!={f.name for f in fields(cls)}:raise ValueError('unknown/missing '+cls.__name__+' fields')
    return dict(value)

def _parse_step(value):
    obj=_object(value,ActionStepV2)
    if not isinstance(obj['commands'],list):raise ValueError('commands must be array')
    obj['commands']=tuple(obj['commands']);return ActionStepV2(**obj)

def _parse_motion(value):
    obj=_object(value,MotionSpec)
    if not isinstance(obj['axis_range'],list):raise ValueError('axis_range must be array')
    obj['axis_range']=tuple(obj['axis_range']);return MotionSpec(**obj)

def decode_v2_chunk(payload):
    obj=_object(json.loads(payload),ActionChunkV2)
    if not isinstance(obj['steps'],list):raise ValueError('steps must be array')
    obj['steps']=tuple(_parse_step(value) for value in obj['steps']);obj['motion']=_parse_motion(obj['motion'])
    for name in ('capabilities','label_mask'):
        if not isinstance(obj[name],list):raise ValueError(name+' must be array')
        obj[name]=tuple(obj[name])
    return ActionChunkV2(**obj)

def state_from_dict(obj):
    cls=ActionStateV2 if obj.get('action_format')=='action-v2' else v1.ActionState
    obj=_object(obj,cls)
    for name in ('held','pending_tap','owned','supported','cursor_uv','last_executed'):
        if not isinstance(obj[name],(tuple,list)):raise ValueError('state tuple field required')
        obj[name]=tuple(obj[name])
    return cls(**obj)

def from_v1(chunk,*,motion,capabilities):
    """Explicit lossless decode; unobserved appended labels remain masked."""
    if type(chunk) is not v1.ActionChunk:raise ValueError('explicit v1 ActionChunk required')
    profile='ui_client_px' if chunk.profile==v1.PROFILE else chunk.profile
    if profile!=motion.profile:raise ValueError('conversion profile mismatch')
    steps=tuple(ActionStepV2(s.step_id,s.offset_ms,v1.MOTION.decode(s.dx),v1.MOTION.decode(s.dy),s.commands+(0,)*49,s.wheel_y,s.text,s.kind) for s in chunk.steps)
    meta={f.name:getattr(chunk,f.name) for f in fields(v1.ActionChunk) if f.name not in ('steps','profile','schema')}
    return ActionChunkV2(steps=steps,profile=profile,motion=motion,capabilities=capabilities,label_mask=(True,)*63+FALSE112[:49],**meta)

def to_v1(chunk,*,profile):
    """Explicit only; refuse lost extended actions, fractional or non-codebook motion."""
    if type(chunk) is not ActionChunkV2:raise ValueError('explicit v2 ActionChunk required')
    expected='ui_client_px' if profile==v1.PROFILE else profile
    if expected!=chunk.profile:raise ValueError('conversion profile mismatch')
    steps=[]
    for s in chunk.steps:
        if any(s.commands[63:]):raise ValueError('v1 cannot represent extended command')
        if s.dx not in v1.MOTION.values or s.dy not in v1.MOTION.values:raise ValueError('v1 conversion would lose continuous motion')
        steps.append(v1.ActionStep(s.step_id,s.offset_ms,v1.MOTION.values.index(s.dx),v1.MOTION.values.index(s.dy),s.commands[:63],s.wheel_y,s.text,s.kind))
    return v1.ActionChunk(chunk.chunk_id,tuple(steps),chunk.commit_prefix,source=chunk.source,target=chunk.target,obs_id=chunk.obs_id,profile=profile,start_ms=chunk.start_ms,available_at_ms=chunk.available_at_ms,lease_until_ms=chunk.lease_until_ms)

class _Contract:
    channels=CHANNELS_V2
    modifiers=MODIFIERS_V2
    state_type=ActionStateV2
    step_type=ActionStepV2
    motion_decode=staticmethod(number)
    motion_encode=staticmethod(number)
    def __init__(self,motion):self.motion=motion
    def validate(self,chunk):
        if not isinstance(chunk,ActionChunkV2) or chunk.motion!=self.motion:raise v1.ActionConflict('v2 motion contract mismatch')

def create_executor(*,motion,state=None,allowed=None,**bindings):
    state=state or ActionStateV2(profile=motion.profile)
    if type(state) is not ActionStateV2:raise ValueError('v2 executor needs explicit112 state')
    allowed=state.supported if allowed is None else allowed;mask(allowed,'allowed')
    return v1.VirtualExecutor(state=state,allowed=allowed,profile=motion.profile,_contract=_Contract(motion),**bindings)

def compile_continuous(events,*,motion,initial_held=FALSE112,observed_label_mask=FALSE112,step_ms=50):
    """Raw observation compiler, not an authorization to execute recorded commands."""
    mask(initial_held,'initial held');mask(observed_label_mask,'observed label mask')
    compiled=v1.compile_raw_events(events,step_ms=step_ms,initial_held=initial_held,_contract=_Contract(motion));steps=[];unsupported=list(compiled.unsupported)
    for s in compiled.steps:
        try:ActionLabelV2(s,observed_label_mask,motion=motion,profile=motion.profile,dt_ms=step_ms)
        except ValueError as exc:unsupported.append((s.offset_ms//step_ms,str(exc)))
        else:steps.append(s)
    return v1.RawCompilation(compiled.raw,tuple(steps),tuple(sorted(unsupported)))

def encode_label(step,*,motion,observed_label_mask,actuator_capabilities=None,dt_ms=50):
    label=ActionLabelV2(step,observed_label_mask,actuator_capabilities,motion,motion.profile,dt_ms)
    return json.dumps(asdict(label),ensure_ascii=False,allow_nan=False,separators=(',',':'))

def decode_label(payload):
    obj=_object(json.loads(payload),ActionLabelV2);obj['step']=_parse_step(obj['step']);obj['motion']=_parse_motion(obj['motion'])
    if not isinstance(obj['observed_label_mask'],list):raise ValueError('observed label mask must be array')
    obj['observed_label_mask']=tuple(obj['observed_label_mask'])
    if obj['actuator_capabilities'] is not None:
        if not isinstance(obj['actuator_capabilities'],list):raise ValueError('actuator capabilities must be array or null')
        obj['actuator_capabilities']=tuple(obj['actuator_capabilities'])
    label=ActionLabelV2(**obj);return label.step,label


def quantize_motion(requested,carry):
    """Pure ties-even preview. Only the actuator commits returned carry."""
    if len(requested)!=2 or len(carry)!=2:raise ValueError('XY motion/carry required')
    accumulated=tuple(number(requested[i])+number(carry[i]) for i in range(2))
    rounded=tuple(round(v) for v in accumulated)
    return rounded,tuple(accumulated[i]-rounded[i] for i in range(2))
