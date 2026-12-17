"""Action state, steps, chunks and observed labels."""
from hnets.action_registry import ACTION_WIRE_FORMAT, ACTION_LABEL_WIRE_FORMAT
from dataclasses import dataclass,field,fields,asdict,replace
from typing import ClassVar
import json,math
from . import action_codec as codec
from .action_registry import PHYSICAL_CHANNELS,PHYSICAL_MODIFIERS,CHANNEL_TABLE_ID,CHANNEL_TABLE_HASH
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
class ActionState(codec._ActionStateFields):
    _n_channels: ClassVar[int]=112
    held: tuple=FALSE112
    pending_tap: tuple=FALSE112
    owned: tuple=FALSE112
    supported: tuple=FALSE112
    profile: str='ui_client_px'
    action_format: str=ACTION_WIRE_FORMAT
    def __post_init__(self):
        super().__post_init__()
        if self.action_format!=ACTION_WIRE_FORMAT or self.profile not in ('ui_client_px','game_raw_counts'):raise ValueError('Action state profile/format mismatch')

@dataclass(frozen=True)
class ActionStep(codec._ActionStepFields):
    _n_channels: ClassVar[int]=112
    dx: float=0.0
    dy: float=0.0
    commands: tuple=(0,)*112
    action_format: str=ACTION_WIRE_FORMAT
    def __post_init__(self):
        super().__post_init__()
        if self.action_format!=ACTION_WIRE_FORMAT or not isinstance(self.step_id,str) or not self.step_id:raise ValueError('Action step format/identity mismatch')

def _header(value):
    if value.action_format!=ACTION_WIRE_FORMAT or value.channel_table_id!=CHANNEL_TABLE_ID or value.channel_table_hash!=CHANNEL_TABLE_HASH:raise ValueError('Action format/registry mismatch')
    if not isinstance(value.motion,MotionSpec) or value.profile!=value.motion.profile:raise ValueError('profile/motion mismatch')
    if type(value.dt_ms) is not int or value.dt_ms not in (50,100):raise ValueError('Action grid requires 50 or 100ms steps')

def _step_range(step,motion,dt_ms):
    if type(step) is not ActionStep:raise ValueError('explicit Action step required')
    if step.offset_ms%dt_ms:raise ValueError('off-grid Action step')
    if abs(step.dx)>motion.axis_range[0] or abs(step.dy)>motion.axis_range[1]:raise ValueError('motion outside declared per-axis range')

@dataclass(frozen=True)
class ActionChunk(codec._ActionChunkFields):
    _schema: ClassVar[str]=ACTION_WIRE_FORMAT
    _step_type: ClassVar[type]=ActionStep
    schema: str=ACTION_WIRE_FORMAT
    profile: str='ui_client_px'
    action_format: str=ACTION_WIRE_FORMAT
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
class ActionLabel:
    """Observation-only target. No lease/commit/source authority and never executable."""
    step: ActionStep
    observed_label_mask: tuple=FALSE112
    actuator_capabilities: tuple | None=None
    motion: MotionSpec=field(default_factory=MotionSpec)
    profile: str='ui_client_px'
    dt_ms: int=50
    action_format: str=ACTION_WIRE_FORMAT
    record_format: str=ACTION_LABEL_WIRE_FORMAT
    channel_table_id: str=CHANNEL_TABLE_ID
    channel_table_hash: str=CHANNEL_TABLE_HASH
    def __post_init__(self):
        _header(self);_step_range(self.step,self.motion,self.dt_ms)
        if self.record_format!=ACTION_LABEL_WIRE_FORMAT:raise ValueError('unknown label record format')
        mask(self.observed_label_mask,'observed label mask')
        if self.actuator_capabilities is not None:mask(self.actuator_capabilities,'actuator capabilities')
        if any(c and not known for c,known in zip(self.step.commands,self.observed_label_mask)):raise ValueError('active label on unobserved channel')

def _object(value,cls):
    if not isinstance(value,dict) or set(value)!={f.name for f in fields(cls)}:raise ValueError('unknown/missing '+cls.__name__+' fields')
    return dict(value)

def _parse_step(value):
    obj=_object(value,ActionStep)
    if not isinstance(obj['commands'],list):raise ValueError('commands must be array')
    obj['commands']=tuple(obj['commands']);return ActionStep(**obj)

def _parse_motion(value):
    obj=_object(value,MotionSpec)
    if not isinstance(obj['axis_range'],list):raise ValueError('axis_range must be array')
    obj['axis_range']=tuple(obj['axis_range']);return MotionSpec(**obj)

def decode_action_chunk(payload):
    obj=_object(json.loads(payload),ActionChunk)
    if not isinstance(obj['steps'],list):raise ValueError('steps must be array')
    obj['steps']=tuple(_parse_step(value) for value in obj['steps']);obj['motion']=_parse_motion(obj['motion'])
    for name in ('capabilities','label_mask'):
        if not isinstance(obj[name],list):raise ValueError(name+' must be array')
        obj[name]=tuple(obj[name])
    return ActionChunk(**obj)

def state_from_dict(obj):
    cls=ActionState
    obj=_object(obj,cls)
    for name in ('held','pending_tap','owned','supported','cursor_uv','last_executed'):
        if not isinstance(obj[name],(tuple,list)):raise ValueError('state tuple field required')
        obj[name]=tuple(obj[name])
    return cls(**obj)

class _Contract:
    channels=PHYSICAL_CHANNELS
    modifiers=PHYSICAL_MODIFIERS
    state_type=ActionState
    step_type=ActionStep
    motion_decode=staticmethod(number)
    motion_encode=staticmethod(number)
    def __init__(self,motion):self.motion=motion
    def validate(self,chunk):
        if not isinstance(chunk,ActionChunk) or chunk.motion!=self.motion:raise codec.ActionConflict('Action motion contract mismatch')

def create_executor(*,motion,state=None,allowed=None,**bindings):
    state=state or ActionState(profile=motion.profile)
    if type(state) is not ActionState:raise ValueError('Action executor requires a 112-channel state')
    allowed=state.supported if allowed is None else allowed;mask(allowed,'allowed')
    return codec.VirtualExecutor(state=state,allowed=allowed,profile=motion.profile,_contract=_Contract(motion),**bindings)

def compile_continuous(events,*,motion,initial_held=FALSE112,observed_label_mask=FALSE112,step_ms=50):
    """Raw observation compiler, not an authorization to execute recorded commands."""
    mask(initial_held,'initial held');mask(observed_label_mask,'observed label mask')
    compiled=codec.compile_raw_events(events,step_ms=step_ms,initial_held=initial_held);steps=[];unsupported=list(compiled.unsupported)
    for s in compiled.steps:
        try:ActionLabel(s,observed_label_mask,motion=motion,profile=motion.profile,dt_ms=step_ms)
        except ValueError as exc:unsupported.append((s.offset_ms//step_ms,str(exc)))
        else:steps.append(s)
    return codec.RawCompilation(compiled.raw,tuple(steps),tuple(sorted(unsupported)))

def encode_label(step,*,motion,observed_label_mask,actuator_capabilities=None,dt_ms=50):
    label=ActionLabel(step,observed_label_mask,actuator_capabilities,motion,motion.profile,dt_ms)
    return json.dumps(asdict(label),ensure_ascii=False,allow_nan=False,separators=(',',':'))

def decode_label(payload):
    obj=_object(json.loads(payload),ActionLabel);obj['step']=_parse_step(obj['step']);obj['motion']=_parse_motion(obj['motion'])
    if not isinstance(obj['observed_label_mask'],list):raise ValueError('observed label mask must be array')
    obj['observed_label_mask']=tuple(obj['observed_label_mask'])
    if obj['actuator_capabilities'] is not None:
        if not isinstance(obj['actuator_capabilities'],list):raise ValueError('actuator capabilities must be array or null')
        obj['actuator_capabilities']=tuple(obj['actuator_capabilities'])
    label=ActionLabel(**obj);return label.step,label


def quantize_motion(requested,carry):
    """Pure ties-even preview. Only the actuator commits returned carry."""
    if len(requested)!=2 or len(carry)!=2:raise ValueError('XY motion/carry required')
    accumulated=tuple(number(requested[i])+number(carry[i]) for i in range(2))
    rounded=tuple(round(v) for v in accumulated)
    return rounded,tuple(accumulated[i]-rounded[i] for i in range(2))
