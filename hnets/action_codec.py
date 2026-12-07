"""R12 v1 codec and virtual-clock compiler. No OS input or wall-clock I/O.

Motion units are client physical pixels only in the synthetic-ui-v1 profile.
Raw logs are retained independently of their lossy fixed-rate labels.
"""
from __future__ import annotations

import json
import math
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Tuple, ClassVar

SCHEMA = 'action-v1'
PROFILE = 'synthetic-ui-v1'
KEYBOARD = (tuple('ABCDEFGHIJKLMNOPQRSTUVWXYZ') + tuple('0123456789') +
            ('Left','Right','Up','Down','Space','Enter','Tab','Esc','Backspace','Delete',
             'Home','End','PageUp','PageDown','LShift','RShift','LCtrl','RCtrl','LAlt','RAlt',
             'F1','F2','F3','F4'))
CHANNELS = ('LMB','RMB','MMB') + KEYBOARD
MODIFIERS = tuple(CHANNELS.index(k) for k in ('LShift','RShift','LCtrl','RCtrl','LAlt','RAlt'))
# Stable physical US scan-code identities; layout-specific text uses TEXT_COMMIT.
_letters = (0x1e,0x30,0x2e,0x20,0x12,0x21,0x22,0x23,0x17,0x24,0x25,0x26,0x32,
            0x31,0x18,0x19,0x10,0x13,0x1f,0x14,0x16,0x2f,0x11,0x2d,0x15,0x2c)
SCAN_CODES = dict(zip(tuple('ABCDEFGHIJKLMNOPQRSTUVWXYZ'),_letters))
SCAN_CODES.update(dict(zip(tuple('0123456789'),(0x0b,2,3,4,5,6,7,8,9,10))))
SCAN_CODES.update(dict(zip(KEYBOARD[36:],(0xe04b,0xe04d,0xe048,0xe050,0x39,0x1c,0xf,1,0xe,0xe053,
    0xe047,0xe04f,0xe049,0xe051,0x2a,0x36,0x1d,0xe01d,0x38,0xe038,0x3b,0x3c,0x3d,0x3e))))
KINDS = ('STATE','IDLE','PAD','NO_UPDATE','SOURCE_MISSING','ALL_RELEASED')
FALSES = (False,) * 63
TRUES = (True,) * 63
ZERO = 16


class ActionConflict(ValueError):
    """Valid serialization, but the requested transition is not executable."""


class MotionCodebook:
    positive = (1,2,3,4,6,8,12,16,24,32,48,64,96,128,192,256)
    values = tuple(-x for x in reversed(positive)) + (0,) + positive

    def quantize(self, value: float) -> int:
        if not math.isfinite(value):
            raise ValueError('non-finite motion')
        # Nearest representative, ties toward zero, including saturation.
        return min(range(len(self.values)),key=lambda i:(abs(value-self.values[i]),abs(self.values[i])))

    def decode(self, index: int) -> int:
        if type(index) is not int or not 0 <= index < len(self.values):
            raise ValueError('motion ID outside codebook')
        return self.values[index]

    def cell_bounds(self, index: int) -> Tuple[float,float]:
        x=self.decode(index)
        lo=-256. if index==0 else (x+self.values[index-1])/2
        hi=256. if index==32 else (x+self.values[index+1])/2
        return lo,hi

    def error_bound(self, index: int) -> float:
        """Bound for inputs clamped to [-256,256]; raw saturation error is unbounded."""
        lo,hi=self.cell_bounds(index)
        return max(abs(self.values[index]-lo),abs(hi-self.values[index]))


MOTION = MotionCodebook()


@dataclass(frozen=True)
class ActionState:
    _n_channels: ClassVar[int] = 63
    cursor_visible: bool = True
    cursor_position_valid: bool = True
    cursor_uv: Tuple[float,float] = (.5,.5)
    cursor_kind: str = 'observed'
    held: Tuple[bool,...] = FALSES
    pending_tap: Tuple[bool,...] = FALSES
    owned: Tuple[bool,...] = FALSES
    supported: Tuple[bool,...] = TRUES
    last_executed: Tuple[float,float,float] = (0.,0.,0.)
    dt: float = .05
    width: float = 256.
    height: float = 256.
    profile: str = PROFILE
    kind: str = 'STATE'
    text_focus: bool = False
    text_ready: bool = False
    ime_preedit: bool = False

    def __post_init__(self):
        for name in ('held','pending_tap','owned','supported'):
            values=getattr(self,name)
            if not isinstance(values,tuple) or len(values)!=self._n_channels or any(type(x) is not bool for x in values):
                raise ValueError(name+f' must contain {self._n_channels} booleans')
        if any(p and not h for p,h in zip(self.pending_tap,self.held)):
            raise ValueError('pending tap must be held')
        if any(o and not h for o,h in zip(self.owned,self.held)):
            raise ValueError('owned hold must be held')
        if self.kind not in KINDS or self.cursor_kind not in ('observed','predicted'):
            raise ValueError('unknown state kind')
        if len(self.cursor_uv)!=2 or len(self.last_executed)!=3:
            raise ValueError('state feature shape')
        if not all(math.isfinite(x) for x in (*self.cursor_uv,*self.last_executed,self.dt,self.width,self.height)):
            raise ValueError('non-finite state')
        if min(self.width,self.height)<2 or self.dt<0:
            raise ValueError('invalid geometry/time')
        if self.cursor_position_valid and not all(0<=x<=1 for x in self.cursor_uv):
            raise ValueError('valid cursor outside client')


@dataclass(frozen=True)
class ActionStep:
    _n_channels: ClassVar[int] = 63
    _continuous: ClassVar[bool] = False
    step_id: str
    offset_ms: int
    dx: int = ZERO
    dy: int = ZERO
    commands: Tuple[int,...] = (0,)*63
    wheel_y: int = 0
    text: Optional[str] = None
    kind: str = 'STATE'

    def __post_init__(self):
        if not self.step_id or type(self.offset_ms) is not int or self.offset_ms<0:
            raise ValueError('invalid step identity/time')
        if self._continuous:
            if any(type(v) not in (int,float) or not math.isfinite(v) for v in (self.dx,self.dy)):
                raise ValueError('finite continuous dx/dy required')
        else:
            MOTION.decode(self.dx); MOTION.decode(self.dy)
        if not isinstance(self.commands,tuple) or len(self.commands)!=self._n_channels or any(type(c) is not int or c not in range(4) for c in self.commands):
            raise ValueError(f'{self._n_channels} four-way commands required')
        if type(self.wheel_y) is not int or self.wheel_y not in (-1,0,1) or self.kind not in KINDS:
            raise ValueError('invalid wheel/kind')
        neutral=0 if self._continuous else ZERO
        active=self.dx!=neutral or self.dy!=neutral or any(self.commands) or self.wheel_y!=0
        if self.kind!='STATE' and (active or self.text is not None):
            raise ValueError('special kind cannot contain actions')
        if self.text is not None:
            if not isinstance(self.text,str) or len(self.text)>512 or len(self.text.encode('utf-8'))>2048:
                raise ValueError('TEXT_COMMIT exceeds 512 chars / 2048 UTF-8 bytes')
            if active:
                raise ValueError('TEXT_COMMIT conflicts with physical actions')


@dataclass(frozen=True)
class ActionChunk:
    _schema: ClassVar[str] = SCHEMA
    _step_type: ClassVar[type] = ActionStep
    chunk_id: str
    steps: Tuple[ActionStep,...]
    commit_prefix: int
    source: str = 'screen'
    target: str = 'ui'
    obs_id: str = 'f0'
    profile: str = PROFILE
    start_ms: int = 0
    available_at_ms: int = 0
    lease_until_ms: int = 1000
    schema: str = SCHEMA

    def __post_init__(self):
        if self.schema!=self._schema or not all(isinstance(x,str) and x for x in (self.chunk_id,self.source,self.target,self.obs_id,self.profile)):
            raise ValueError('unknown schema / empty binding')
        if not isinstance(self.steps,tuple) or not all(type(s) is self._step_type for s in self.steps):
            raise ValueError('steps must be an immutable ActionStep tuple')
        if not 1<=len(self.steps)<=8 or type(self.commit_prefix) is not int or not 1<=self.commit_prefix<=len(self.steps):
            raise ValueError('require 1 <= K <= H <= 8')
        times=[s.offset_ms for s in self.steps]
        if times!=sorted(set(times)) or len({s.step_id for s in self.steps})!=len(self.steps):
            raise ValueError('step times/IDs must be unique and ordered')
        if any(type(x) is not int for x in (self.start_ms,self.available_at_ms,self.lease_until_ms)):
            raise ValueError('integer milliseconds required')
        if not 0<=self.available_at_ms<=self.start_ms<self.lease_until_ms:
            raise ValueError('non-causal or expired chunk')


def encode_chunk(chunk: ActionChunk) -> str:
    return json.dumps(asdict(chunk),ensure_ascii=False,allow_nan=False,separators=(',',':'))


def decode_chunk(payload: str) -> ActionChunk:
    obj=json.loads(payload)
    if isinstance(obj,dict) and obj.get('action_format')=='action-v2':
        from .action_v2 import decode_v2_chunk
        return decode_v2_chunk(payload)
    from dataclasses import fields
    if not isinstance(obj,dict) or set(obj)!={f.name for f in fields(ActionChunk)}:
        raise ValueError('unknown/missing chunk fields')
    if not isinstance(obj['steps'],list):
        raise ValueError('steps must be an array')
    steps=[]
    for item in obj['steps']:
        if not isinstance(item,dict) or set(item)!={f.name for f in fields(ActionStep)}:
            raise ValueError('unknown/missing step fields')
        item=dict(item)
        if not isinstance(item['commands'],list): raise ValueError('commands must be an array')
        item['commands']=tuple(item['commands'])
        steps.append(ActionStep(**item))
    return ActionChunk(**dict(obj,steps=tuple(steps)))


@dataclass(frozen=True)
class Event:
    time_ms: int
    kind: str
    channel: str = ''
    value: Any = None
    step_id: str = ''


class VirtualExecutor:
    """Pure event compiler; its history is executed virtual effects, never proposals.

    Source/target/obs/profile are host-owned bindings. A model cannot renew lease.
    Normal submit replaces policy suffix only; cleanup is a separate lifetime.
    """
    def __init__(self, *, state: Optional[ActionState]=None, source='screen',target='ui',obs_id='f0',
                 profile=PROFILE,lease_until_ms=1000,pulse_ms=40,allowed=TRUES,text_focus=False,_contract=None):
        if not 30<=pulse_ms<=50 or lease_until_ms<=0 or len(allowed)!=(63 if _contract is None else len(_contract.channels)):
            raise ValueError('invalid executor profile')
        state=state or ActionState()
        if state.profile!=profile: raise ValueError('state/executor profile mismatch')
        expected_state=ActionState if _contract is None else _contract.state_type
        if type(state) is not expected_state:raise ValueError('executor/state action format mismatch')
        self.channels=CHANNELS if _contract is None else _contract.channels
        self.modifiers=MODIFIERS if _contract is None else _contract.modifiers
        self.state_type=ActionState if _contract is None else _contract.state_type
        self.motion_decode=MOTION.decode if _contract is None else _contract.motion_decode
        self.action_format='action-v1' if _contract is None else 'action-v2'
        self.contract=_contract
        self.source,self.target,self.obs_id,self.profile=source,target,obs_id,profile
        self.lease_until_ms,self.pulse_ms=lease_until_ms,pulse_ms
        self.now_ms=0
        self.held=list(state.held); self.owned=list(state.owned)
        if any(state.pending_tap):
            raise ValueError('cannot restore pending tap without its cleanup deadline')
        self.allowed=tuple(allowed)
        self.text_focus=text_focus or state.text_focus
        self.ime_preedit=state.ime_preedit
        self.history=[]
        self._queue=[]
        self._pending={}
        self._generation=[0]*len(self.channels)
        self._deferred_ups=set()
        self._seen=OrderedDict()
        self._closed=False

    def _binding(self, chunk):
        if getattr(chunk,'action_format','action-v1')!=self.action_format:
            raise ActionConflict('executor action format mismatch')
        if self.contract is not None:self.contract.validate(chunk)
        if (chunk.source,chunk.target,chunk.obs_id,chunk.profile)!=(self.source,self.target,self.obs_id,self.profile):
            raise ActionConflict('stale source/target/observation/profile')
        if self._closed or chunk.lease_until_ms>self.lease_until_ms or self.now_ms>=chunk.lease_until_ms:
            raise ActionConflict('lease unavailable')

    def submit(self, chunk: ActionChunk):
        self._binding(chunk)
        if chunk.start_ms<self.now_ms:
            raise ActionConflict('late chunk; do not replay stale suffix')
        self.lease_until_ms=min(self.lease_until_ms,chunk.lease_until_ms)
        self._queue=[(chunk.start_ms+s.offset_ms,chunk,s) for s in chunk.steps[:chunk.commit_prefix]]

    def _event(self, kind, index=None, value=None, sid=''):
        self.history.append(Event(self.now_ms,kind,'' if index is None else self.channels[index],value,sid))

    def snapshot(self, **observed_metadata):
        """Virtual key state only; caller supplies any observed cursor metadata.

        Pending deadlines remain owned by this executor. To compile a successor
        from this snapshot, pass this same executor, not a fresh instance.
        """
        return self.state_type(held=tuple(self.held),owned=tuple(self.owned),
            pending_tap=tuple(i in self._pending for i in range(len(self.channels))),
            supported=self.allowed,profile=self.profile,text_focus=self.text_focus,
            ime_preedit=self.ime_preedit,**observed_metadata)

    def _release(self, i):
        if self.held[i] and self.owned[i]:
            self._event('up',i)
            self.held[i]=False; self.owned[i]=False
        self._pending.pop(i,None)
        self._generation[i]+=1

    def _release_all_owned(self):
        # Release keys before their modifiers; never release foreign physical holds.
        for i in tuple(i for i in range(len(self.channels)) if i not in self.modifiers)+self.modifiers:
            self._release(i)
        self._deferred_ups.clear()

    def hard_cancel(self, reason='cancel'):
        self._queue=[]
        self._release_all_owned()
        self._closed=True

    def _cleanup(self):
        due=[i for i,(t,g,mods) in self._pending.items() if t<=self.now_ms]
        for i in due:
            t,g,mods=self._pending.get(i,(0,-1,()))
            if g==self._generation[i]: self._release(i)
        for i in tuple(sorted(self._deferred_ups)):
            if not any(i in p[2] for p in self._pending.values()):
                self._release(i); self._deferred_ups.remove(i)

    def _run_step(self, chunk, step):
        self._binding(chunk)
        identity=(chunk.chunk_id,step.step_id)
        if identity in self._seen: return
        if step.kind in ('IDLE','PAD','NO_UPDATE','SOURCE_MISSING'):
            pass
        elif step.kind=='ALL_RELEASED':
            self._release_all_owned()
        else:
            # Preflight the entire step before applying even the first down.
            for i,c in enumerate(step.commands):
                if c and not self.allowed[i]: raise ActionConflict('unsupported channel: '+self.channels[i])
                if c==3 and self.held[i]: raise ActionConflict('click requires released channel: '+self.channels[i])
                if c==1 and i in self._pending: raise ActionConflict('tap pending: '+self.channels[i])
                if c in (1,3) and i in self._deferred_ups: raise ActionConflict('modifier release pending')
                if c==2 and self.held[i] and not self.owned[i]: raise ActionConflict('cannot release foreign hold')
            if step.text is not None:
                if not self.text_focus or self.ime_preedit or any(self.held[i] for i in self.modifiers):
                    raise ActionConflict('TEXT_COMMIT requires focus, no preedit/modifier')
                self._event('text',value=step.text,sid=step.step_id)
            else:
                down=[i for i,c in enumerate(step.commands) if c==1 and not self.held[i]]
                for i in sorted(down,key=lambda i:(i not in self.modifiers,i)):
                    self.held[i]=True; self.owned[i]=True; self._event('down',i,sid=step.step_id)
                dx,dy=self.motion_decode(step.dx),self.motion_decode(step.dy)
                if dx or dy: self._event('move',value=(dx,dy),sid=step.step_id)
                if step.wheel_y: self._event('wheel',value=step.wheel_y,sid=step.step_id)
                taps=[i for i,c in enumerate(step.commands) if c==3]
                for i in taps:
                    self._generation[i]+=1
                    self.held[i]=True; self.owned[i]=True; self._event('down',i,sid=step.step_id)
                    mods=tuple(m for m in self.modifiers if self.held[m])
                    self._pending[i]=(self.now_ms+self.pulse_ms,self._generation[i],mods)
                for i in sorted((i for i,c in enumerate(step.commands) if c==2),key=lambda i:(i in self.modifiers,i)):
                    if i in self.modifiers and any(i in p[2] for p in self._pending.values()):
                        self._deferred_ups.add(i)
                    else: self._release(i)
        self._seen[identity]=True
        if len(self._seen)>1024: self._seen.popitem(last=False)

    def advance(self, until_ms: int):
        if type(until_ms) is not int or until_ms<self.now_ms:
            raise ValueError('virtual clock cannot go backwards')
        while True:
            next_policy=self._queue[0][0] if self._queue else math.inf
            next_cleanup=min((p[0] for p in self._pending.values()),default=math.inf)
            expiry=self.lease_until_ms if not self._closed else math.inf
            when=min(next_policy,next_cleanup,expiry)
            if when>until_ms: break
            self.now_ms=int(when)
            if when==expiry:
                self.hard_cancel('lease_expired'); continue
            self._cleanup()  # Cleanup wins a tie with the next policy step.
            if self._queue and self._queue[0][0]==when:
                _,chunk,step=self._queue.pop(0)
                taps=[i for i,c in enumerate(step.commands) if c==3]
                if len(taps)>1 and any(i in self.modifiers for i in taps):
                    self._queue=[]
                    raise ActionConflict('ambiguous modifier tap chord')
                # Exceptions preserve cleanup/holds but discard unexecuted policy.
                rest=self._queue
                self._queue=[]
                self._run_step(chunk,step)
                if not self._closed: self._queue=rest
        self.now_ms=until_ms
        return tuple(self.history)


@dataclass(frozen=True)
class RawEvent:
    time_ms: int
    kind: str
    channel: str = ''
    value: Any = 0

    def __post_init__(self):
        if type(self.time_ms) is not int or self.time_ms<0:
            raise ValueError('raw time must be nonnegative integer milliseconds')


@dataclass(frozen=True)
class RawCompilation:
    raw: Tuple[RawEvent,...]
    steps: Tuple[ActionStep,...]
    unsupported: Tuple[Tuple[int,str],...]


def compile_raw_events(events, *, step_ms=50, initial_held=FALSES, _contract=None) -> RawCompilation:
    """Loss-aware label compiler: preserve raw order; report unrepresentable bins."""
    channels=CHANNELS if _contract is None else _contract.channels
    modifiers=MODIFIERS if _contract is None else _contract.modifiers
    step_type=ActionStep if _contract is None else _contract.step_type
    neutral=ZERO if _contract is None else 0.0
    quantize=MOTION.quantize if _contract is None else _contract.motion_encode
    raw=tuple(events)
    if step_ms<1 or len(initial_held)!=len(channels) or any(e.time_ms<0 for e in raw):
        raise ValueError('invalid raw clock/state')
    if [e.time_ms for e in raw]!=sorted(e.time_ms for e in raw):
        raise ValueError('raw events must already be time ordered')
    groups={}
    for e in raw: groups.setdefault(e.time_ms//step_ms,[]).append(e)
    steps=[]; unsupported=[]; held=list(initial_held)
    for slot,group in groups.items():
        cmds=[0]*len(channels); reason=''; dx=dy=neutral; wheel=0; text=None
        kinds={e.kind for e in group}
        if not kinds<= {'down','up','move','wheel','text'}:
            reason='unsupported raw kind'
        for name in {e.channel for e in group if e.kind in ('down','up')}:
            if name not in channels:
                reason='unsupported raw channel'; continue
            i=channels.index(name); seq=[e.kind for e in group if e.channel==name and e.kind in ('down','up')]
            if seq==['down','up'] and not held[i]: cmds[i]=3
            elif seq==['down'] and not held[i]: cmds[i]=1
            elif seq==['down']: reason='auto-repeat/redundant down is not a state transition'
            elif seq==['up']: cmds[i]=2
            else: reason='multiple/reversed transitions in one micro-step'
        moves=[e for e in group if e.kind=='move']
        wheels=[e.value for e in group if e.kind=='wheel']
        texts=[e.value for e in group if e.kind=='text']
        if len(moves)>1 or len(wheels)>1 or len(texts)>1:
            reason='multiple motion/wheel/text events require split'
        if moves: dx,dy=(quantize(x) for x in moves[0].value)
        if wheels:
            wheel=wheels[0]
            if type(wheel) is not int or wheel not in (-1,0,1): reason='non-detent wheel requires split'
        if texts: text=texts[0]
        # Only canonical event order can be labeled without concealing reordering.
        ranks=[]
        for e in group:
            if e.kind=='down':
                i=channels.index(e.channel) if e.channel in channels else -1
                ranks.append(4 if i>=0 and cmds[i]==3 else (0 if i in modifiers else 1))
            elif e.kind=='move': ranks.append(2)
            elif e.kind in ('wheel','text'): ranks.append(3)
            elif e.kind=='up': ranks.append(6 if e.channel in [channels[i] for i in modifiers] else 5)
        if ranks!=sorted(ranks): reason='raw order differs from canonical micro-step order'
        if sum(c==3 for c in cmds)>1 and any(cmds[i]==3 for i in modifiers):
            reason='ambiguous modifier tap chord'
        if text is not None and (moves or wheels or any(cmds)): reason='text/physical conflict'
        if reason:
            unsupported.append((slot,reason))
        else:
            steps.append(step_type(str(slot),slot*step_ms,dx,dy,tuple(cmds),wheel,text))
        # Raw state persists even across an unsupported label interval.
        for e in group:
            if e.channel in channels and e.kind in ('down','up'):
                held[channels.index(e.channel)]=e.kind=='down'
    return RawCompilation(raw,tuple(steps),tuple(unsupported))
