"""CPU-only virtual process handover. Never sends OS input or imports torch.

VirtualExecutor remains a deterministic replay compiler. This receiver owns real
deadlines, snapshots and cleanup and deliberately does NOT call its advance().
"""
from __future__ import annotations

import time
import sys
from dataclasses import dataclass, field
from collections import OrderedDict
from queue import Empty, Full
from threading import RLock
from uuid import uuid4
from typing import Tuple,Optional,Callable,Union
from multiprocessing.queues import Queue
from .action import ActionChunk, ActionState, ActionStep, MotionSpec, TRUE112, create_executor
from .action_codec import ActionConflict, PROFILE
from .action_registry import PHYSICAL_MODIFIERS


@dataclass
class VirtualClock:
    value: int = 0

    def __call__(self) -> int:
        return self.value


@dataclass(frozen=True)
class MonotonicClock:
    origin_ns: int

    def __call__(self):
        return (time.monotonic_ns()-self.origin_ns)//1_000_000


@dataclass(frozen=True)
class SharedVirtualClock:
    """Injectable shared monotonic clock for real-process deterministic tests."""
    value: object

    def __call__(self):
        with self.value.get_lock(): return int(self.value.value)

    def set(self,now_ms):
        with self.value.get_lock():
            if type(now_ms) is not int or now_ms<self.value.value:
                raise ValueError('shared clock cannot move backwards')
            self.value.value=now_ms


@dataclass(frozen=True)
class ExecutorSnapshot:
    seq: int
    session_epoch: str
    now_ms: int
    held: tuple
    owned: tuple
    pending: tuple
    deferred_ups: tuple
    source: str
    target: str
    obs_id: str
    profile: str
    geometry_version: int
    focus_version: int
    last_executed_seq: int
    lease_id: str
    lease_until_ms: int
    closed: bool
    cursor_version: int = 0
    cursor_uv: tuple = (.5,.5)
    cursor_visible: bool = True
    cursor_position_valid: bool = True
    cursor_kind: str = 'predicted'
    width: float = 256.
    height: float = 256.
    supported: tuple = TRUE112
    text_focus: bool = False
    ime_preedit: bool = False
    last_executed: tuple = (0.,0.,0.)
    tick_ms: int = 50

    def action_state(self) -> ActionState:
        pending={row[0] for row in self.pending}
        return ActionState(cursor_uv=self.cursor_uv,cursor_visible=self.cursor_visible,
            cursor_position_valid=self.cursor_position_valid,cursor_kind=self.cursor_kind,
            held=self.held,owned=self.owned,pending_tap=tuple(i in pending for i in range(len(self.held))),
            supported=self.supported,width=self.width,height=self.height,profile=self.profile,
            text_focus=self.text_focus,ime_preedit=self.ime_preedit,last_executed=self.last_executed,dt=self.tick_ms/1000)


@dataclass(frozen=True)
class ActionProposal:
    proposal_id: str
    session_epoch: str
    steps: Tuple[ActionStep,...]
    commit_prefix: int
    obs_ms: int
    max_obs_age_ms: int
    base_snapshot_seq: int
    source: str = 'screen'
    target: str = 'ui'
    obs_id: str = 'f0'
    profile: str = PROFILE
    geometry_version: int = 0
    focus_version: int = 0
    lease_id: str = 'lease0'

    def __post_init__(self):
        if not self.proposal_id or not self.session_epoch or type(self.obs_ms) is not int or self.obs_ms<0:
            raise ValueError('invalid proposal identity/time')
        if type(self.max_obs_age_ms) is not int or self.max_obs_age_ms<0 or self.base_snapshot_seq<0:
            raise ValueError('invalid freshness/snapshot bound')
        # Reuse canonical schema validation, without assigning a capture-time start.
        ActionChunk(self.proposal_id,self.steps,self.commit_prefix,source=self.source,target=self.target,
                    obs_id=self.obs_id,profile=self.profile,motion=_handover_motion(self.profile),
                    dt_ms=50,capabilities=TRUE112,lease_until_ms=1)


@dataclass(frozen=True)
class AcceptAck:
    proposal_id: str
    start_ms: int
    commit_prefix: int
    snapshot: ExecutorSnapshot


@dataclass(frozen=True)
class RejectAck:
    proposal_id: str
    reason: str
    snapshot: ExecutorSnapshot


def _handover_motion(profile):
    if profile == 'ui_client_px':
        return MotionSpec()
    if profile == 'game_raw_counts':
        return MotionSpec('GAME_RAW_COUNTS','raw_count',(256.,256.),'raw-counts:identity-v1')
    raise ValueError('unsupported Action profile')


class HandoverExecutor:
    """One CPU owner, injectable common clock, replaceable policy prefix.

    seq can advance for passive cleanup; compatibility compares its predicted
    effects, not just equality of a counter. No model-controlled lease renewal.
    """
    def __init__(self, *, clock: Optional[Callable[[],int]]=None,session_epoch: Optional[str]=None,
                 lease_id: str='lease0',lease_until_ms: int=1000,tick_ms: int=50,max_lateness_ms: int=10,
                 source: str='screen',target: str='ui',obs_id: str='f0',profile: str=PROFILE):
        if tick_ms not in (50,100) or not 0<=max_lateness_ms<tick_ms:
            raise ValueError('invalid live scheduler profile')
        self.clock=clock or MonotonicClock(time.monotonic_ns())
        self.session_epoch=session_epoch or uuid4().hex
        self.lease_id=lease_id
        self.tick_ms=tick_ms; self.max_lateness_ms=max_lateness_ms
        self.executor=create_executor(motion=_handover_motion(profile),allowed=TRUE112,source=source,target=target,obs_id=obs_id,lease_until_ms=lease_until_ms)
        self.geometry_version=0; self.focus_version=0; self.obs_id=obs_id
        self.seq=0; self.last_executed_seq=0; self.last_heartbeat_ms=None
        self._scheduled=[]; self._snapshots=OrderedDict(); self._received=OrderedDict()
        self._lock=RLock()
        self.cleanup_delays=[]; self.dropped_steps=[]; self.last_stop_reason=None
        self.cursor_uv=(.5,.5); self.cursor_visible=True; self.cursor_position_valid=True
        self.cursor_kind='predicted'; self.cursor_version=0
        self.width=256.; self.height=256.; self.last_executed=(0.,0.,0.)

    def _now(self):
        now=self.clock()
        if type(now) is not int or now<self.executor.now_ms:
            raise ValueError('shared monotonic clock moved backwards')
        return now

    def _snapshot(self):
        ex=self.executor
        s=ExecutorSnapshot(self.seq,self.session_epoch,ex.now_ms,tuple(ex.held),tuple(ex.owned),
            tuple((i,t,g,tuple(mods)) for i,(t,g,mods) in sorted(ex._pending.items())),
            tuple(sorted(ex._deferred_ups)),ex.source,ex.target,self.obs_id,ex.profile,
            self.geometry_version,self.focus_version,self.last_executed_seq,self.lease_id,ex.lease_until_ms,ex._closed,
            cursor_version=self.cursor_version,cursor_uv=self.cursor_uv,cursor_visible=self.cursor_visible,
            cursor_position_valid=self.cursor_position_valid,cursor_kind=self.cursor_kind,
            width=self.width,height=self.height,supported=ex.allowed,text_focus=ex.text_focus,
            ime_preedit=ex.ime_preedit,last_executed=self.last_executed,tick_ms=self.tick_ms)
        self._snapshots[self.seq]=s
        if len(self._snapshots)>128: self._snapshots.popitem(last=False)
        return s

    def snapshot(self) -> ExecutorSnapshot:
        with self._lock:
            self._tick()
            return self._snapshot()

    def _tick(self):
        ex=self.executor; now=self._now(); ex.now_ms=now
        before=len(ex.history)
        for i,(deadline,g,mods) in tuple(ex._pending.items()):
            if deadline<=now and g==ex._generation[i]:
                self.cleanup_delays.append(dict(channel=i,due_ms=deadline,actual_ms=now,delay_ms=now-deadline))
        if not ex._closed and now>=ex.lease_until_ms:
            self._scheduled=[]; ex.hard_cancel('lease_expired'); self.last_stop_reason='lease_expired'
        else:
            ex._cleanup()
        if len(ex.history)!=before: self.seq+=1
        if ex._closed: return
        due=[]; future=[]
        for item in self._scheduled:
            (due if item[0]<=now else future).append(item)
        self._scheduled=future
        eligible=[]
        for when,chunk,step,proposal in due:
            reason=None
            if now-when>self.max_lateness_ms: reason='overdue_step'
            elif now-proposal.obs_ms>proposal.max_obs_age_ms: reason='observation_expired'
            if reason: self.dropped_steps.append(dict(step_id=step.step_id,proposal_id=proposal.proposal_id,reason=reason,at_ms=now))
            else: eligible.append((when,chunk,step,proposal))
        # At most ONE current step, never a burst even after a scheduling stall.
        for _,_,step,p in eligible[:-1]:
            self.dropped_steps.append(dict(step_id=step.step_id,proposal_id=p.proposal_id,reason='superseded_due_step',at_ms=now))
        if eligible:
            _,chunk,step,p=eligible[-1]
            taps=[i for i,c in enumerate(step.commands) if c==3]
            if len(taps)>1 and any(i in PHYSICAL_MODIFIERS for i in taps):
                self.dropped_steps.append(dict(step_id=step.step_id,proposal_id=p.proposal_id,reason='ambiguous_chord',at_ms=now))
                return
            try:
                history_start=len(ex.history)
                ex._run_step(chunk,step)
            except ActionConflict as err:
                self.dropped_steps.append(dict(step_id=step.step_id,proposal_id=p.proposal_id,reason=str(err),at_ms=now))
                self._scheduled=[]
            else:
                dx=dy=wheel=0.
                for event in ex.history[history_start:]:
                    if event.kind=='move': dx,dy=event.value
                    elif event.kind=='wheel': wheel=event.value
                if self.cursor_position_valid and (dx or dy):
                    u,v=self.cursor_uv
                    updated=(min(1.,max(0.,u+dx/(self.width-1))),min(1.,max(0.,v+dy/(self.height-1))))
                    dx=(updated[0]-u)*(self.width-1); dy=(updated[1]-v)*(self.height-1)
                    self.cursor_uv=updated; self.cursor_kind='predicted'; self.cursor_version+=1
                self.last_executed=(dx,dy,wheel)
                self.last_executed_seq+=1; self.seq+=1

    def tick(self) -> ExecutorSnapshot:
        with self._lock:
            self._tick()
            return self._snapshot()

    def _compatible(self,p,base):
        ex=self.executor
        if (p.source,p.target,p.profile,p.geometry_version,p.focus_version)!=(ex.source,ex.target,ex.profile,self.geometry_version,self.focus_version):
            return 'target/focus/geometry/profile conflict'
        if (p.obs_id,p.source,p.target,p.profile,p.geometry_version,p.focus_version)!=(base.obs_id,base.source,base.target,base.profile,base.geometry_version,base.focus_version):
            return 'proposal not bound to its base observation'
        if base.last_executed_seq!=self.last_executed_seq: return 'policy executed since snapshot'
        if base.cursor_version!=self.cursor_version: return 'cursor changed since snapshot'
        held=list(base.held); owned=list(base.owned)
        remaining=[]
        for i,t,g,mods in base.pending:
            if t<=ex.now_ms:
                if owned[i]: held[i]=False; owned[i]=False
            else: remaining.append((i,t,g,mods))
        deferred=[]
        for i in base.deferred_ups:
            if any(i in row[3] for row in remaining): deferred.append(i)
            elif owned[i]: held[i]=False; owned[i]=False
        actual=tuple((i,t,g,tuple(mods)) for i,(t,g,mods) in sorted(ex._pending.items()))
        if tuple(held)!=tuple(ex.held) or tuple(owned)!=tuple(ex.owned) or tuple(remaining)!=actual or tuple(deferred)!=tuple(sorted(ex._deferred_ups)):
            return 'held/pending conflict'
        return None

    def receive(self,p: ActionProposal) -> Union[AcceptAck,RejectAck]:
        with self._lock:
            self._tick(); ex=self.executor; now=ex.now_ms
            reason=None; base=self._snapshots.get(p.base_snapshot_seq)
            if p.session_epoch!=self.session_epoch: reason='wrong session epoch'
            elif ex._closed or p.lease_id!=self.lease_id: reason='lease unavailable'
            elif p.proposal_id in self._received: reason='duplicate proposal'
            elif p.obs_ms>now or now-p.obs_ms>p.max_obs_age_ms: reason='observation stale/future'
            elif base is None: reason='unknown/expired snapshot'
            elif any(s.offset_ms!=i*self.tick_ms for i,s in enumerate(p.steps)): reason='noncanonical tick offsets'
            else: reason=self._compatible(p,base)
            if reason: return RejectAck(p.proposal_id,reason,self._snapshot())
            start=((now+self.tick_ms-1)//self.tick_ms)*self.tick_ms
            if start>=ex.lease_until_ms: return RejectAck(p.proposal_id,'lease ends before start',self._snapshot())
            chunk=ActionChunk(p.proposal_id,p.steps,p.commit_prefix,source=p.source,target=p.target,
                obs_id=p.obs_id,profile=p.profile,motion=ex.contract.motion,dt_ms=self.tick_ms,capabilities=ex.allowed,
                start_ms=start,available_at_ms=p.obs_ms,lease_until_ms=ex.lease_until_ms)
            ex.obs_id=p.obs_id
            self._scheduled=[(start+s.offset_ms,chunk,s,p) for s in p.steps[:p.commit_prefix]]
            self._received[p.proposal_id]=True
            if len(self._received)>1024: self._received.popitem(last=False)
            self.seq+=1
            return AcceptAck(p.proposal_id,start,p.commit_prefix,self._snapshot())

    def heartbeat(self) -> None:
        with self._lock:
            self.last_heartbeat_ms=self._now()  # Never changes lease_until_ms.

    def set_context(self,**updates) -> None:
        if not set(updates)<={'source','target','obs_id','profile','geometry_version','focus_version'}:
            raise ValueError('unknown host context field')
        motion = _handover_motion(updates['profile']) if 'profile' in updates else None
        with self._lock:
            self.executor.now_ms=self._now()
            def current(k):
                return getattr(self,k) if k in ('geometry_version','focus_version','obs_id') else getattr(self.executor,k)
            critical=any(k!='obs_id' and current(k)!=v for k,v in updates.items())
            if critical:
                self._invalidate_policy('context_changed')
                self.executor._release_all_owned()
            for k,v in updates.items():
                if k in ('geometry_version','focus_version'): setattr(self,k,v)
                elif k=='obs_id': self.obs_id=v
                else: setattr(self.executor,k,v)
            if motion is not None:
                self.executor.contract.motion = motion
            self.seq+=1
            self._tick()

    def _invalidate_policy(self,reason):
        for _,_,step,p in self._scheduled:
            self.dropped_steps.append(dict(step_id=step.step_id,proposal_id=p.proposal_id,reason=reason,at_ms=self.executor.now_ms))
        self._scheduled=[]

    def observe_cursor(self,uv: Tuple[float,float],*,visible: bool=True,valid: bool=True) -> None:
        # Explicit host observation; this virtual module never calls an OS API.
        state=ActionState(cursor_uv=tuple(uv),cursor_visible=visible,cursor_position_valid=valid,width=self.width,height=self.height)
        with self._lock:
            self.executor.now_ms=self._now()
            self._invalidate_policy('cursor_observation_changed')
            self.cursor_uv=state.cursor_uv; self.cursor_visible=visible; self.cursor_position_valid=valid
            self.cursor_kind='observed'; self.cursor_version+=1; self.seq+=1
            self._tick()

    def stop(self,reason: str='STOP') -> ExecutorSnapshot:
        with self._lock:
            self.executor.now_ms=self._now()
            self._scheduled=[]; self.executor.hard_cancel(reason)
            self.last_stop_reason=reason; self.seq+=1
            return self._snapshot()


def put_latest(mailbox: Queue,proposal: ActionProposal) -> Union[ActionProposal,str,None]:
    """Single-producer bounded mailbox; return replaced proposal, never hide loss."""
    try:
        mailbox.put_nowait(proposal)
        return None
    except Full:
        try: replaced=mailbox.get(timeout=.05)
        except Empty: replaced='receiver_already_consumed'
        mailbox.put(proposal,timeout=.05)
        return replaced


def worker_main(proposal_mailbox: Queue,control_channel: Queue,ack_channel: Queue,config: dict) -> None:
    """Spawn-safe virtual worker. Acks/cleanup are never overwritten by proposals.

    No OS executor is implemented here. An unreachable consumer cannot be promised
    delivery; independent cleanup still runs until the host-owned intent lease ends.
    """
    cfg=dict(config)
    origin=cfg.pop('origin_ns')
    clock=cfg.pop('clock',None) or MonotonicClock(origin)
    owner=HandoverExecutor(clock=clock,**cfg)
    ack_channel.put(dict(kind='ready',snapshot=owner.snapshot(),torch_imported='torch' in sys.modules))
    last_exec=0; last_drop=0
    while True:
        for _ in range(16):
            try: control=control_channel.get_nowait()
            except Empty: break
            if control in ('STOP','TAKEOVER'): owner.stop(control)
            elif control=='HEARTBEAT': owner.heartbeat()
            else: ack_channel.put(dict(kind='control_rejected',reason='unknown control'))
        snapshot=owner.tick()
        if snapshot.closed:
            ack_channel.put(dict(kind='stopped',reason=owner.last_stop_reason,snapshot=snapshot,history=tuple(owner.executor.history),dropped_steps=tuple(owner.dropped_steps)))
            return
        if snapshot.last_executed_seq!=last_exec:
            last_exec=snapshot.last_executed_seq
            ack_channel.put(dict(kind='executed',snapshot=snapshot))
        if len(owner.dropped_steps)!=last_drop:
            ack_channel.put(dict(kind='dropped',snapshot=snapshot,dropped_steps=tuple(owner.dropped_steps[last_drop:])))
            last_drop=len(owner.dropped_steps)
        try: p=proposal_mailbox.get_nowait()
        except Empty: p=None
        if p is not None:
            if not isinstance(p,ActionProposal):
                ack_channel.put(dict(kind='rejected',reason='invalid proposal type',snapshot=owner.snapshot()))
            else:
                ack=owner.receive(p)
                ack_channel.put(dict(kind='accepted' if isinstance(ack,AcceptAck) else 'rejected',ack=ack))
        time.sleep(.005)


def main():
    """`python -m hnets.action_handover`: start and stop one virtual child."""
    import multiprocessing as mp
    ctx=mp.get_context('spawn')
    proposals=ctx.Queue(maxsize=1); controls=ctx.Queue(); acks=ctx.Queue()
    child=ctx.Process(target=worker_main,args=(proposals,controls,acks,dict(origin_ns=time.monotonic_ns(),lease_until_ms=1000)))
    child.start()
    print(acks.get(timeout=5))
    controls.put('STOP')
    print(acks.get(timeout=5)); child.join(timeout=5)
    if child.is_alive(): raise RuntimeError('virtual worker did not stop')
    proposals.close(); controls.close(); acks.close()


if __name__=='__main__':
    main()
