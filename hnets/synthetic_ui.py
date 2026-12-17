"""Headless synthetic-ui-v1 factory and bounded, event-driven evaluation.

Only UIObservation goes to a model. UIOracleInfo/demo triangulation belong to
the evaluator and must be excluded from policy inputs and held-out training.
The oracle measures environment/codec integration, not learned model quality.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace
from typing import Sequence, Tuple

import torch

from .action import ActionState, ActionStep
from .action_codec import Event, PROFILE
from .action_registry import PHYSICAL_CHANNELS
from .action_handover import ActionProposal, AcceptAck, HandoverExecutor, VirtualClock


@dataclass(frozen=True)
class UIObservation:
    image: torch.Tensor
    goal_text: str
    obs_id: str
    frame_seq: int
    target_version: str
    cursor_visible: bool
    cursor_position_valid: bool
    cursor_uv: Tuple[float, float]
    width: int = 256
    height: int = 256
    profile: str = PROFILE


@dataclass(frozen=True)
class UIWidget:
    widget_id: str
    kind: str
    color_name: str
    color: Tuple[float, float, float]
    shape: str
    bbox: Tuple[int, int, int, int]
    value: float = 0.

    @property
    def center(self):
        l, t, r, b = self.bbox
        return ((l+r)/2, (t+b)/2)

    @property
    def handle(self):
        l, t, r, b = self.bbox
        return (l+8+self.value*(r-l-16), (t+b)/2)

    def hit(self, x, y):
        l, t, r, b = self.bbox
        if self.kind == 'slider':
            hx, hy = self.handle
            return abs(x-hx) <= 7 and abs(y-hy) <= 13
        if self.shape == 'circle':
            cx, cy = self.center
            return ((x-cx)/((r-l)/2))**2+((y-cy)/((b-t)/2))**2 <= 1
        return l <= x < r and t <= y < b


@dataclass(frozen=True)
class UIOracleInfo:
    widgets: Tuple[UIWidget, ...]
    target_widget_id: str
    expected_effect: str
    describe_before: str
    describe_after: str
    template_id: str


@dataclass(frozen=True)
class UIEffect:
    state_changed: bool
    target_hit: bool
    false_click: int
    task_done: bool
    cursor_dist_px: float
    effect_summary: str


class SyntheticUIEnv:
    """Two disjoint layout families, local seeded RNG, no desktop dependencies.

    train = two-column grid, eval = central vertical stack. This is a template
    holdout, not a claim of generalization to arbitrary natural UI screenshots.
    Apply each executed event exactly once, in nondecreasing timestamp order.
    """
    def __init__(self):
        self.reset()

    def reset(self, seed=0, split='train', task_type='click') -> UIObservation:
        if type(seed) is not int or split not in ('train','eval') or task_type not in ('click','toggle','drag'):
            raise ValueError('invalid seed/split/task')
        rng = random.Random(seed*2+(split == 'eval'))
        self.split, self.task_type = split, task_type
        n = rng.randint(2,4)
        colors = [('red',(.9,.22,.18)),('blue',(.15,.45,.95)),
                  ('yellow',(.95,.8,.12)),('green',(.15,.8,.38))]
        rng.shuffle(colors)
        slots = list(range(4)); rng.shuffle(slots)
        target_index = rng.randrange(n)
        widgets = []
        for i in range(n):
            slot=slots[i]
            if split == 'train': x,y = 16+slot%2*132, 32+slot//2*132
            else: x,y = 80,16+slot*56
            x += rng.randint(-3,3); y += rng.randint(-3,3)
            kind = ('slider' if task_type == 'drag' else task_type) if i == target_index else 'click'
            shape = 'circle' if (i+seed)%2 else 'rectangle'
            name, rgb = colors[i]
            widgets.append(UIWidget(f'w{i}',kind,name,rgb,shape,(x,y,x+84,y+36)))
        self._widgets = widgets
        self._target_id = f'w{target_index}'
        target = widgets[target_index]
        noun = 'slider' if task_type == 'drag' else f'{target.shape} '+('toggle' if task_type == 'toggle' else 'button')
        verb = {'click':'Click','toggle':'Turn on','drag':'Drag to the right end of'}[task_type]
        self.goal_text = f'{verb} the {target.color_name} {noun}.'
        self.cursor = (float(rng.randrange(256)),float(rng.randrange(256)))
        self._pressed = None; self._left_down = False; self._done = False
        self._last_time = -1; self.frame_seq = 0
        self.target_version = f'{split}:{seed}:{task_type}'
        self._before = self._describe()
        return self.observe()

    def _target(self):
        return next(w for w in self._widgets if w.widget_id == self._target_id)

    def _describe(self):
        w=self._target()
        state = f'position={w.value:.3f}' if w.kind == 'slider' else ('on' if w.kind == 'toggle' and w.value else 'off' if w.kind == 'toggle' else 'clicked' if w.value else 'unclicked')
        return f'{w.color_name} {w.kind}: {state}'

    def oracle_info(self) -> UIOracleInfo:
        return UIOracleInfo(tuple(self._widgets),self._target_id,
            {'click':'clicked','toggle':'on','drag':'slider at right end'}[self.task_type],
            self._before,self._describe(),f'{self.split}-'+('grid' if self.split == 'train' else 'stack'))

    def _distance(self):
        w=self._target()
        target = (w.bbox[2]-8,w.center[1]) if w.kind == 'slider' else w.center
        return math.dist(self.cursor,target)

    def observe(self) -> UIObservation:
        image = torch.empty(3,256,256,dtype=torch.float32)
        image[:] = torch.tensor((.055,.07,.10))[:,None,None]
        # Inert decoration is visually distinct from interactive colored widgets.
        image[:,5:8,8:248] = .27
        image[:,246:249,8:248] = .19
        for i,w in enumerate(self._widgets):
            l,t,r,b=w.bbox
            color=torch.tensor(w.color)[:,None,None]
            if w.kind == 'slider':
                image[:,int(w.center[1])-2:int(w.center[1])+3,l:r]=.45
                hx,hy=map(round,w.handle)
                image[:,hy-13:hy+14,hx-7:hx+8]=color
            else:
                yy,xx=torch.meshgrid(torch.arange(t,b),torch.arange(l,r),indexing='ij')
                mask = ((xx-w.center[0])/42)**2+((yy-w.center[1])/18)**2 <= 1 if w.shape == 'circle' else torch.ones(b-t,r-l,dtype=torch.bool)
                region=image[:,t:b,l:r]
                region[:,mask]=color[:,0,0,None]
                if w.value: region[:,mask]=(region[:,mask]*.45+.5).clamp(0,1)
                # One to four visible white bars serve as deterministic glyphs.
                for mark in range(i+1): image[:,t+13:t+23,l+30+mark*6:l+33+mark*6]=.95
                if w.kind == 'toggle': image[:,t+3:t+8,l+5:l+13]=1. if w.value else .02
        x,y=map(round,self.cursor)
        # Black rim and white cross: visible against every widget color.
        image[:,max(0,y-5):min(256,y+6),max(0,x-2):min(256,x+3)]=0.
        image[:,max(0,y-2):min(256,y+3),max(0,x-5):min(256,x+6)]=0.
        image[:,max(0,y-4):min(256,y+5),x:x+1]=1.
        image[:,y:y+1,max(0,x-4):min(256,x+5)]=1.
        return UIObservation(image,self.goal_text,f'{self.target_version}:f{self.frame_seq}',self.frame_seq,
            self.target_version,True,True,tuple(v/255 for v in self.cursor))

    def apply_events(self, events: Sequence[Event]) -> UIEffect:
        # Validate the batch before any mutation. Unknown keyboard events are
        # accepted but inert; this v0.1 environment implements pointer tasks.
        events=tuple(events); previous=self._last_time
        for e in events:
            if not isinstance(e,Event) or type(e.time_ms) is not int or e.time_ms < previous:
                raise ValueError('events must be ordered executed Event objects')
            if e.kind not in ('move','down','up','wheel','text'): raise ValueError('unknown event kind')
            if e.kind == 'move' and (not isinstance(e.value,(tuple,list)) or len(e.value)!=2 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in e.value)):
                raise ValueError('finite dx/dy required')
            previous=e.time_ms
        changed=False; hit=False; false_clicks=0; summary=[]
        for e in events:
            self._last_time=e.time_ms
            if e.kind == 'move':
                self.cursor=tuple(min(255.,max(0.,a+float(b))) for a,b in zip(self.cursor,e.value))
                if self._left_down and self._pressed is not None:
                    w=self._widgets[self._pressed]
                    if w.kind == 'slider':
                        val=min(1.,max(0.,(self.cursor[0]-w.bbox[0]-8)/(w.bbox[2]-w.bbox[0]-16)))
                        changed |= val != w.value
                        self._widgets[self._pressed]=replace(w,value=val)
            elif e.channel == 'LMB' and e.kind == 'down' and not self._left_down:
                self._left_down=True
                self._pressed=next((i for i,w in enumerate(self._widgets) if w.hit(*self.cursor)),None)
            elif e.channel == 'LMB' and e.kind == 'up' and self._left_down:
                i=self._pressed; self._left_down=False; self._pressed=None
                w=self._widgets[i] if i is not None else None
                valid=w is not None and w.hit(*self.cursor)
                if valid:
                    if w.kind != 'slider':
                        value=1.-w.value if w.kind == 'toggle' else 1.
                        changed |= value != w.value
                        self._widgets[i]=replace(w,value=value)
                    hit |= w.widget_id == self._target_id
                    if w.widget_id == self._target_id:
                        self._done = bool(self._widgets[i].value >= (.9 if w.kind == 'slider' else 1.))
                    else: false_clicks+=1
                    summary.append(f'{w.widget_id} released: value={self._widgets[i].value:.3f}')
                else:
                    false_clicks+=1; summary.append('release outside original widget')
        if events: self.frame_seq+=1
        return UIEffect(changed,hit,false_clicks,self._done,self._distance(),'; '.join(summary) or 'no widget effect')


@dataclass(frozen=True)
class UIDemoSample:
    goal_text: str
    frame1: torch.Tensor
    action_state: ActionState
    target_chunk: ActionProposal
    frame2: torch.Tensor
    effect: UIEffect
    oracle_triangulation: UIOracleInfo


class OracleRelativePolicy:
    """Evaluator-only residual controller, with one optional no-click overshoot."""
    def __init__(self, *, overshoot_recovery=False, horizon=4):
        if not 1 <= horizon <= 8: raise ValueError('horizon must be 1..8')
        self.overshoot_recovery=overshoot_recovery; self.horizon=horizon
        self._overshot=False

    def reset(self): self._overshot=False

    def propose(self, observation: UIObservation, oracle: UIOracleInfo, snapshot, *, proposal_id):
        w=next(w for w in oracle.widgets if w.widget_id == oracle.target_widget_id)
        held=snapshot.held[0]
        dest=(w.bbox[2]-8,w.center[1]) if w.kind == 'slider' and held else w.handle if w.kind == 'slider' else w.center
        x,y=(v*255 for v in observation.cursor_uv)
        if self.overshoot_recovery and not self._overshot:
            # Overshoot movement is a separate chunk: never attach a click.
            self._overshot=True
            dx=dest[0]+(30 if dest[0]<200 else -30)-x
            dy=dest[1]-y
            steps=(ActionStep('overshoot',0,max(-256., min(256., dx)), max(-256., min(256., dy))),)
        elif math.dist((x,y),dest) > .6:
            steps=[]
            for i in range(self.horizon):
                dx,dy=dest[0]-x,dest[1]-y
                steps.append(ActionStep(str(i),i*snapshot.tick_ms,dx,dy))
                x=min(255.,max(0.,x+dx)); y=min(255.,max(0.,y+dy))
                if math.dist((x,y),dest) <= .6: break
            steps=tuple(steps)
        else:
            commands=[0]*len(PHYSICAL_CHANNELS)
            commands[0]=(2 if held else 1) if w.kind == 'slider' else 3
            steps=(ActionStep('release' if held else 'press',0,commands=tuple(commands)),)
        return _proposal(snapshot,steps,proposal_id,observation)


def _proposal(snapshot, steps, identity, observation):
    return ActionProposal(identity,snapshot.session_epoch,tuple(steps),len(steps),snapshot.now_ms,2000,
        snapshot.seq,source=snapshot.source,target=snapshot.target,obs_id=observation.obs_id,profile=observation.profile,
        geometry_version=snapshot.geometry_version,focus_version=snapshot.focus_version,lease_id=snapshot.lease_id)


@dataclass(frozen=True)
class ClosedLoopScorecard:
    success: bool
    false_clicks: int
    final_cursor_dist_px: float
    stuck_holds: int
    chunks_used: int
    steps_executed: int
    rejected_proposals: int
    stop_cleanup_ok: bool
    describe_before: str
    describe_after: str
    vision_frames: int
    samples: Tuple[UIDemoSample, ...]


def run_closed_loop_episode(env: SyntheticUIEnv, *, policy='oracle', oracle_policy=None,
                            session=None, vision_encoder=None, executor=None, clock=None,
                            max_chunks=20, inference_delay_ms=80) -> ClosedLoopScorecard:
    """Bounded CPU evaluator. Model path receives no UIOracleInfo or target IDs.

    A supplied session is reset at both episode boundaries. Model modules retain
    their caller-selected train/eval mode; inference runs under no_grad. Exported
    oracle samples hold evaluator labels, not additional model observations.
    """
    if policy not in ('oracle','model') or type(max_chunks) is not int or max_chunks<1:
        raise ValueError('invalid policy/budget')
    if type(inference_delay_ms) is not int or inference_delay_ms<0:
        raise ValueError('invalid inference delay')
    if (session is None) != (vision_encoder is None) or (policy == 'model' and session is None):
        raise ValueError('session and vision encoder required together; model needs both')
    if clock is None: clock=VirtualClock()
    if executor is not None and executor.clock is not clock: raise ValueError('executor must share the supplied virtual clock')
    if session is not None: session.reset()
    if executor is None:
        executor=HandoverExecutor(clock=clock,session_epoch=session.session_epoch if session else None,
            lease_until_ms=clock.value+(max_chunks*1000+5000),
            tick_ms=session.action_model.cfg.step_ms if session is not None else 50)
    elif session is not None:
        session.reset(session_epoch=executor.session_epoch)
    oracle_policy=oracle_policy or OracleRelativePolicy()
    oracle_policy.reset()
    initial=env.oracle_info(); samples=[]; false_clicks=0; rejected=0; frames=0
    history_index=len(executor.executor.history); used=0; success=False

    def apply_new():
        nonlocal history_index,false_clicks
        events=executor.executor.history[history_index:]
        history_index=len(executor.executor.history)
        effect=env.apply_events(events)
        false_clicks+=effect.false_click
        return effect

    def ingest_frame(observation):
        nonlocal frames
        frames+=1
        if session is not None:
            param=next(vision_encoder.parameters())
            packet=vision_encoder(observation.image.unsqueeze(0).to(device=param.device,dtype=param.dtype),
                frame_id=observation.frame_seq,capture_time=clock.value/1000,available_at=clock.value/1000)
            session.consume_vision(packet,session.stamp(clock.value,source='screen',capture_ms=clock.value,
                frame_seq=observation.frame_seq,target_version=observation.target_version))

    try:
        with torch.no_grad():
            observation=env.observe()
            if session is not None:
                device=next(session.lm.parameters()).device
                goal=torch.tensor([list(observation.goal_text.encode('utf-8'))],dtype=torch.long,device=device)
                session.consume_text(goal,session.stamp(clock.value,source='goal'))
            ingest_frame(observation)
            for turn in range(max_chunks):
                executor.set_context(obs_id=observation.obs_id)
                executor.observe_cursor(observation.cursor_uv)
                snap=executor.snapshot(); state=snap.action_state()
                if session is not None: session.consume_action(state,session.stamp(clock.value,source='screen'))
                identity=f'ui-{turn}'
                if policy == 'oracle':
                    proposal=oracle_policy.propose(observation,env.oracle_info(),snap,proposal_id=identity)
                else:
                    generated=session.action_model.generate_action_chunk(session.action_readout(),[state],commit_prefix=1)
                    # Bound the model to receding horizon K=1; never execute the uncommitted suffix.
                    proposal=_proposal(snap,generated['chunks'][0].steps[:1],identity,observation)
                if session is not None: session.note_proposal(identity,proposal)
                clock.value+=inference_delay_ms
                ack=executor.receive(proposal); used+=1
                if not isinstance(ack,AcceptAck):
                    rejected+=1
                    apply_new()
                    if session is not None: session.pending_proposals.pop(identity,None)
                    observation=env.observe(); ingest_frame(observation)
                    if ack.snapshot.closed: break
                    continue
                all_effects=[]
                # Visit each policy tick plus tap cleanup without a catch-up burst.
                for step in proposal.steps[:ack.commit_prefix]:
                    clock.value=ack.start_ms+step.offset_ms
                    executor.tick(); all_effects.append(apply_new())
                clock.value+=executor.tick_ms
                result=executor.tick(); all_effects.append(apply_new())
                effect=UIEffect(any(e.state_changed for e in all_effects),any(e.target_hit for e in all_effects),
                    sum(e.false_click for e in all_effects),all_effects[-1].task_done,env._distance(),
                    '; '.join(e.effect_summary for e in all_effects))
                after=env.observe(); ingest_frame(after)
                if policy == 'oracle':
                    samples.append(UIDemoSample(observation.goal_text,observation.image,state,proposal,
                        after.image,effect,env.oracle_info()))
                if session is not None:
                    session.pending_proposals.pop(identity,None)
                    session.consume_action(result.action_state(),session.stamp(clock.value,source='screen'))
                observation=after
                success=effect.task_done
                if success or result.closed: break
    finally:
        terminal=executor.stop()
        apply_new()
        # Cancellation cleanup is not credited as task completion.
        stop_ok=not any(terminal.held) and not any(terminal.owned) and not terminal.pending
        if session is not None: session.reset()
    final=env.oracle_info()
    return ClosedLoopScorecard(success,false_clicks,env._distance(),sum(terminal.held),used,
        terminal.last_executed_seq,rejected,stop_ok,initial.describe_before,final.describe_after,frames,tuple(samples))
