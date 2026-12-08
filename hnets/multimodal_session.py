"""One-writer multimodal owner, with an explicit central event-position clock.

All differentiable teacher-forced events and streaming events use this same
dispatch. Native cache-free training is not silently changed to this clock.
Callers select grad/inference mode, and provide actual observation timestamps.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from threading import RLock
from uuid import uuid4
from typing import Callable,Dict,Optional,Sequence,TYPE_CHECKING
import math
import warnings
import torch
from torch import nn

from .model import HierarchicalHNetLM,HNetStage,RMSNorm,StreamingState,_stream_center,_rebase_rope
from .vision_hit import CentralPrefixAdapter,VisionPacket
from .action_hnet import ActionHNet,ActionHNetConfig
from .action_codec import ActionState
from .stream_accel import CenterGraphRunner,GraphCaptureError,GraphAllocationError
if TYPE_CHECKING:
    from .audio_hnet import AudioCentralAdapter,AudioPacket


MODALITIES = ('text', 'vision', 'action', 'audio')


class PlatonSlotFusion(nn.Module):
    """Modal-specific learned PAD/IDLE vectors for compressed Platon-space fusion.

    Shorter compressed modalities are right-padded with their own learned PAD vector
    (or filled with learned IDLE when explicitly marked idle) instead of zero vectors,
    then combined additively in the central Lv3 space.
    """
    def __init__(self, d_center: int = 1024, *, init_std: float = 0.02, aux_scale: float = 0.1):
        super().__init__()
        self.d_center = d_center
        self.modal_pad = nn.ParameterDict({m: nn.Parameter(torch.randn(d_center) * init_std) for m in MODALITIES})
        self.modal_idle = nn.ParameterDict({m: nn.Parameter(torch.randn(d_center) * init_std) for m in MODALITIES})
        self.modal_scale = nn.ParameterDict({
            m: nn.Parameter(torch.full((d_center,), 1.0 if m == 'text' else float(aux_scale)))
            for m in MODALITIES
        })
        self.norm = RMSNorm(d_center)

    def align_and_fuse(
        self,
        streams: Dict[str, Optional[torch.Tensor]],
        *,
        target_len: Optional[int] = None,
        idle_modalities: Sequence[str] = (),
    ) -> dict:
        unknown = (set(streams) | set(idle_modalities)) - set(MODALITIES)
        if unknown:
            raise ValueError(f'unknown modalities: {sorted(unknown)}')
        present = {m: t for m, t in streams.items() if t is not None}
        if not present:
            raise ValueError('at least one non-empty modal stream required')
        ref = next(iter(present.values()))
        if ref.ndim != 3 or ref.size(-1) != self.d_center:
            raise ValueError(f'expected [B, T, {self.d_center}] tensors')
        b, dev, dtype = ref.size(0), ref.device, ref.dtype
        max_len = max(t.size(1) for t in present.values())
        t_len = max_len if target_len is None else int(target_len)
        if t_len < max_len or t_len < 1:
            raise ValueError('target_len must be >= max stream length and >= 1')

        fused = torch.zeros(b, t_len, self.d_center, device=dev, dtype=dtype)
        presence = {}
        active_set = set(present) | set(idle_modalities)
        for m in MODALITIES:
            if m not in active_set:
                continue
            scale = self.modal_scale[m].to(device=dev, dtype=dtype)
            if m in present:
                x = present[m]
                if x.ndim != 3 or x.size(0) != b or x.size(-1) != self.d_center:
                    raise ValueError(f'modal {m} shape mismatch')
                cur = x.size(1)
                if cur < t_len:
                    pad = self.modal_pad[m].to(device=dev, dtype=dtype).view(1, 1, -1).expand(b, t_len - cur, -1)
                    aligned = torch.cat([x, pad], dim=1)
                else:
                    aligned = x
                mask = torch.zeros(b, t_len, device=dev, dtype=torch.bool)
                mask[:, :cur] = True
                presence[m] = mask
            else:
                aligned = self.modal_idle[m].to(device=dev, dtype=dtype).view(1, 1, -1).expand(b, t_len, -1)
                presence[m] = torch.zeros(b, t_len, device=dev, dtype=torch.bool)
            fused = fused + aligned * scale
        return {'tokens': self.norm(fused), 'presence': presence, 'length': t_len}


class SessionConflict(ValueError):
    pass


@dataclass(frozen=True)
class SashConfig:
    max_upper_episodes: int = 15
    max_upper_tokens: int = 256
    max_lower_tokens: int = 256
    checkpoint_on_thought: bool = True

    def __post_init__(self):
        if any(type(v) is not int or v<1 for v in (self.max_upper_episodes,self.max_upper_tokens,self.max_lower_tokens)):
            raise ValueError('positive integer SASH budgets required')
        if type(self.checkpoint_on_thought) is not bool:raise ValueError('checkpoint_on_thought must be bool')


def _clone_hybrid(value):
    """Clone without changing dtype or silently detaching training gradients."""
    if torch.is_tensor(value):return value.clone()
    if isinstance(value,dict):return {k:_clone_hybrid(v) for k,v in value.items()}
    if isinstance(value,tuple):return tuple(_clone_hybrid(v) for v in value)
    if isinstance(value,list):return [_clone_hybrid(v) for v in value]
    if isinstance(value,StreamingState):return StreamingState(_clone_hybrid(value.rows))
    return value


@dataclass(frozen=True)
class EventStamp:
    session_epoch: str
    event_seq: int
    base_revision: int
    available_at_ms: int
    source: str
    capture_ms: int = 0
    frame_seq: Optional[int] = None
    target_version: str = ''

    def __post_init__(self):
        if not self.session_epoch or not self.source or type(self.event_seq) is not int or type(self.base_revision) is not int or self.event_seq<1 or self.base_revision<0:
            raise ValueError('invalid event identity')
        if self.frame_seq is not None and (type(self.frame_seq) is not int or self.frame_seq<0):
            raise ValueError('frame_seq must be a nonnegative integer')
        if type(self.available_at_ms) is not int or type(self.capture_ms) is not int or not 0<=self.capture_ms<=self.available_at_ms:
            raise ValueError('capture/available_at must be causal integer milliseconds')


class MultimodalSession:
    """B=1 session; a central token advances event position by exactly ONE.

    Per-modal byte/frame positions are audit metadata only. central_cum_ratio is
    fixed for the episode and explicit. This is a mixed-modal adaptation policy,
    not a promise of unchanged old raw-byte Lattice times after image insertion.
    Public consume methods serialize and rollback local state on any failure.
    """
    def __init__(self,lm: HierarchicalHNetLM,*,vision_adapter: Optional[CentralPrefixAdapter]=None,
                 action_model: Optional[ActionHNet]=None,audio_adapter: Optional['AudioCentralAdapter']=None,
                 platon_fusion: Optional[PlatonSlotFusion]=None,enable_platon: bool=True,
                 central_cum_ratio: float=1.,max_center_tokens: int=2048,session_epoch: Optional[str]=None,
                 use_cuda_graph: Optional[bool]=None,max_graph_entries: int=32,rolling_window: bool=False,
                 sash_config: Optional[SashConfig]=None):
        if not math.isfinite(central_cum_ratio) or central_cum_ratio<=0 or type(max_center_tokens) is not int or max_center_tokens<1:
            raise ValueError('invalid central time policy/budget')
        if sash_config is not None:
            if not isinstance(sash_config,SashConfig):raise ValueError('SashConfig required')
            if rolling_window:raise ValueError('SASH and rolling_window are mutually exclusive')
            if sash_config.max_upper_tokens+sash_config.max_lower_tokens>max_center_tokens:
                raise ValueError('SASH budgets exceed central budget')
        self.sash_config=sash_config
        self.lm=lm
        center=lm.body
        self.depth=0
        while isinstance(center,HNetStage): self.depth+=1; center=center.inner
        self.center=center
        self.vision_adapter=vision_adapter or CentralPrefixAdapter(lm.cfg.center.dim)
        self.action_model=action_model or ActionHNet(ActionHNetConfig(d_center=lm.cfg.center.dim))
        self.audio_adapter=audio_adapter
        self.platon_fusion=(platon_fusion or PlatonSlotFusion(lm.cfg.center.dim)) if enable_platon else None
        self.central_cum_ratio=float(central_cum_ratio)
        self.max_center_tokens=max_center_tokens
        self.rolling_window=rolling_window
        # The measured real-time path uses the existing caller-owned runner.
        # Decide at dispatch: a session can also serve CPU/grad/training events.
        self._auto_cuda_graph=use_cuda_graph is None and rolling_window and sash_config is None
        self._max_graph_entries=max_graph_entries
        self.graph_runner=center.create_cuda_graph_runner(max_graph_entries=max_graph_entries,max_center_tokens=max_center_tokens if rolling_window else None) if use_cuda_graph else None
        self._lock=RLock(); self._active=False
        self._graph_process_failed=False
        self.reset(session_epoch=session_epoch)

    def reset(self,*,session_epoch: Optional[str]=None,base_revision: Optional[int]=None) -> None:
        """Atomic local episode reset; process-side holds need a separate STOP ack."""
        with self._lock:
            if self._active: raise SessionConflict('cannot reset inside an event')
            if self._graph_process_failed:raise GraphCaptureError('CUDA capture failed; session.reset() cannot repair it. Discard and restart this process.')
            if base_revision is not None and base_revision!=self.revision:
                raise SessionConflict('stale reset revision')
            self.clear_cuda_graphs()
            self._auto_graph_disabled=False;self._graph_capture_failures=0
            self._graph_capture_failure_reason=None;self._graph_budget_warned=False
            self.session_epoch=session_epoch or uuid4().hex
            self.revision=0; self.event_seq=0; self.last_available_at_ms=-1
            self.center_state=None; self.text_cache=None; self.last_hidden=None
            self.last_kind=None; self.session_mode='text'; self.raw_cursors={}
            self.observations={}; self.frames=set(); self.pending_proposals={}; self.tape=[]
            self.upper_episodes=();self.upper_tokens=0;self.lower_tokens=0;self.upper_checkpoint=None
            self.sawtooth_resets=0;self.upper_evictions=0;self.lower_evictions=0
            self._sash_promoting=False;self._sash_thought_tokens=0;self._sash_lower_event_tokens=0

    def clear_cuda_graphs(self):
        if self.graph_runner is not None: self.graph_runner.clear()
        for module in self.lm.modules():
            if isinstance(module,HNetStage):module.clear_cuda_graphs()

    def cuda_graph_stats(self) -> dict:
        """Diagnostic snapshot; counters/recovery policy are scoped to this epoch."""
        with self._lock:
            runner=self.graph_runner
            return dict(automatic=self._auto_cuda_graph,automatic_disabled=self._auto_graph_disabled,
                        process_restart_required=self._graph_process_failed,
                        capture_failures=self._graph_capture_failures,capture_failure_reason=self._graph_capture_failure_reason,
                        entries=0 if runner is None else len(runner.entries),max_entries=self._max_graph_entries,
                        replays=0 if runner is None else runner.replays,native_calls=0 if runner is None else runner.native_calls)

    def stamp(self,available_at_ms: int,*,source: str='host',capture_ms: int=0,
              frame_seq: Optional[int]=None,target_version: str='') -> EventStamp:
        with self._lock:
            return EventStamp(self.session_epoch,self.event_seq+1,self.revision,available_at_ms,source,capture_ms,frame_seq,target_version)

    def note_proposal(self,proposal_id: str,proposal: object) -> None:
        with self._lock:
            self.pending_proposals={**self.pending_proposals,proposal_id:proposal}

    def _event(self,stamp: EventStamp,kind: str,work: Callable[[],dict]) -> dict:
        with self._lock:
            if self._active: raise SessionConflict('reentrant public event')
            if self._graph_process_failed:raise GraphCaptureError('CUDA capture failed; discard and restart this process before another event.')
            if stamp.session_epoch!=self.session_epoch or stamp.base_revision!=self.revision or stamp.event_seq!=self.event_seq+1:
                raise SessionConflict('stale epoch/revision/event sequence')
            if stamp.available_at_ms<self.last_available_at_ms:
                raise SessionConflict('available_at moved backwards')
            names=('center_state','text_cache','last_hidden','last_kind','session_mode','raw_cursors','observations','frames','pending_proposals','tape')
            before={name:getattr(self,name) for name in names}
            sash_names=('upper_episodes','upper_tokens','lower_tokens','upper_checkpoint','sawtooth_resets',
                        'upper_evictions','lower_evictions','_sash_promoting','_sash_thought_tokens','_sash_lower_event_tokens')
            if self.sash_config is not None:before.update({name:getattr(self,name) for name in sash_names})
            if self.sash_config is not None:self._sash_lower_event_tokens=0
            self._active=True
            try:
                result=work()
                self._mount_leaf()
                record=dict(asdict(stamp),kind=kind,center_count=0 if self.center_state is None else self.center_state['count'])
                self.tape=self.tape+[record]
                if self.rolling_window or self.sash_config is not None: self.tape=self.tape[-self.max_center_tokens:]
            except Exception as error:
                if isinstance(error,GraphCaptureError) and not isinstance(error,GraphAllocationError):self._graph_process_failed=True
                # Native streaming returns fresh tensors/dicts; restoring references
                # also restores the outer cache after a mid-event budget failure.
                for name,value in before.items(): setattr(self,name,value)
                if self.sash_config is not None:self.clear_cuda_graphs()
                raise
            finally:
                self._active=False
            self.revision+=1; self.event_seq=stamp.event_seq
            self.last_available_at_ms=stamp.available_at_ms
            result['revision']=self.revision
            return result

    def step_unified_tokens(self,tokens,stamp,readout):
        """New fixed32-slot Vision plus gated1/3-slot context event.

        The existing event owner covers central append AND all readouts, so a
        failed readout cannot commit a partial central event.
        """
        if tokens.ndim!=3 or tokens.shape[0]!=1 or tokens.shape[1] not in (33,35) or tokens.shape[2]!=self.lm.cfg.center.dim:raise ValueError('unified event requires32 Vision plus1/3 mix slots')
        def work():
            hidden=self._append(tokens,'unified',{'has_vision':True,'has_action':True})
            return readout(hidden)
        return self._event(stamp,'unified',work)

    def step_unified_outer(self,memory,stamp,readout):
        """Owned fresh-outer event; cached central context, no central append."""
        if memory.ndim!=3 or memory.shape[0]!=1 or memory.shape[1] not in (33,35) or memory.shape[2]!=self.lm.cfg.center.dim:raise ValueError('cached unified context required')
        return self._event(stamp,'unified_outer',lambda:readout(memory))

    def _mount_leaf(self):
        if self.text_cache is None or self.text_cache.rows[0] is None: return
        def mount(old,depth):
            if depth==0: return self.center_state
            row=dict(old or {})
            row['inner']=mount(row.get('inner'),depth-1)
            return row
        row=dict(self.text_cache.rows[0])
        row['body']=mount(row['body'],self.depth)
        self.text_cache=StreamingState((row,))

    def _append(self,tokens: torch.Tensor,kind: str,metadata: Optional[dict]=None) -> torch.Tensor:
        if not self._active: raise SessionConflict('central dispatch outside owned event')
        if tokens.ndim!=3 or tokens.size(0)!=1 or tokens.size(-1)!=self.lm.cfg.center.dim:
            raise ValueError('central event requires [1,N,Dcenter]')
        n=tokens.size(1)
        if self.sash_config is not None and n:
            if self._sash_promoting:
                if self._sash_thought_tokens+n>self.sash_config.max_upper_tokens:
                    raise SessionConflict('single thought exceeds Upper Sash budget')
                self._sash_thought_tokens+=n;self.upper_tokens+=n
            else:
                if self._sash_lower_event_tokens+n>self.sash_config.max_lower_tokens:
                    raise SessionConflict('single event exceeds Lower Sash budget')
                self._sash_lower_event_tokens+=n
                drop=max(0,self.lower_tokens+n-self.sash_config.max_lower_tokens)
                if drop:
                    self._retain_sash(((0,self.upper_tokens),(self.upper_tokens+drop,self.upper_tokens+self.lower_tokens)))
                    self.lower_tokens-=drop;self.lower_evictions+=drop
                self.lower_tokens+=n
        old=dict(self.center_state or {})
        count=old.get('count',0);total=old.get('total_count',count)
        if not self.rolling_window and not self._sash_promoting and count+n>self.max_center_tokens: raise SessionConflict('central episode token budget exceeded')
        if self.rolling_window:
            if n>self.max_center_tokens: raise SessionConflict('single event exceeds center budget')
            drop=max(0,count+n-self.max_center_tokens)
            if drop:
                blocks=[]
                for block in old.get('blocks',()):
                    block=dict(block);mix=dict(block['mix'])
                    if 'k' in mix:
                        key=mix['k'][:,:,drop:]
                        mix['k']=_rebase_rope(key,-drop)
                        mix['v']=mix['v'][:,:,drop:].clone();mix['rope_offset']=key.size(2)
                        if not key.size(2):mix.pop('pending_v',None)
                    block['mix']=mix;blocks.append(block)
                old['blocks']=tuple(blocks);old['count']=count-drop
        if n==0: return tokens
        pos=torch.arange(total,total+n,device=tokens.device,dtype=torch.long).unsqueeze(0)
        runner=self.graph_runner
        if self._auto_cuda_graph:
            if not self._auto_graph_disabled and tokens.is_cuda and not self.center.training and not torch.is_grad_enabled():
                if runner is None:
                    runner=self.center.create_cuda_graph_runner(max_graph_entries=self._max_graph_entries,max_center_tokens=self.max_center_tokens)
                    self.graph_runner=runner
            else:runner=None
        try:
            y,core=_stream_center(self.center,tokens,old,pos,self.central_cum_ratio,graph_runner=runner)
        except GraphCaptureError as error:
            self._graph_capture_failures+=1
            self._graph_capture_failure_reason=str(error)
            fatal=not isinstance(error,GraphAllocationError)
            if fatal:self._graph_process_failed=True
            if not self._auto_cuda_graph or runner is None:raise
            self._auto_graph_disabled=True
            self.clear_cuda_graphs()
            if fatal:raise
            warnings.warn(f'Automatic CUDA graphs disabled until session.reset(): {error}',RuntimeWarning,stacklevel=2)
            # Streaming math is functional; retry from the untouched event state.
            y,core=_stream_center(self.center,tokens,old,pos,self.central_cum_ratio)
        if isinstance(runner,CenterGraphRunner) and runner.native_calls and not self._graph_budget_warned:
            self._graph_budget_warned=True
            warnings.warn('CUDA graph cache budget reached; unseen shapes use native execution. Inspect session.cuda_graph_stats().',RuntimeWarning,stacklevel=2)
        self.center_state={**old,**core,**(metadata or {})}
        if self.rolling_window or self.sash_config is not None: self.center_state['total_count']=total+n
        self.last_hidden=y[:,-1:]; self.last_kind=kind
        return y

    def _retain_sash(self,ranges):
        """Functional KV selection; preserve recurrent state, rebase retained keys."""
        old=dict(self.center_state or {});count=old.get('count',0)
        ranges=tuple((a,b) for a,b in ranges if b>a)
        kept=sum(b-a for a,b in ranges);blocks=[]
        checkpoint=(self.upper_checkpoint or {}).get('center_state') or {}
        for i,block in enumerate(old.get('blocks',())):
            block=dict(block);mix=dict(block['mix'])
            if 'k' in mix:
                key=mix['k'];indices=torch.cat([torch.arange(a,b,device=key.device) for a,b in ranges]) if ranges else torch.empty(0,device=key.device,dtype=torch.long)
                selected=key.index_select(2,indices)
                shifts=torch.arange(kept,device=key.device)-indices
                mix['k']=_rebase_rope(selected,shifts)
                had_pending='pending_v' in mix
                last_survives=bool(ranges and ranges[-1][1]==count)
                v_count=kept-(1 if had_pending and kept else 0)
                v_indices=indices[:v_count] if had_pending else indices
                mix['v']=mix['v'].index_select(2,v_indices).clone()
                mix['rope_offset']=kept
                if not kept:mix.pop('pending_v',None)
                elif had_pending and not last_survives:
                    boundary=checkpoint.get('blocks',())[i]['mix']
                    # Native V-blend finalizes last Upper V using first Lower V.
                    # Re-open exactly the saved raw Upper value after removing Lower.
                    mix['pending_v']=boundary['pending_v'].clone()
            block['mix']=mix;blocks.append(block)
        old['blocks']=tuple(blocks);old['count']=kept
        self.center_state=old;self.clear_cuda_graphs()

    def _evict_upper(self):
        if not self.upper_episodes:raise SessionConflict('single thought exceeds Upper Sash budget')
        drop=self.upper_episodes[0]['tokens']
        count=(self.center_state or {}).get('count',0)
        self._retain_sash(((drop,count),))
        self.upper_episodes=self.upper_episodes[1:];self.upper_tokens-=drop;self.upper_evictions+=1

    def commit_thought(self,*,text_ids: Optional[torch.Tensor]=None,tokens: Optional[torch.Tensor]=None,
                       stamp: EventStamp,summary_tag: str='') -> dict:
        """Promote an explicit summary, clearing Lower and checkpointing Upper.

        Text uses native byte encoders/routers. The budget counts emitted central
        tokens, not bytes. This never generates a summary or invokes a model API.
        """
        if (text_ids is None)==(tokens is None):raise ValueError('provide exactly one of text_ids/tokens')
        if self.sash_config is None:raise SessionConflict('commit_thought requires SASH')
        if not isinstance(summary_tag,str):raise ValueError('summary_tag must be text')
        if text_ids is not None and (text_ids.ndim!=2 or text_ids.size(0)!=1 or text_ids.size(1)==0):
            raise ValueError('nonempty [1,L] text required')
        def work():
            total=(self.center_state or {}).get('total_count',(self.center_state or {}).get('count',0))
            if self.sash_config.checkpoint_on_thought and self.upper_checkpoint is not None:
                self.center_state=_clone_hybrid(self.upper_checkpoint['center_state'])
                self.text_cache=_clone_hybrid(self.upper_checkpoint['text_cache'])
                self.center_state['total_count']=total
                self.clear_cuda_graphs()
            else:self._retain_sash(((0,self.upper_tokens),))
            self.lower_tokens=0;self.sawtooth_resets+=1;self._sash_promoting=True;self._sash_thought_tokens=0
            if text_ids is not None:
                out=self.lm.prefill(text_ids,self.text_cache,central_hook=self._text_hook)
                self.text_cache=out['cache'];result=dict(out)
            else:result={'hidden':self._append(tokens,'thought')}
            if not self._sash_thought_tokens:raise SessionConflict('thought emitted no central tokens')
            self.upper_episodes=self.upper_episodes+(dict(tokens=self._sash_thought_tokens,summary_tag=summary_tag),)
            while (len(self.upper_episodes)>self.sash_config.max_upper_episodes or
                   self.upper_tokens>self.sash_config.max_upper_tokens):self._evict_upper()
            self._sash_promoting=False
            self.last_kind='thought'
            self._mount_leaf()
            self.upper_checkpoint=_clone_hybrid(dict(center_state=self.center_state,text_cache=self.text_cache))
            result['sash']=self.sash_stats()
            return result
        return self._event(stamp,'thought',work)

    def sash_stats(self) -> dict:
        with self._lock:
            return dict(enabled=self.sash_config is not None,upper_episodes=len(self.upper_episodes),
                        upper_tokens=self.upper_tokens,lower_tokens=self.lower_tokens,
                        total_tokens=self.upper_tokens+self.lower_tokens,sawtooth_resets=self.sawtooth_resets,
                        upper_evictions=self.upper_evictions,lower_evictions=self.lower_evictions)

    def _text_hook(self,center,x,unused_leaf,raw_pos,unused_ratio):
        if center is not self.center: raise SessionConflict('different central module in native text path')
        raw=torch.as_tensor(raw_pos,device=x.device).reshape(1,-1)
        self.raw_cursors={**self.raw_cursors,'text':dict(positions=raw[0].tolist())}
        has_vision=bool((self.center_state or {}).get('has_vision',False))
        text=self.vision_adapter.adapt_text(x) if has_vision else x
        metadata={'last_raw_text_byte_pos':int(raw[0,-1])}
        out=self._append(text,'text',metadata)
        return out,self.center_state

    def consume_text(self,input_ids: torch.Tensor,stamp: EventStamp,*,
                     target_ids: Optional[torch.Tensor]=None,boundary_replay: Optional[dict]=None) -> dict:
        if input_ids.ndim!=2 or input_ids.size(0)!=1 or input_ids.size(1)==0:
            raise ValueError('nonempty [1,L] text required')
        def work():
            out=self.lm.prefill(input_ids,self.text_cache,target_ids=target_ids,
                boundary_replay=boundary_replay,central_hook=self._text_hook,
                use_outer_cuda_graph=None if self._auto_cuda_graph or self.graph_runner is not None else False)
            self.text_cache=out['cache']
            return dict(out)
        return self._event(stamp,'text',work)

    def consume_vision(self,packet: VisionPacket,stamp: EventStamp) -> dict:
        if packet.tokens.size(0)!=1: raise ValueError('vision batch must be 1')
        def work():
            key=(stamp.source,stamp.frame_seq,stamp.target_version)
            if stamp.frame_seq is not None and key in self.frames:
                return {'skipped':True,'reason':'duplicate frame'}
            idx=packet.valid[0].nonzero(as_tuple=True)[0]
            if not idx.numel(): return {'skipped':True,'reason':'empty vision'}
            out=self._append(self.vision_adapter.project_vision(packet)[:,idx],'vision',{'has_vision':True})
            self.session_mode='multimodal'
            self.observations={**self.observations,'vision':dict(frame_id=packet.frame_id,frame_seq=stamp.frame_seq,target_version=stamp.target_version,source=stamp.source,available_at_ms=stamp.available_at_ms,capture_ms=stamp.capture_ms)}
            if stamp.frame_seq is not None: self.frames=self.frames|{key}
            return {'hidden':out,'skipped':False}
        return self._event(stamp,'vision',work)

    def consume_action(self,state: ActionState,stamp: EventStamp) -> dict:
        def work():
            token=self.action_model.state_encoder([state])
            out=self._append(self.action_model.central_adapter.project(token),'action',{'has_action':True})
            self.raw_cursors={**self.raw_cursors,'action':dict(cursor_kind=state.cursor_kind,cursor_uv=state.cursor_uv)}
            self.session_mode='multimodal'
            return {'hidden':out,'skipped':False}
        return self._event(stamp,'action',work)

    def consume_audio(self,packet: 'AudioPacket',stamp: EventStamp) -> dict:
        if self.audio_adapter is None: raise SessionConflict('audio adapter is opt-in')
        if packet.tokens.size(0)!=1: raise ValueError('audio batch must be 1')
        def work():
            idx=packet.valid[0].nonzero(as_tuple=True)[0]
            if not idx.numel(): return {'skipped':True,'reason':'empty audio'}
            out=self._append(self.audio_adapter.project_audio(packet)[:,idx],'audio',{'has_audio':True})
            raw=dict(positions=packet.frame_positions[0,idx].tolist(),frame_ms=packet.frame_ms,
                     source=packet.source_id,utterance_id=packet.utterance_id,status=packet.status)
            self.raw_cursors={**self.raw_cursors,'audio':raw}
            self.session_mode='multimodal'
            return {'hidden':out,'skipped':False}
        return self._event(stamp,'audio',work)

    def consume_aligned_slot(
        self,
        streams: Dict[str, Optional[torch.Tensor]],
        stamp: EventStamp,
        *,
        target_len: Optional[int] = None,
        idle_modalities: Sequence[str] = (),
    ) -> dict:
        """Align compressed modal streams with learned per-modal PAD/IDLE vectors and append."""
        if self.platon_fusion is None:raise SessionConflict('aligned fusion is disabled for this session')
        def work():
            fused = self.platon_fusion.align_and_fuse(streams, target_len=target_len, idle_modalities=idle_modalities)
            if fused['tokens'].size(0) != 1:
                raise ValueError('session batch must be 1')
            meta = {f'has_{m}': True for m, t in streams.items() if t is not None and m != 'text'}
            out = self._append(fused['tokens'], 'aligned_slot', meta)
            if meta or idle_modalities:
                self.session_mode = 'multimodal'
            return {'hidden': out, 'presence': fused['presence'], 'length': fused['length'], 'skipped': False}
        return self._event(stamp, 'aligned_slot', work)

    def step_parallel(self,packet: VisionPacket,state: ActionState,stamp: EventStamp,*,
                      commit_prefix: Optional[int]=None,action_targets: Optional[dict]=None,
                      valid_steps: Optional[torch.Tensor]=None,decode_action: bool=True,
                      action_state_bias: Optional[torch.Tensor]=None,generate_talk: bool=False,
                      action_motion=None,
                      talk_prompt_ids: Optional[torch.Tensor]=None,talk_target_ids: Optional[torch.Tensor]=None,
                      max_talk_bytes: int=8) -> dict:
        """One owned center event; S16 reads the complete vision+state hidden tape."""
        if not self.action_model.cfg.parallel_decoder:raise ValueError('parallel tick requires S16 action decoder')
        if packet.tokens.ndim!=3 or packet.tokens.size(0)!=1:raise ValueError('vision batch must be1')
        if action_targets is not None and not decode_action:raise ValueError('action targets require action readout')
        if action_state_bias is not None and (action_state_bias.shape!=(1,1,self.lm.cfg.center.dim) or not action_state_bias.dtype.is_floating_point or action_state_bias.device!=packet.tokens.device):raise ValueError('action-state bias must be floating[1,1,Dcenter] on packet device')
        if type(generate_talk) is not bool:raise ValueError('generate_talk must be bool')
        if (generate_talk or talk_target_ids is not None) and talk_prompt_ids is None:raise ValueError('talk requires explicit prompt IDs')
        if generate_talk and talk_target_ids is not None:raise ValueError('choose talk generation or teacher forcing')
        def work():
            ordered=self.vision_adapter._prepare_packet(packet)
            idx=ordered.valid[0].nonzero(as_tuple=True)[0]
            if not idx.numel():raise ValueError('parallel tick requires valid vision slots')
            vision=self.vision_adapter.project_vision(ordered)[:,idx]
            action=self.action_model.central_adapter.project(self.action_model.state_encoder([state]))
            if action_state_bias is not None:action=action+action_state_bias.to(action.dtype)
            hidden=self._append(torch.cat((vision,action),dim=1),'parallel',{'has_vision':True,'has_action':True})
            self.session_mode='multimodal'
            self.observations={**self.observations,'vision':dict(frame_id=packet.frame_id,frame_seq=stamp.frame_seq,target_version=stamp.target_version,source=stamp.source,available_at_ms=stamp.available_at_ms,capture_ms=stamp.capture_ms)}
            self.raw_cursors={**self.raw_cursors,'action':dict(cursor_kind=state.cursor_kind,cursor_uv=state.cursor_uv)}
            result={'hidden':hidden}
            if decode_action:
                metadata=dict(chunk_id=f'{stamp.session_epoch}:{stamp.event_seq}:action')
                if action_motion is not None:metadata['motion']=action_motion
                result['action']=self.action_model.compute_action_losses(hidden,[state],action_targets,valid_steps=valid_steps) if action_targets is not None else self.action_model.generate_action_chunk(hidden,[state],commit_prefix=commit_prefix,valid_steps=valid_steps,bindings=[metadata],use_cuda_graph=None if self._auto_cuda_graph or self.graph_runner is not None else False)
            if generate_talk or talk_target_ids is not None:
                result['talk']=self.lm.readout_shared_text(hidden,talk_prompt_ids,target_ids=talk_target_ids,max_new_tokens=max_talk_bytes if generate_talk else 0,text_adapter=self.vision_adapter.adapt_text,use_cuda_graph=None if self._auto_cuda_graph or self.graph_runner is not None else False)
            return result
        return self._event(stamp,'parallel',work)

    def action_readout(self) -> torch.Tensor:
        """Exact hand readout: central hidden AFTER latest action-state ingest.

        Reading never inserts PAD/IDLE. Input presence is explicit via consume_action
        with ActionState(kind=...). There is no automatic asynchronous PAD event.
        """
        with self._lock:
            if self.last_kind!='action' or self.last_hidden is None:
                raise SessionConflict('action readout requires latest action-state event')
            return self.last_hidden
