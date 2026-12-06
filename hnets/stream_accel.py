"""Explicit, caller-owned CUDA graph cache for native central streaming math."""
import weakref
import warnings
from threading import RLock
import torch


class GraphCaptureError(RuntimeError):
    """CUDA graph setup/capture failed; native calls/replays are excluded."""


class GraphAllocationError(GraphCaptureError):
    """Graph-owned allocation failed before capture began; native retry is safe."""

def _tree(value,fn):
    if torch.is_tensor(value):return fn(value)
    if isinstance(value,dict):return {k:_tree(v,fn) for k,v in value.items()}
    if isinstance(value,tuple):return tuple(_tree(v,fn) for v in value)
    return value

def _signature(value):
    if torch.is_tensor(value):return (tuple(value.shape),value.dtype,value.device)
    if isinstance(value,dict):return tuple((k,_signature(v)) for k,v in value.items())
    if isinstance(value,tuple):return tuple(_signature(v) for v in value)
    return value

class _CapturedCall:
    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self,fn,args,stream):
        try:
            self.args=_tree(args,lambda v:v.detach().clone())
        except torch.cuda.OutOfMemoryError as error:
            raise GraphAllocationError(f'CUDA graph allocation failed before capture: {error}') from error
        try:self.graph=torch.cuda.CUDAGraph()
        except torch.cuda.OutOfMemoryError as error:
            raise GraphAllocationError(f'CUDA graph allocation failed before capture: {error}') from error
        amp=torch.is_autocast_enabled('cuda');dtype=torch.get_autocast_dtype('cuda')
        def call():
            with torch.autocast('cuda',enabled=amp,dtype=dtype,cache_enabled=False):return fn(*self.args)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):call()
        torch.cuda.current_stream().wait_stream(stream)
        # Warmup above is native execution: its errors must propagate unchanged.
        # Only this capture boundary is eligible for automatic session recovery.
        try:
            # PyTorch graph.__exit__ can raise in capture_end before restoring
            # its stream. Always restore the caller stream before native retry.
            with torch.cuda.stream(torch.cuda.current_stream()):
                with torch.cuda.graph(self.graph,stream=stream):self.output=call()
        except RuntimeError as error:
            raise GraphCaptureError(f'CUDA graph capture failed; discard and restart this process before further CUDA work: {error}') from error
    def __call__(self,args):
        def copy(dst,src):
            if torch.is_tensor(src):dst.copy_(src)
            elif isinstance(src,dict):
                for k,v in src.items():copy(dst[k],v)
            elif isinstance(src,tuple):
                for a,b in zip(dst,src):copy(a,b)
        copy(self.args,args);self.graph.replay()
        return _tree(self.output,lambda v:v.clone())

class CenterGraphRunner:
    """One writer per runner; recurrent state remains caller-owned and functional.

    Reuse explicitly across calls. Clear before replacing parameter storage;
    center._apply and session.reset invalidate registered graph caches.
    max_center_tokens enables attention graphs at a full rolling-window shape.
    """
    def __init__(self,center,*,max_graph_entries=32,max_center_tokens=None):
        if type(max_graph_entries) is not int or max_graph_entries<1:raise ValueError('positive graph cache budget required')
        if max_center_tokens is not None and (type(max_center_tokens) is not int or max_center_tokens<1):raise ValueError('positive center window required')
        self.center=weakref.ref(center);self.max_graph_entries=max_graph_entries;self.max_center_tokens=max_center_tokens
        self.entries={};self.replays=0;self.native_calls=0
        if not hasattr(center,'_cuda_graph_runners'):center._cuda_graph_runners=weakref.WeakSet()
        if not hasattr(center,'_cuda_graph_capture_lock'):
            center._cuda_graph_capture_lock=RLock();center._cuda_graph_capture_stream=None
        center._cuda_graph_runners.add(self)
    def clear(self):self.entries.clear();self.replays=0;self.native_calls=0
    def validate(self,center,x):
        if center is not self.center():raise ValueError('runner belongs to a different central module')
        if not x.is_cuda or center.training or torch.is_grad_enabled():raise RuntimeError('CUDA graphs require CUDA + eval + no_grad')
    def run(self,key,fn,args):
        signature=(key,_signature(args),torch.is_autocast_enabled('cuda'),torch.get_autocast_dtype('cuda'))
        if signature not in self.entries:
            if len(self.entries)>=self.max_graph_entries:
                self.native_calls+=1;return fn(*args)
            owner=self.center()
            # Reuse one side stream per center. A new stream per graph leaves
            # a separate persistent cuBLAS workspace per stream in PyTorch.
            with owner._cuda_graph_capture_lock:
                if owner._cuda_graph_capture_stream is None:
                    try:owner._cuda_graph_capture_stream=torch.cuda.Stream(device=next(owner.parameters()).device)
                    except torch.cuda.OutOfMemoryError as error:
                        raise GraphAllocationError(f'CUDA graph stream allocation failed before capture: {error}') from error
                self.entries[signature]=_CapturedCall(fn,args,owner._cuda_graph_capture_stream)
        self.replays+=1;return self.entries[signature](args)
    def __call__(self,center,x,state,byte_pos,cum_ratio):
        from .model import _stream_center
        return _stream_center(center,x,state,byte_pos,cum_ratio,graph_runner=self)


class StreamingGraphMixin:
    """Module-owned streaming dispatch using the same bounded capture runner."""
    def _check_stream_graph(self):
        if getattr(self,'_stream_graph_fatal',False):
            raise GraphCaptureError('CUDA capture failed; discard and restart this process.')

    def _run_stream_graph(self,key,fn,args,use_cuda_graph=None):
        self._check_stream_graph()
        eligible=args[0].is_cuda and not self.training and not torch.is_grad_enabled()
        if use_cuda_graph is False or (use_cuda_graph is None and not eligible):return fn(*args)
        if not eligible:raise RuntimeError('CUDA graphs require CUDA + eval + no_grad')
        if getattr(self,'_stream_graph_disabled',False):
            if use_cuda_graph is True:raise RuntimeError('Streaming CUDA graphs are disabled after allocation failure; clear_cuda_graphs() before explicit capture.')
            return fn(*args)
        runner=getattr(self,'_stream_graph_runner',None)
        if runner is None:
            runner=CenterGraphRunner(self,max_graph_entries=32)
            self._stream_graph_runner=runner
        try:result=runner.run(key,fn,args)
        except GraphCaptureError as error:
            self._stream_graph_failures=getattr(self,'_stream_graph_failures',0)+1
            self._stream_graph_reason=str(error)
            if not isinstance(error,GraphAllocationError):
                self._stream_graph_fatal=True;raise
            if use_cuda_graph is True:raise
            self._stream_graph_disabled=True;runner.clear()
            warnings.warn(f'Automatic streaming CUDA graphs disabled after allocation failure: {error}',RuntimeWarning,stacklevel=2)
            return fn(*args)
        if runner.native_calls and not getattr(self,'_stream_graph_budget_warned',False):
            self._stream_graph_budget_warned=True
            warnings.warn('Streaming CUDA graph cache budget reached; unseen signatures use native execution. Inspect cuda_graph_stats().',RuntimeWarning,stacklevel=2)
        return result

    def cuda_graph_stats(self):
        runner=getattr(self,'_stream_graph_runner',None)
        return dict(entries=0 if runner is None else len(runner.entries),max_entries=32 if runner is None else runner.max_graph_entries,
                    replays=0 if runner is None else runner.replays,native_calls=0 if runner is None else runner.native_calls,
                    automatic_disabled=getattr(self,'_stream_graph_disabled',False),
                    process_restart_required=getattr(self,'_stream_graph_fatal',False),
                    capture_failures=getattr(self,'_stream_graph_failures',0),capture_failure_reason=getattr(self,'_stream_graph_reason',None))

    def clear_cuda_graphs(self):
        if getattr(self,'_stream_graph_fatal',False):raise GraphCaptureError('CUDA capture failed; discard and restart this process.')
        for runner in tuple(getattr(self,'_cuda_graph_runners',())):runner.clear()
        self._stream_graph_disabled=False;self._stream_graph_failures=0
        self._stream_graph_reason=None;self._stream_graph_budget_warned=False

    def _apply(self,fn,recurse=True):
        self.clear_cuda_graphs()
        result=super()._apply(fn,recurse=recurse)
        stream=getattr(self,'_cuda_graph_capture_stream',None)
        if stream is not None and stream.device!=next(self.parameters()).device:self._cuda_graph_capture_stream=None
        return result

    def __getstate__(self):
        state=super().__getstate__()
        for key in tuple(state):
            if key.startswith('_stream_graph_') or key in ('_cuda_graph_runners','_cuda_graph_capture_lock','_cuda_graph_capture_stream'):state.pop(key)
        return state
