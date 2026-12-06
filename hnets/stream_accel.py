"""Explicit, caller-owned CUDA graph cache for native central streaming math."""
import weakref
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
