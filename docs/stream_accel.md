# Native streaming acceleration

Rolling `MultimodalSession` events automatically use the existing CUDA graph
runner when the center is in eval, inputs are CUDA, and gradients are disabled.
The runner is created lazily on the first eligible event. CPU, training,
grad-enabled, non-rolling and SASH sessions retain native dispatch by default.
Set `use_cuda_graph=False` to select native execution for a rolling session;
`use_cuda_graph=True` explicitly requests capture and retains its strict guards.
Rolling sessions also select outer text GDN stack capture. Parallel action
generation and full-frame vision streaming select capture on their own owners.
Audio encoding, cache-free model training and OS execution keep native behavior.

## Full-modal streaming

```python
lm.eval(); vision.eval(); action.eval()
session = MultimodalSession(lm, vision_adapter=adapter, action_model=action,
                            rolling_window=True, max_center_tokens=256)
with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
    packet, vision_state = vision.encode_stream_step(frame, vision_state)
    # Consume vision/action/text using their original session stamps.
    proposal = action.generate_action_chunk(hidden, states, commit_prefix=4)
```

`VisionHiTEncoder.encode_stream_step(..., use_cuda_graph=None)` captures the
fixed full-frame tensor path, including dynamic slot carry. Full-frame delta
skip keeps its early reuse result; changed-window compaction stays native.
`ActionHNet.generate_action_chunk(..., use_cuda_graph=None)` captures the
parallel decoder and state encoder after tensorizing current ActionState values.
Changing held/owned/ready/cursor/history values updates graph inputs without a
new signature. Its CPU codec/chunk construction remains outside capture and
uses one batched output transfer. Central masks and the serial action decoder
remain native. Plain `ActionHNet.forward` defaults to native; it accepts the same
keyword for explicit inference use. Generation already has its original
`no_grad` contract.

These are independent owners. To select native execution throughout, pass
`use_cuda_graph=False` to the session, vision stream step, and action generation.
The session flag selects center and outer text dispatch; it does not control
separately invoked vision/action objects. Outside a rolling session, bulk LM
`prefill(..., use_outer_cuda_graph=None)` can opt into eligible outer stack
capture; its default is native. Routing, byte metadata, selected-token dispatch,
dechunk clocks and central event boundaries remain outside those stack graphs.

Action, vision and each outer stage reuse `CenterGraphRunner` with at most32
entries per owner. Inspect `action.cuda_graph_stats()`,
`vision.cuda_graph_stats()`, or each `HNetStage.cuda_graph_stats()`; `native_calls`
counts capacity fallback for unseen signatures. A capacity fallback warns once.
`clear_cuda_graphs()` clears an owner's cache and permits retry after safe
pre-capture allocation failure; device/dtype `_apply` also invalidates caches.
Session reset clears center/outer caches and stream states; the externally owned
vision state is reset by passing `None`. Pure action/vision graphs accept fresh
state tensors and do not retain caller-owned recurrent buffers. Runtime caches,
locks and streams are omitted by module copying/serialization; persist model
`state_dict`, whose names/shapes/dtypes are unchanged. Nonpersistent index
buffers keep GPU list indexing outside capture without adding checkpoint keys.

All owners share the established failure boundary: automatic pre-capture
graph-owned allocation failure warns, records diagnostics, disables automatic
capture and retries native math. Explicit `True` raises; if a safe allocation
failure already disabled an owner, clear it before explicitly requesting capture.
Native warmup/native retry/replay errors propagate. Actual capture failure sets
a fatal owner flag and requires discarding/restarting the process; clearing or
resetting does not heal it. Automatic dispatch stays native on CPU, in training
and when gradients are enabled; explicit False selects native execution.
Maintain the single-owner, serialized capture, stable memory and
prewarmed signature conditions below; use native from startup otherwise.

The RTX2060 150M fixed32-slot +1-action +4-byte protocol measured steady mean
VBA147.07->64.51ms and talk-inclusive296.32->107.45ms in one frozen ABBA, with
peak1084.41MB. Candidate cold maxima were2.65-3.36s VBA and4.35-5.27s with talk;
prewarm before arming a real-time loop. These results cover that fixed workload,
not arbitrary resolutions, routing shapes, application accuracy or cold5Hz.

## Text

```python
lm = lm.cuda().eval()
runner = lm.create_cuda_graph_runner(max_graph_entries=32)
with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
    out = lm.prefill(ids, use_cuda_graph=True, graph_runner=runner)
    out = lm.step(next_byte, out['cache'],
                  use_cuda_graph=True, graph_runner=runner)
```

`forward_stream`, `prefill`, `step`, and cached `generate` share this native leaf.
`generate(..., use_cache=True, use_cuda_graph=True, graph_runner=runner)` requires
an already-eval model. The runner is caller-owned, single-writer, and bound to
one central module. A different model, CPU, training, or grad-enabled execution
is refused. Switching between `inference_mode` and `no_grad` is supported.

## Modal append and mixed sessions

The following methods accept the explicit `graph_runner=runner` hook:

- `CentralPrefixAdapter.append_vision_to_center`
- `CentralPrefixAdapter.append_text_to_center`
- `AudioCentralAdapter.append_audio_to_center`
- `ActionCentralAdapter.append_action_to_center`

Their clocks, packet metadata, and return structures are unchanged. Full
cache-free modal training/Flow callbacks keep the original path.

```python
session = MultimodalSession(
    lm, vision_adapter=vision_adapter, action_model=action_model,
    audio_adapter=audio_adapter, platon_fusion=platon_fusion,
    max_graph_entries=32,  # automatic CUDA eval/no_grad capture for rolling mode
    rolling_window=True, max_center_tokens=256,
)
```

Supply **all** adapters/fusion on the model's device. `MultimodalSession` is not
an `nn.Module`; its legacy default components are not moved implicitly.
All consume methods, including raw text and aligned slots, use one session
runner. Execute events under `no_grad`/`inference_mode`, with the center in eval.
An automatically selected runner is bypassed during later training/grad events.
Explicit `True` continues to reject such events. Use explicit `True` for an
eligible non-rolling/SASH session when its workload benefits from capture;
those paths have no automatic performance claim.

Inspect `session.cuda_graph_stats()` for the current epoch: entry/cap counts,
replays, `native_calls`, and automatic capture failure count/reason/disabled
status. `native_calls` counts **capacity fallbacks for unseen signatures**; it
does not count every native dispatch (CPU, gradients, growing attention, etc.).
The32-entry default remains bounded; the first capacity fallback warns once per
epoch. Cached shapes still replay, while unseen shapes execute the same native
math. Variable text router lengths, vision valid counts, and audio lengths can
cause repeated cold captures and eventually capacity fallback. The measured
5Hz result covers the fixed32-vision-slot +1-action-token mix, not arbitrary
variable shapes. Increasing the cap or adding eviction needs separate evidence.

Automatic mode recovers only graph-owned allocation failures **before capture
begins**: it clears captured entries, records the reason, warns once, disables
capture for the rest of that epoch, and reruns native math from the unchanged
event input/state. For this safe allocation class, `session.reset()` clears
diagnostics and permits capture again; `clear_cuda_graphs()` alone does not.
Native warmup, native fallback and replay errors propagate. Explicit
`use_cuda_graph=True` raises allocation/capture errors instead of recovering.

A failure during capture setup/body/end is fatal to this CUDA process: it raises
with discard/restart guidance, preserves event rollback, records
`process_restart_required=True`, and blocks further session events and reset.
Session reset does not heal an invalidated CUDA allocator/RNG/capture state;
there is no automatic process restart or native-recovery claim for that case.
PyTorch2.8's [CUDAGraph implementation](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/cuda/CUDAGraph.cpp)
documents that reset cannot generally repair arbitrary capture failure states.

Use one owner and serialize CUDA capture; prevent unrelated CUDA submissions
during capture. Prewarm the fixed signatures and maintain a stable memory
budget before arming latency-critical execution. When these conditions are
unavailable, choose `use_cuda_graph=False` from process startup. A capture error
retains its original exception as the cause; a failed native allocation retry
also propagates and is never reported as a successful event.

`session.graph_runner` starts as `None` in automatic mode and becomes a runtime
object on the first eligible event; treat it as read-only diagnostics.
Non-`None` does not prove a particular event used graphs (grad/training or a
disabled automatic runner can dispatch natively). Sessions contain locks and
live CUDA graphs; do not pickle/deep-copy them as durable state. Persist model
`state_dict` and supported application/session data, then create a fresh session.

`rolling_window=False` retains the original hard episode budget. Explicit
rolling mode drops old attention KV and rebases their RoPE; GDN S, conv tails,
Lattice state, and absolute `total_count` persist. A single event must fit the
window. Pure text `step()` remains unbounded as before; supplying a runner does
not silently impose a KV window. Attention graphs require a caller-maintained
full window; `max_center_tokens` on the runner is that shape hint, not eviction.

## Lifecycle and numerics

- Lattice parameters/raw state and GDN S stay FP32. Keep the existing external
  autocast policy; do not call `.half()` on Lattice weights.
- DepthAttnRes/LDM read and shape-stable blocks are captured together. Growing
  attention uses a depth-only graph plus native attention. Full rolling-window
  attention can use a combined graph.
- Cache entries are bounded. Unseen shapes after the budget use the same native
  functions; capture errors propagate. Returned states/hidden are independent
  clones, never graph-owned buffers.
- `runner.clear()`, `lm.clear_cuda_graphs()`, `session.clear_cuda_graphs()`,
  `session.reset()`, and module `_apply` invalidate graphs. Model device changes
  also discard the capture stream. Clear before replacing parameter storage.
- Reset keeps no graph entries. A center reuses one capture side stream to avoid
  a cuBLAS workspace per graph. PyTorch may retain that stream's workspace after
  graph clear; no global allocator/cuBLAS reset is performed by the API.
- Warm/capture can take seconds. Warm before latency-critical operation; record
  cold spikes separately. Capture is serialized per center. Avoid unrelated CUDA
  submissions during lazy capture; use a separate runner per concurrent stream.
- Runtime runners/locks are transient. Persist model `state_dict`, not runners.

## First-step action decode

```python
out = action.generate_action_chunk(
    hidden, states, commit_prefix=1, first_step_only=True,
)
step = out['chunks'][0].steps[0]
```

`first_step_only=False` returns the original complete horizon. The opt-in mode
requires `commit_prefix=1` and returns prefix-sized tensors/chunks; it does not
fabricate future logits or alter `ActionHNetConfig.horizon`. If any row is
text-ready/focused without IME preedit, the full native rollout is retained so
later unprepared/multiple TEXT_COMMIT payload errors still occur. Therefore
callers must not assume that opting in always truncates text-ready results.

## Checks

CPU: `python -I -B -m pytest -q`. The new GPU regression is opt-in:
set `HNETS_GPU_TEST=1`, leave `CUDA_VISIBLE_DEVICES` visible, and run only
`tests/test_stream_accel.py::test_cuda_inference_transition_budget_and_owned_state`.
Other legacy test modules deliberately hide CUDA during collection.
Run the complete GPU file to cover automatic rolling dispatch, exact output and
state parity through eviction/RoPE rebasing, old-state ownership, and transitions
back to gradient/training events: `python -I -B -m pytest -q tests/test_stream_accel.py`.

## SASH alternative

For host-promoted Upper thoughts plus a Lower event window, see [SASH memory](sash_memory.md).
SASH and `rolling_window=True` are mutually exclusive. KV layout changes/restores clear
session graphs; real GPU SASH capture/VRAM has not been verified by the CPU suite.


## Temporal VisionHiT clips

`VisionHiTConfig(t_patch=4)` consumes `[B,3,4,H,W]` clips in chronological
order. A still `[B,3,H,W]` repeats across all four temporal positions. A stream
step requires exactly `t_patch` frames; the spatial patch/slot count stays the
same as one temporal patch. `encode_video` builds causal recent-four clips and
replicates the earliest frame during startup. The default `t_patch=1` retains
its original input/state shapes and state_dict keys. Changing t_patch changes
the Conv3d kernel shape, so a t_patch1 vision checkpoint cannot load as t_patch4.

Streaming carry stores the complete previous clip. Delta comparisons average
channel and temporal differences, including changes before the newest frame.
Full/window skips, reset, explicit `False`, and automatic `None` keep the same
native/graph output and state contract. CUDA graphs remain lazy runtime caches:
prewarm each fixed shape/signature with a serialized sole GPU owner before a
latency-critical loop. Keep the existing bounded cache and capture-failure rules
above. Persist model weights, not graph runtime objects.

See [single-center Haru branches](haru_parallel.md) for the unified tick,
fixed-memory conditional text readout and AR/scoring distinction.


## Full-window center replay

When an existing center runner has a full-window shape hint and the retained
state plus this event fills that window, the complete center tensor body uses
one graph replay. The same layer order, FP32 lattice/GDN recurrence and output
normalization serve native and graph dispatch. Event trimming/RoPE rebasing,
position/count metadata and session commit remain outside capture. Cold/growing
shapes retain the existing layer/depth dispatch through that shared body.

This is selected by the existing rolling-session automatic CUDA eval/no-grad
path; there is no additional feature flag. `use_cuda_graph=False` selects native
center execution. The existing32-entry budget, native capacity fallback, reset/
parameter-storage invalidation and fatal-capture rules above apply. First use
of the full-window signature captures lazily: prewarm before a latency-critical
loop and report cold capture separately. Returned state stays caller-owned.
The optimization applies to both v1 and v2 action consumers without changing
their heads, capability masks, temporal frame geometry or Vision slot count.

Measured tradeoffs (RTX2060, temporal4/256x256, trained v1/v2 heads, shared
desktop): each of the eight arm medians decreased; the mean of those medians
was 46.04ms before and 39.25ms after. Two p95 arms increased. Seven of eight
arms met p95<=50ms; one FPS v2 arm measured 50.564ms, so the 20 Hz goal
in every arm was not achieved. These are observations from 20 samples per arm,
not an unconditional speed or tail-latency guarantee. Observed median prewarm
cost increased from 2.379s to 2.547s; keep cold/prewarm costs separate.
The existing auto path retains this equivalent warmed full-window replay for
the measured median benefit. `use_cuda_graph=False` selects native execution.


## Production timing environment

`CUDA_LAUNCH_BLOCKING=1` is a diagnostic synchronization mode. A latency result
measured with `CUDA_LAUNCH_BLOCKING=0` requires that value in the GPU model
process before Torch/CUDA initialization. Record the actual child value with
benchmark results; changing a benchmark child's environment does not change
existing user/machine settings or a running deployment. The all-four-fresh
benchmark still executes every temporal frame, all Vision slots and the center.

Use an explicit process-local environment when normal asynchronous execution
is intended. No global setting, automatic launcher hook, extra model flag or
state-packing implementation is installed by this change. The earlier inherited
debug-mode failed timing remains a separate result; it is not relabeled passing.
See leGamer's runtime documentation for a child-only launch example.
