# Opt-in native streaming acceleration

Defaults are unchanged. This accelerates the frozen **central** stream, not
vision/audio encoders, outer byte GDN stacks, training, or OS execution.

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
    use_cuda_graph=True, max_graph_entries=32,
    rolling_window=True, max_center_tokens=256,
)
```

Supply **all** adapters/fusion on the model's device. `MultimodalSession` is not
an `nn.Module`; its legacy default components are not moved implicitly.
All consume methods, including raw text and aligned slots, use one session
runner. Execute events under `no_grad`/`inference_mode`, with the center in eval.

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

## SASH alternative

For host-promoted Upper thoughts plus a Lower event window, see [SASH memory](sash_memory.md).
SASH and `rolling_window=True` are mutually exclusive. KV layout changes/restores clear
session graphs; real GPU SASH capture/VRAM has not been verified by the CPU suite.
