# SASH memory windows (opt-in)

`MultimodalSession(..., sash_config=None)` retains the existing hard-limit/rolling behavior. SASH is an explicit alternative for sessions that have a host-driven summary cadence: stable Upper thought episodes plus a bounded recent Lower event window. It is **not** automatic summarization, retrieval, or a model skill improvement claim. Keep it off unless the caller supplies `commit_thought` summaries and wants this eviction policy.

```python
from hnets import SashConfig
from hnets.multimodal_session import MultimodalSession

session = MultimodalSession(lm, max_center_tokens=512,
    sash_config=SashConfig(max_upper_episodes=15,
                           max_upper_tokens=256, max_lower_tokens=256,
                           checkpoint_on_thought=True))
# Existing consume_vision/action/audio/aligned_slot/text methods go into Lower.
# The host explicitly promotes a summary, using exactly one representation:
with torch.no_grad():
    session.commit_thought(text_ids=summary_utf8_ids,
                           stamp=session.stamp(now_ms), summary_tag='milestone')
# Or commit_thought(tokens=central_summary_tokens, stamp=...).
print(session.sash_stats())
```

Byte IDs must be nonempty `[1,L]`; central tokens are `[1,N,Dcenter]`. Text follows native encoders/routers, so byte length and central token count differ. Budgets count **emitted central tokens**. A thought emitting no central tokens fails; use a longer summary or explicit central tokens. Invalid/oversized thoughts roll back the whole event, including any earlier native text-hook emissions.

## Layout and clocks

Attention caches are `[Upper | Lower]`, positioned contiguously from zero. A Lower overflow removes only the oldest Lower tokens. Upper keys remain in place, surviving Lower keys rotate by their exact positional delta via the shared native RoPE rotation math, and surviving K/V storage is copied instead of retaining the evicted storage. A single event larger than the Lower budget is refused, including native text emitting through multiple hooks.

`commit_thought` removes the entire Lower KV tail, appends a new Upper episode while it can still read all prior Upper context, then evicts oldest **whole** Upper episodes to satisfy token and episode caps. A single thought larger than the Upper cap is refused. During promotion the temporary KV length can reach twice the Upper budget before eviction (plus the saved boundary/transaction state); `max_center_tokens` bounds the retained window, not this promotion peak. Failure restores the pre-event state.

`count` is the retained central window length. `total_count` is monotonic across eviction and sawtooth resets, and supplies absolute central event positions to GDN/Lattice time handling. RoPE uses retained contiguous cache positions. Epoch/revision, event sequence and source availability checks retain their existing meaning. `reset()` starts a new session and clears both tiers/checkpoints/counters.

RoPE rebasing is the mathematical relative rotation, evaluated in FP32 then cast back to key dtype. Finite-precision rotation can accumulate rounding; this is not a bit-exact promise after repeated BF16/FP16 rebases. CPU tests compare against freshly positioned retained keys and verify unchanged Upper keys.

## Hybrid checkpoint policy

After each successful thought promotion, one deep cloned Upper boundary bundle is saved: central blocks (GDN `S`, Q/K/V conv tails, shifted previous key, attention Q-conv/KV/RoPE/raw pending V, Lattice raw state), center count/last-byte position/metadata, and the native outer text streaming cache. It is the latest boundary snapshot, not one snapshot per Upper episode.

- `checkpoint_on_thought=True`: restore the boundary bundle before adding the next summary, keeping `total_count` monotonic. The discarded Lower text's outer cache is restored too.
- `False`: retain the latest recurrent GDN/Lattice and outer-text/Q-conv state while dropping Lower KV. Useful when retaining implicit recurrent information across summary boundaries is desired; it does not reproduce an Upper-only recurrent history.
- Before the first boundary exists, Lower KV is removed while current recurrent state is retained, as with the False policy.

Native V-blend/shift keeps the last raw V pending until a successor arrives. Ordinary Lower appends may finalize the last Upper V using that successor. When all Lower is removed and Upper remains, its last V is reopened from the saved raw Upper boundary pending V; no stale Lower pending V survives. With no retained keys, pending V is removed. This preserves native finalized-V length (`K-1` in blend/shift mode) when streaming resumes.

GDN `S` and raw Lattice state stay FP32 under cloning/reset/eviction; attention keys keep their original dtype. Checkpoints clone without silently detaching gradients. For training/TBPTT, callers must deliberately manage autograd lifetime for both live state and the saved checkpoint. This feature primarily targets eval/no-grad sessions; it does not promise bounded training-graph memory.

## Ownership, graphs and limits

Public events stay serialized under the session lock. State and SASH counters/episode descriptors/checkpoint references roll back on exceptions; graph caches are cleared after layout changes/restores or a failed SASH event. CUDA graphs remain explicit `CUDA+eval+no_grad`; real CUDA capture with SASH was not tested in this CPU-only task. A CPU spy verifies invalidation call sites, not GPU replay correctness.

`rolling_window=True` and SASH cannot be combined. Upper+Lower budgets must fit `max_center_tokens`. `sash_stats()` returns enabled, Upper episode count, Upper/Lower/total retained tokens, sawtooth reset count, whole Upper episode evictions and Lower token evictions. Disabled sessions report zero SASH counters. Action readout still requires the latest event to be action-state ingest; a thought alone is not an action readout.

The event tape is capped for SASH as for rolling mode. This bounds explicit central KV and boundary copies, not every host audit structure or recurrent influence: frame deduplication metadata remains session scoped, recurrent states can retain implicit information from evicted tokens, and one cloned hybrid checkpoint adds memory. CPU tests establish state/dispatch correctness; 6GB throughput/VRAM, real-model memory quality and long-session gameplay gains remain untested.
