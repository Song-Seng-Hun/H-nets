# Unified Platon draft (explicit additive API)

Import `UnifiedPlatonModel` from `hnets.platon_unified` and `HierarchicalActionHead` from
`hnets.action_hierarchy`. Existing Action, PlatonSlotFusion and session APIs
remain available. Model variant action-v3 keeps the existing112-channel v2 wire
carrier and MotionSpec; it is a new causal H-Net, not a v2 parallel-head checkpoint.

Default dimensions are384/768/1024. Action encoder/decoder depth defaults(1,1)
and supports(2,2). Vision is NEW UNTRAINED fixed grouping, temporal4,448x768,
32 spatial slots; the trained small192/384/512 JEPA weights are incompatible.
Text retains the single existing LM's byte embedding/stages/readout weights;
the new gated conditioning is an untrained multimodal adaptation. Action,
audio and gates also need training. No quality claim follows from parity/tests.

`UnifiedPlatonModel(lm, with_audio=False).eval()` allocates no audio module,
state, vectors or tensors. Full mode uses `with_audio=True`. Defaults select
existing CUDA graph owners automatically for CUDA/eval/no_grad. Set the one
runtime `use_cuda_graph=False` argument for an eager reference; CPU and training
remain eager. ExplicitTrue preserves strict capture guards. Caches are bounded,
allocation failures follow the existing policy, and in-capture failure requires
process restart. Persist state_dict, not transient graph/session objects.

`step(images,text_ids,action_state,committed_step,state=None,...)` ingests one
actual temporal4 source clip `[1,3,4,H,W]`, one byte/token `[1,1]`, and one explicitly
committed past ActionStep on a50ms action grid. Uint8 RGB is normalized to[0,1];
floating RGB is already normalized. Caller authority masks stay in legal decode,
not neural observations. Only supplied committed history enters action input;
returned proposals do not commit themselves. Input masks freeze modality state.
Passing state=None starts/reset an episode. Returned state is functional;
owned session event stamps serialize central append and all readouts atomically.

Text source and generated talk continuation have separate caches; output is one
AR byte per tick. Noaudio appends exact32 Vision tokens followed byK=1 gated
nonvision context token. Full mode usesK=3, preserving all emitted latent tokens
in chronological order with right PAD. Learned PAD/IDLE context slots are real
central inputs (33/35 total); invalid raw modality inputs do not advance their
own GDN/router/dechunk state. No raw stream is pooled or truncated.

Full mode additionally requires mel `[1,5,80]`, acoustic `[1,5,8]`, bool audio_valid
`[1,5]`, and explicit Flow noise `[1,3,160]`. Mel cadence is10ms; input convolution
stride2 keeps its own phase. New AR continuation traverses both hierarchy levels
with separate source/output convolution/router/recurrent caches. It emits2then3
20ms patches alternately; returns fixed3-patch storage plus a validity mask.
Flow uses8 Euler steps. Missing source audio does not suppress an explicitly
requested talk continuation; source and readout clocks are separate. Legacy
AudioHNet.generate_audio is unchanged and is not numerically equivalent to this
new full-hierarchy path. Stop probabilities are returned, not host-side early exits.
No vocoder or OS I/O is provided by this model runtime.

This is a NEW one-AR-step workload; it is not comparable to old4-byte/H4 timings.
Cold initialization/capture, warm wall including input/output copies and sync,
per-stage diagnostics, GPU graph hit/fallback counts and VRAM must be reported
separately. A50ms miss is reported without changing dimensions or thinning outputs.

Historical256square cohort only (superseded geometry; results are not768 evidence):
Measured draft outcome (RTX2060, shared desktop; interrupted/recovered8-arm
sequence): noaudio warm p95[48.36,40.47,43.38,40.97]ms met50ms in4/4arms;
fullaudio[83.32,78.19,77.61,81.02]ms missed in4/4. Fullaudio is therefore an
explicit research/audio capability mode, not a50ms deployment claim. Cold ticks
were2.64–3.21s/4.06–4.58s; serialized prewarm is required. Matched parity-panel
warm medians favored graphs (256.16→51.71ms/658.86→90.01ms,8observations/mode);
these are diagnostic cases, not the primary arm latencies or robust tail proof.
Both modes fit the observed6GB run; PyTorch peak allocated/reserved was
1092/1580MiB and1303/1850MiB, excluding untracked device/desktop allocations.
No trained behavior, isolated hardware guarantee or oldH4 speed comparison follows.

## Aspect-preserving geometry (new default)

The default Unified constructor uses `PartialWindowVisionHiTConfig` with canvas
448x768, patch16/window4, fixed grouping and the unchanged384/768/1024 ladder.
`step` applies shared `LetterboxTransform` after H2D and uint8 normalization.
Native16:9 is resized to768x432, then zero-padded8pixels top and bottom. Other
aspect ratios fit inside the same canvas with centered padding; no square squash.
Explicit legacy `VisionHiTConfig` callers retain their exact geometry/input path.
The default recipe is reproducible with
`recipe=model.vision.cfg.to_dict()` and
`UnifiedPlatonModel(lm, vision_cfg=recipe, with_audio=False)`; the versioned
`vision-hit-partial-v1` envelope is accepted by `vision_config_from_dict`.
JSON preserves the opt-in route; legacy `asdict(VisionHiTConfig())` is unchanged.

Geometry metadata returned as `result['geometry']` distinguishes source image,
resized content and padded canvas. Coordinates are continuous pixel edges:
source[0,W]x[0,H], canvas[0,CW]x[0,CH]; UV divides those extents. Forward/inverse
functions do not clamp, allowing callers to detect padding using content bounds.
This image transform does not change Action MotionSpec, relative dx/dy, or client
1920x1080 physical units. Future Record/Train/Live adapters must explicitly apply
this same transform and their own pixel-center-to-edge convention when needed.
Existing slot_coords remain normalized canvas coordinates, including pad context.

Lv1 is28x48 and Lv2 is14x24. The new encoder-only opt-in statically pads Lv2 to
16x24 for4x4 attention, masks padded keys, gives invalid queries a finite diagonal,
zeros their outputs and crops back to14x24. All32prefix slots are retained.
Divisible grids call the original attention body unchanged; shifted-window and
Vision decoder partial grids are not enabled. No host-device boolean is used in
the new masked path. This is a new untrained Vision configuration.

The768 benchmark uses explicitly synthetic native16:9 video (moving patterns),
not aspect-restored square UCF frames or evidence of recorded-image quality.
The original256 cohort/raw failures remain historical. The separate768 cohort
completed with31596 exact tensor comparisons over32ticks/mode and all8 arms.
Its noaudio p95[53.39,59.89,55.29,54.48]ms and fullaudio
[101.70,94.01,100.59,106.44]ms missed50ms in8/8 arms on a shared-desktopRTX2060.
No resolution/width/output was reduced after measurement. PyTorch warm peaks
allocated/reserved were1157/1668MiB and1364/1946MiB; these exclude untracked
device/desktop allocations. Cold ticks were2.62–3.61s/4.32–5.17s.
Graphs retained steady coverage with no capacity fallback/capture failures.
Eight matched parity-panel warm observations/mode favored graph medians
306.84→64.69ms/869.27→97.92ms; these diagnostic cases are separate from arm p95.
Source video is synthetic, modules are untrained and neither mode is a50ms
latency-qualified deployment. This cohort is not a controlled isolation of
resolution cost against the historical cohort's different recorded input.


## Causal output chunks and silent ticks

`UnifiedPlatonModel` now defaults to `central_every_n_ticks=2` (100ms),
`action_chunk_horizon=4`, `text_chunk_bytes=1`, `audio_flow_steps=8`.
Cadence1/2/4 is explicit; cadence1, text1, Flow8 and `emit_text=True` retain the
previous one-tick output/state fields exactly. New cadence metadata is additive.
Geometry, dimensions, complete Vision prefix and checkpoint parameters stay fixed.

Every50ms call processes fresh temporal4 Vision, committed Action and source
Audio/Text. On scheduled, explicit `boundary=True`, reset or exhausted-horizon
wakeups, the existing central owner appends all33/35 tokens. Other calls are owned
`unified_outer` events: central state/count do not advance; cached central memory
and the full current prefix/mix condition the lightweight readouts. No input waits
for the next wakeup. No raw future observations are consumed by a forecast.

Action uses the brief's fresh-outer alternative: the logical horizon unfolds one
new causal microstep per50ms with current observations, rather than a blind queue
of four predicted actions. Horizon4 bounds context reuse; an earlier central
wakeup overwrites the context and resets offset. `action_chunk_id`, offset and
horizon identify that logical stream; no four-future-proposal claim is made.
To keep fresh Vision effective even when a router does not emit a new boundary,
chunked Action heads receive a parameter-free full-current-context attention
residual through their existing down-projections. Cadence1 omits that adaptation.
Capability/ownership masks remain legal-decode authority and proposed actions
never enter committed history automatically. This adaptation needs training.

`emit_text` is an explicit host bool. With `text_valid=False, emit_text=False`,
both Text input and output are bypassed and their caches/previous byte are frozen.
Use a host bool (or one-element CPU bool tensor) for that static fast arm. CUDA
mask tensors retain graph-safe masked input execution without a host scalar read.
An active talk call emits1..4 sequential AR bytes; each selected byte becomes the
next byte's input. `text_ids`/`text_logits` have zero-length byte axes when silent.
Text source ingestion and generated talk have independent caches.

Audio source ingestion still processes5 causal10ms rows each tick. On wakeups,
the existing full-hierarchy AR decoder forecasts N50ms slices (100/200ms for N2/4)
with continuous frontend/router/dechunk caches. `audio_chunk` is the new complete
forecast on wakeups; `audio` is the current50ms slice on every tick. Consume the
current slice once; do not enqueue both fields as duplicate audio. Per-slice talk
cache checkpoints are retained, and only the elapsed slice commits. An early
boundary replaces future forecast slices from the last committed cache, while
fresh listener state remains current. This proves cache/time continuity, not
trained acoustics, absence of audible pops or a vocoder-quality guarantee.

Distinct explicit noise can use `[1,N,3,160]`; legacy `[1,3,160]` broadcasts the
supplied noise across forecast slices (no claim of independent future draws).
Flow8 remains reference; `audio_flow_steps=4` is an explicit speed diagnostic,
not a quality-equivalent promotion. Graph arms use fixed configuration shapes;
scheduling/silence/boundary choices are host API flags outside capture. New
state, pending proposals and event revisions commit only after all readouts
succeed. Reset discards cached context/proposals and reinitializes all streams.
