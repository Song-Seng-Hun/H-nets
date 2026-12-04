# Pure HiT image reconstruction v0.2 (opt-in)

The default config remains v0.1: repeat upsampling, regular windows and no pixel
refine. Default state_dict keys/seeded weights, encoder packets, skip-on/off
reconstruction, Flow loss and fixed-seed Flow sampling were compared bit-for-bit
against the prior source on CPU. No external pretrained encoder/VAE/VGG or new
dependency is used. Text LM, CentralPrefixAdapter and VisionHNetLM are unchanged.

## A/B configuration

```python
from dataclasses import replace
from hnets.vision_hit import VisionHiTConfig, VisionHiTAutoEncoder
from hnets import vision_recon_loss, compute_psnr, compute_ssim

base = VisionHiTConfig(img_size=128, with_decoder=True)
arm_a = VisionHiTAutoEncoder(base)  # unchanged v0.1
arm_b = VisionHiTAutoEncoder(replace(base, decoder_upsample='pixelshuffle',
    decoder_shifted_window=True, decoder_pixel_refine=True))

prediction, packet = arm_b.reconstruct(images, allow_skip=True)
loss, components = vision_recon_loss(prediction, images,
    l1_weight=1., edge_weight=.2, fft_weight=.05)
loss.backward()
metrics = {'psnr': compute_psnr(prediction, images),
           'ssim': compute_ssim(prediction, images)}
```

Existing patch/window divisibility requirements remain: both Lv1 and pooled Lv2
grids must divide by window_size. With patch_size=16/window_size=4, sizes 128 or
256 work; raw Imagenette-160 must be resized or use another valid patch/window
configuration. Image pixels/range and resize policy must be the same for both
arms. A v0.2 decoder has new parameters and a wider upsample projection, so its
state is not a strict drop-in load of a v0.1 decoder. Default v0.1 loads remain
strictly compatible. Decoder flags do not change encoder architecture; copy
shared encoder state explicitly if the experiment requires identical encoders.

Changes are candidate mechanisms, not proven image-quality improvements. Freeze
data/split, training/eval budget, tuning budget and metrics before a confirmation
A/B. A complete-recipe product comparison can compare different capacities;
report added parameters/runtime/VRAM rather than attributing every gain to one
component. Actual trained Imagenette/RTX 2060 comparisons are still pending.

## Decoder mechanisms

- `decoder_upsample='pixelshuffle'`: RMSNorm + Linear(d2,4*d1), standard spatial
  pixel shuffle into distinct 2x2 child feature slots. Default 'repeat' keeps the
  original Linear(d2,d1) and repeat_interleave path unchanged.
- `decoder_shifted_window=True`: one additional stage after each normal Lv2/Lv1
  decoder window stage, shift=floor(window_size/2). Cyclic roll is masked with
  Swin-style region labels, preventing wrapped opposite-border attention while
  allowing mixing across interior old window seams. A zero shift (window_size=1)
  adds no stage. Grids still need to satisfy normal window constraints. Shifted
  masks are temporary per-call bool tensors; batch windows cannot mix samples.
- `decoder_pixel_refine=True`: predicted-image residual Conv(C,32,3)-SiLU-
  Conv(32,C,3), padding 1. The final weight/bias start at zero, so step-0 output
  is exactly the unrefined output with identical shared weights. First-conv
  gradients are zero on that initial step, then can flow as the final conv learns.
  It only sees predicted pixels, never a bypass of original RGB input.

The existing decoder serves reconstruction and Flow velocity output. Enabled
options apply in both paths; default Flow behavior is preserved. Decoder output
is not silently clamped or passed through a new sigmoid.

## Anti-shortcut masking

```python
rec, packet, hidden_patches = arm_b.masked_reconstruct(
    images, mask_ratio=.5, generator=mask_rng)
loss, components = vision_recon_loss(rec, images)
```

This image-only API requires floating [B,C,H,W] single-frame images, t_patch=1,
and ratio in [0,1). It masks exactly floor(ratio*N_lv1) patches per row; True in
returned `[B,N_lv1]` bool mask means hidden. It zeroes those raw pixel patches
**before** encode_with_cache and supplies the inverse mask to the decoder.
Lv1 skip is blocked at hidden positions; Lv2 skip is blocked when any of its four
children is hidden. No original hidden pixels enter the encoder or skip cache.
Visible learned features and K slots may legitimately convey surrounding context.

A supplied generator is sampled on its own device and mask indices then move to
the image device, so a seeded CPU generator works for CUDA images too. Reusing
the same generator advances it; recreate/reset its state for an identical mask.
No cross-device random-mask identity is promised without controlling that device.
Ratio=0 may still consume random numbers but leaves pixels/skips visible.

center_fn receives the masked-image VisionPacket. Callers must not introduce an
external ground-truth bypass through that callback. This method returns a mask,
not a separate masked-only loss. vision_recon_loss averages the supplied full
image; a different region-weighted objective would be a distinct experiment.
Use allow_skip=False on reconstruct for a separate bottleneck-only inspection.

## FP32 losses and metrics

All objectives validate matching nonempty floating [B,C,H,W] tensors on the same
device and compute in FP32 with autocast disabled; gradients return through casts.

- charbonnier_loss: mean sqrt(error^2+eps^2), eps default 1e-3; identical images
  have the expected eps floor, not zero loss.
- edge_gradient_loss: sum of horizontal and vertical mean absolute finite-
  difference errors; missing axes of a 1-pixel image contribute zero.
- fft_amplitude_loss: mean L1 difference of log1p(abs(rfft2)), using PyTorch's
  default FFT normalization. It is phase-blind, not a replacement for pixel loss.
- vision_recon_loss: weighted Charbonnier/edge/FFT sum and detached Python float
  components {'charbonnier','edge','fft','total'}. All components are computed,
  even when a weight is zero. Python-float reporting can synchronize a GPU.

PSNR uses batch-global mean squared error, data_range default 1 and eps=1e-8
floor (identical data_range=1 gives finite 80 dB). SSIM uses Gaussian sigma=1.5,
valid local windows and batch/channel/spatial mean; positive odd window_size=7
shrinks to a fitting odd size for tiny images. Metrics are FP32/no-grad; SSIM is
bounded to [-1,1] for numerical safety. Neither metric clips predictions or
normalizes images. Use a consistent data range and frozen clipping/resize policy
for both arms; current defaults are intended for [0,1] image targets.

CPU tests establish gradients, batch independence, opposite-edge mask isolation,
masked-input/skip invariance and metric sanity. GPU latency/VRAM, mixed-precision
GPU stability, seam reduction, detail recovery and trained reconstruction quality
remain unverified. Added shifted stages/refine parameters and FFT work have costs
to measure in the real A/B, not assume free.


## Optional direct Lv1 dynamic grouping

```python
from dataclasses import replace
from hnets.vision_hit import VisionHiTConfig, VisionHiTAutoEncoder
from hnets import group_boundary_mask, vision_recon_loss

config = VisionHiTConfig(img_size=128, with_decoder=True,
    encoder_downsample='pixelunshuffle', decoder_upsample='pixelshuffle',
    decoder_shifted_window=True, decoder_pixel_refine=True,
    grouping_mode='dynamic_merge', grouping_temperature=1.)
ae = VisionHiTAutoEncoder(config)
packet, cache = ae.encoder.encode_with_cache(images)
rec = ae.decoder(packet.tokens, cache, allow_skip=False)
recon, components = vision_recon_loss(rec, images)
loss = recon + .01 * cache.aux_loss  # optional, not silently added by AE methods
patch_edges = group_boundary_mask(cache.group_ids, cache.grid_lv1)
image_edges = patch_edges.repeat_interleave(config.patch_size, -2).repeat_interleave(config.patch_size, -1)
```

grouping_mode='fixed' remains the default. It adds no new state_dict keys or
grouper/projection parameters and uses the exact 2169c0e fixed route, including
the optional encoder_downsample='pixelunshuffle' path. Dynamic mode is a separate
candidate; actual GPU reconstruction/throughput/VRAM quality is unverified.

DynamicHiTGrouper operates on all Lv1 patches and normalized coordinates directly.
Spatially anchored, data-dependent content seeds combine with learned slot
prototypes. Two differentiable updates mix normalized content cosine affinity
and positive spatial-distance bias; the assignment softmax is over K slots.
Forward uses tensor operations without item()/CPU copies or data-dependent
Python branching. FP32 islands include projections/affinities/aggregation;
temperature must be finite and positive, and effective temperature is limited
to representable normal FP32 range. Centering scores before division avoids
positive-infinity softmax at very low temperatures. Very low temperatures may
still produce hard/unused groups or weak gradients; this is not a training
stability guarantee.

Assignment `[B,K,N1]` columns sum to one. Per-group soft mass normalizes group
feature averages and their weighted coordinate centroids. group_ids `[B,N1]`
are argmax visualization labels only. The differentiable balance loss is
`mean((K * soft_mass/N1 - 1)^2)`, so it penalizes uneven soft load. It does not
guarantee hard-ID utilization, connected regions, semantic segmentation or no
confetti under every learned parameter setting. Spatial bias encourages local
coherence; it is not a connectivity constraint.

Cache metadata:

- lv1_assign: column-normalized direct membership, or None in fixed mode.
- group_ids: hard labels in `[0,K)`, or None in fixed mode.
- aux_loss: scalar soft-load balance with gradients, or None in fixed mode.
- attn_weights: row-normalized derived `[B,K,N2]` memberships for the existing
  coarse decoder path. Dynamic VisionPacket.attn_weights instead describes
  row-normalized `[B,K,N1]` direct source memberships. Fixed packet/cache
  weights retain their original `[B,K,N2]` meaning.

The decoder retains its coarse slot path and adds direct Lv1 unpool: dedicated
RMSNorm+Linear projects K compressed slots from d3 to d1 first, then normalized
`lv1_assign.transpose(1,2)` expands them to N1 positions. This avoids an expanded
N1*d3 feature and repeated d3->d1 projection; it is not a claim of measured speed.
The result is added before Lv1 regular/shifted attention and pixel heads.
No raw h1/h2 skip is read when allow_skip=False; slots **and the input-dependent
group map** still carry information. Fixed/dynamic decoder and cache modes must
match; dynamic caches without lv1_assign are rejected rather than silently
falling back to a coarse-only decoder.

For dynamic packet-only encoder.forward, unused Lv2 feature computation is
skipped. encode_with_cache still computes h2 for its optional existing Lv2 skip
contract; with allow_skip=False those coarse encoder parameters do not contribute
to slots/loss and optimizers must handle None gradients. This has a runtime cost
in the current cached reconstruction route; no speed improvement is promised.
Dynamic mode replaces the fixed resampler with the direct grouper, so full
fixed-mode encoder/decoder states are not wholesale strict-load compatible with
dynamic mode. Existing fixed states remain compatible. For a controlled warm
start, explicitly account for every shared/new/mismatched key; do not silently
drop incompatible weights.

masked_reconstruct uses the same new group path on zeroed pixels and blocks both
skip paths as before. Its return signature stays `(rec, packet, patch_mask)`;
ordinary reconstruct still returns `(rec, packet)`. Neither silently adds balance
loss. Use the explicit encode_with_cache/decoder recipe to access aux_loss. Any
custom cache copy must retain lv1_assign/group_ids/aux_loss when applicable.

group_boundary_mask returns bool `[B,1,Hpatch,Wpatch]`, marking **both** patches
adjacent to any differing up/down/left/right neighbor. Image outer borders are
not marked automatically and there is no cyclic wrap. Argmax overlays summarize
soft mixtures, not exact segmentation evidence. No image files are written.

Keep K, data/split, reconstruction objective and evaluation budget explicit in
the next A/B. Equal earlier K32/K64 scores alone do not establish the cause of a
quality ceiling. Dynamic grouping changes source resolution, parameters and map
side-information size (N1 vs N2), so fixed K is not identical bitrate or compute.
No causal diagnosis or trained quality gain is established by these CPU tests.


## Preserving background summary (opt-in)

VisionHiTConfig(grouping_mode='dynamic_merge', grouping_bg_sink=True,
num_slots=32, n_registers=4, ...) reserves the last slot (K-1) as a learned
global summary. Requires a bool flag and K>=2. The default False preserves
existing state dicts, parameter counts and outputs exactly. DynamicHiTGrouper
also exposes bg_sink=False as its final optional constructor argument.

Background seed = global mean normalized key + its learned prototype; all
foreground seeds retain spatial anchors. Both assignment iterations remove the
last slot's spatial-distance penalty, while content similarity still selects
patches. The pooled background feature/centroid stays in the K slots and in the
same symmetric unpool map. Nothing discards color/lighting/background content.
The name is a role bias, not supervised background detection or a guarantee that
an untrained prototype assigns every real background patch to that slot.

Let u_k=sum_n assignment[k,n]/N for all N patches and F=K-1. The auxiliary
objective is mean((F*u_foreground - sum(u_foreground))**2) plus
mean(relu(u_background-0.85)**2). Foreground is balanced only against its total
mass, with the original all-patch denominator; no fixed foreground/background
share or background 1/K target is imposed. The cap is a gentle soft penalty,
not a hard upper bound on background assignments. All output slot counts remain
K, including empty/low-mass slots, as in the original grouper.

Existing n_registers=4 is compatible with background grouping, cached/direct
encoding, skip-on/off decoding and masked reconstruction. Registers participate
in Lv3 bidirectional attention, then are stripped before packet/decode; they
do not consume K's external token budget. CPU shape/gradient/parity checks do
not establish downstream accuracy; GPU learning/linear probe remains separate.


## Original-resolution ROI zoom (global + crop prefix)

```python
from hnets import crop_and_resize_rois, merge_vision_packets
# full_images: floating [B,C,H_original,W_original], same preprocessing as encoder
views = encoder.encode_with_rois(full_images, [(0.2,0.1,0.5,0.4)],
    max_rois=4, frame_id=7, capture_time=1.0, available_at=1.1)
packet = merge_vision_packets(views)
projected = adapter.project_vision(packet)
# adapter.forward_center(center, packet, text_tokens, text_valid, ...) also works.
```

Each view uses the same encoder weights. When M>0, encode_with_rois batches the
resized global view and all M crops into one [(M+1)*B,C,H,W] encoder forward pass
(avoiding M+1 small GPU launches while keeping _sample_rois memory-light). Global
images resize bilinearly to cfg.img_size; each ROI crops directly from the original
image, never the resized global image. No ROI detector or selection policy is added.
Caller chooses boxes and max_rois (nonnegative integer, default 4); count over budget
is rejected before encoder work. None/empty boxes return only the global packet.
Exactly cfg.img_size input with no ROIs preserves the ordinary forward output bit-exact.

crop_and_resize_rois(full_images, boxes, out_size) returns [B,M,C,Hout,Wout].
Boxes are shared [M,4] sequences/tensors or per-image [B,M,4] tensors, normalized
(x0,y0,x1,y1) image-edge coordinates. Require finite 0<=x0<x1<=1 and
0<=y0<y1<=1. out_size is an integer or (height,width). Empty M is supported.
Sampling is bilinear grid_sample, align_corners=False, border padding; output
pixel centers lie inside each box. Each ROI is sampled from the original batch
without replicating the full high-resolution image M times. Half/bfloat16
sampling runs in FP32 then casts back; float64 is retained for precision checks.
Gradients reach original pixels (and tensor box coordinates through sampling).
No other batch row contributes to a crop. No antialias filter or learned resize
is introduced; ROI selection should give sufficient original pixels per target.

VisionPacket adds backward-compatible view_id=0 and crop_box=(0,0,1,1).
ROI packets use view_id=1..M. Shared crop metadata is a tuple; if batch rows have
different boxes, crop_box is a detached [B,4] Tensor. Slot coordinates are mapped
as origin + local_uv * extent, retaining gradients, into full-frame coordinates.
Metadata construction/validation may synchronize; no CUDA-graph claim is made.

merge_vision_packets preserves supplied view order and concatenates tokens,
valid masks and global slot coordinates. One packet returns unchanged. Multiple
views have view_id=-1 and a full-frame crop_box; keep the original view list for
per-view provenance. Matching batch/embedding dimensions, device/dtype,
frame_id/source_id/capture_time/dt_policy are required. available_at is the
maximum across views so a merged observation is not treated as ready too early.
If all attention tensors share Nsource, rows concatenate with the slot order;
columns still refer to each slot's LOCAL view grid, not a shared global pixel
lattice. Otherwise attn_weights=None. These merged packets are for prefix/center
ingestion, not reconstruction with a single-view hierarchy cache. Decoder and
boundary visualization should use original per-view packets/caches.

External budget grows to (1+M)*K slots; image encoding and central prefix work
grow accordingly. ROI support does not promise better learned recognition or
RTX 2060 latency. CPU tests verify retained high-frequency signals/gradients,
coordinate geometry, batch isolation, merged masks and frozen-center autograd;
GPU accuracy/cost measurement remains separate.


## Rectangular input buckets and JEPA

VisionHiTConfig(img_size=(96,160), patch_size=8, window_size=4) now supports
native rectangular encoding/JEPA/ROI. img_size=int remains unchanged; img_hw
normalizes it to (H,W) without changing checkpoint keys, parameters or legacy
square computations. Tuples require two positive integer dimensions. H and W
must divide by patch_size; each Lv1 grid axis must be even and divisible by
window_size. Supported examples: (96,160)/(128,224) at p=8 and
(192,320)/(256,448) at p=16. These are 5:3 / 7:4 buckets, not exactly16:9.
An exact16:9 example is (288,512), p=8, window_size=4, dynamic encoder-only;
its larger N has a different compute budget. No automatic letterbox/padding or
valid-pixel mask is introduced. Choose source/crop aspect and resize policy
explicitly; resizing a mismatched original to a bucket still distorts aspect.

For grouping_mode='fixed' OR with_decoder=True, each halved Lv2 grid axis must
also divide by window_size. With p=8, ws=4, (128,192) -> Lv1(16,24) -> Lv2(8,12)
is compatible. (96,160) -> Lv2(6,10) and (128,224) -> Lv2(8,14) are not.
VisionHiTDecoder/AutoEncoder also enforce compatible Lv2 geometry even when
with_decoder was left False. This avoids constructing an unusable decoder.

For dynamic_merge with_decoder=False and incompatible Lv2 windows only,
encode_with_cache returns cache.h2=None and skips the unused Lv2 projection and
stage. cache.grid_lv2 remains the actual halved grid; cache.attn_weights keeps
its coarse K-by-N2 membership shape. h1/direct grouping/slot coords/aux losses
remain present. Every old compatible cache, including square caches, still
computes the original h2 exactly. A decoder rejects an unsupported cache clearly.
Unused Lv2 parameters remain for checkpoint compatibility; expect None gradients
on that branch rather than treating them as failed learning.

VisionJEPAModel validates images against (C,*vision_cfg.img_hw); masks,
positional queries and targets use independent Hpatch/Wpatch axes. Teacher EMA,
visible h1 SIGReg and masked-pixel isolation follow the existing contracts.
block_patch_mask and VisionJEPAPredictor already accepted rectangular grid_hw;
their algorithms are reused unchanged. encode_with_rois now uses cfg.img_hw
for global and crop sizes, preserving the original full-frame coordinate map,
batched global+ROI forward, metadata and M=0 path. Compatible rectangular
reconstruction/masked reconstruction and sample_images produce (H,W) outputs.

CPU geometry/gradient/square-parity checks do not verify background-classification
retention. Keep Gemini's 2k JEPA split/probe/budget fixed to check that separately;
the short recon-only pilot's background drop is retained evidence, not cleared
by this API implementation. No GPU training or semantic-quality claim here.


## Streaming video carry-over and delta temporal compression

`VisionHiTEncoder` now provides `encode_stream_step(...)` and `encode_video(...)`
with a detached `VisionStreamState` carrier, adding zero new parameters so all
existing single-frame checkpoints remain strictly loadable (`strict=True`) and
frame-0 output matches `forward()` bit-for-bit.

- **Temporal slot seed carry-over (`carry_alpha`, default `0.8`)**: for
  `dynamic_merge` (`dc_residual=True`), frame `t > 0` blends the detached
  `(slot_queries, slot_centers)` from `t - 1` with fresh spatial seeds/anchors
  before the two clustering steps. Reset the stream by passing `state=None` on
  scene cuts or batch changes.
- **Delta temporal compression (`frame_delta_tau`, `window_delta_tau`, default `0.0`)**:
  compares mean L1 pixel difference against `state.prev_frame`. When
  `frame_delta_tau > 0` and all batch frames are below threshold, the full frame
  reuses `state.prev_packet` with refreshed timestamps/frame metadata. Otherwise,
  when `window_delta_tau > 0`, `WindowVisionStage.forward_masked(...)` computes
  window attention only on changed windows and copies cached `prev_h1` on static
  windows. Both thresholds default to `0.0` (exact compute).
- **Evidence & limits**: verified on CPU (`test_vision_video_stream.py`: frame-0
  bit-exact parity, full-frame skip, partial-window skip isolation, `96x160`
  rectangular clips, autograd finiteness) and a 600-step RTX 2060 pilot
  (`UCF101-subset` + synthetic moving/pause clips) where carry-over + delta skip
  improved moving-object slot stability (`38.3% -> 45.8-46.7%`), cut streaming
  latency by `2.8x` (`59.3 -> 21.0 ms`), and skipped `24.9%` (real) / `91.8%`
  (pause+move) windows. Threshold tuning for real noisy video remains caller-controlled.


## Causal slot ordering (N1) and query-guided regrouping

Both features add zero parameters and preserve `strict=True` checkpoint loading:

- **`order_vision_packet(packet, mode="row_major" | "morton" | "none", keep_first=True)`**
  and `CentralPrefixAdapter(..., slot_order="none" | "row_major" | "morton")`:
  keeps slot 0 (global DC mean) pinned at index 0 while sorting detail slots
  `1..K-1` into a consistent 2D spatial order (applying the identical permutation
  to `tokens`, `valid`, `slot_coords`, and `attn_weights`, with invalid slots last).
  Default `slot_order="none"` keeps all existing prefix/append paths bit-exact.
- **`VisionHiTEncoder.regroup_from_cache(cache, query_vec=None, patch_bias=None, query_strength=2.0)`**:
  reuses cached `Lv1` features (`cache.h1`) and re-runs only `DynamicHiTGrouper`
  + `Lv3`, skipping `PatchEmbed3D` and `WindowVisionStage` (`19.15 ms -> 15.12 ms`,
  `1.27x` faster on RTX 2060 `B=4`). Slot 0 (DC) stays unbiased while detail
  slots shift toward high-relevance patches; `query_strength=0.0` / `None`
  matches `encode_with_cache` bit-for-bit. Multimodal text-to-query semantic
  gains remain pending LM alignment training.


## Opt-in Vision Weight Programming (`hnets.vision_wp`)

`apply_vision_weight_programming(model, preset="balanced" | "zero_shot", seed=314159)`
mutates a freshly constructed `VisionHiTEncoder` in-place with zero extra
parameters, zero frozen weights, global-RNG invariance, and 100% `strict=True`
checkpoint compatibility:

- **`preset="balanced"` (default, VWP C4 — 5-round RTX 2060 winner)**:
  Opponent-Color (`Y, RG, BY`) 2D DCT + multi-scale oriented Gabor +
  center-surround DoG + 2D Haar + QR orthogonal completion in `patch_embed.proj`,
  energy-preserving orthogonalization across `lv1`/`lv2`/`lv3` blocks, grouper,
  and `lv3_registers`, plus asymmetric attention gate bias (`lv1=2.0`, `lv3=0.4`).
  In the frozen 200-step RTX 2060 Image (`Imagenette2-160`) + Video
  (`UCF101-subset`) JEPA pilot (`bench_vwp_v1.py`), composite score improved
  `47.32 -> 51.13 (+3.81)` (`Img 42.0%`, `UCF 37.9%`, `L/R 67.7%`, `EffR 2.93%`).
- **`preset="zero_shot"` (VWP G3 — Step-0 winner)**:
  Same V1 + orthogonal backbone with symmetric `gate_bias=0.4` and direct
  noise-free V1 descriptor routing in `grouper.key_proj` (Step-0 composite
  `44.30 -> 46.01`, beating 200-step random baseline at Step 0 on Image/UCF/AoT).
- **Limits**: Verified on CPU (`tests/test_vision_wp.py`) and single-seed
  200-step RTX 2060 development benchmarks; multi-seed and long-horizon
  pretraining gains remain to be confirmed.

