# Vision JEPA + SIGReg (opt-in)

JEPA-inspired self-supervised latent prediction over HiT compressed slots. This
is the local architecture contract, not a full reproduction of a particular
paper. No pixel reconstruction decoder, pretrained download or text-LM surgery
is involved. Semantic quality, downstream linear-probe results and GPU cost are
unverified until the separate Imagenette/RTX 2060 evaluation.

## Training and visualization API

```python
import torch
from hnets.vision_hit import VisionHiTConfig
from hnets import VisionJEPAConfig, VisionJEPAModel, group_boundary_mask

vision_cfg = VisionHiTConfig(img_size=128, encoder_downsample='pixelunshuffle',
    grouping_mode='dynamic_merge', grouping_spatial_scale=2.,
    grouping_spatial_decay=.25)
ssl_cfg = VisionJEPAConfig(predictor_dim=256, predictor_heads=4,
    predictor_depth=2, ssl_dim=128, sigreg_num_slices=64,
    sigreg_weight=.1, aux_weight=.01, ema_momentum=.996)
model = VisionJEPAModel(vision_cfg, ssl_cfg).to(device).train()
mask_rng = torch.Generator().manual_seed(123)

optimizer.zero_grad(set_to_none=True)
loss, metrics = model(images, generator=mask_rng)
loss.backward()
optimizer.step()
model.update_ema()  # only after an actual successful optimizer update

# Diagnostic path returns live tensors/caches, unlike ordinary scalar logging.
loss, metrics, outputs = model.forward_with_outputs(images, generator=mask_rng)
if outputs['student_cache'].group_ids is not None:
    patch_edges = group_boundary_mask(outputs['student_cache'].group_ids,
                                      outputs['student_cache'].grid_lv1)
```

Use grouping_mode='fixed' for the other arm. Existing image/patch/window geometry
constraints remain; the config above resizes inputs to 128x128, not raw 160x160.
The wrapper validates floating `[B,C,img_size,img_size]` single-frame inputs and
t_patch=1. It creates fresh student/teacher encoders; no existing checkpoint is
rewritten. For a warm-start encoder, load the student explicitly then synchronize
the teacher with update_ema(momentum=0) before starting the comparison. Keep the
new predictor/SSL head initialization and tuning budget explicit.

forward returns `(total_loss, metrics)` with detached scalar Tensor metrics:
jepa_loss, sigreg_loss, aux_loss, mask_ratio, total_loss, h1_sigreg_loss. It does not return
Python floats or retain an output packet in that logging dict. For diagnostics,
forward_with_outputs returns `(total_loss, metrics, outputs)` where outputs has
student_packet, student_cache, pred_h1, target_h1, target_mask and student_images.
Those student outputs are live autograd tensors; detach/free them when logging
to avoid retaining training graphs. Standard forward discards this diagnostic
container. State dict includes student, EMA teacher, predictor, SSL head and
SIGReg buffers for resume; persist the caller's RNG/optimizer state separately.

## Information and objective contracts

Target patches are zero-filled in image space **before** student.encode_with_cache.
The predictor receives only `[B,K,d3]` student slots and optional `[B,K,2]`
centroids. It cannot take raw h1/h2 skip features or teacher targets. Learned
mask-token + 2D positional queries cross-attend to K context slots through a
small Transformer stack, then predict all `[B,N1,d1]` patch features. There is no
N1-by-N1 query self-attention or pixel decoder. target_mask is shape-validated
by the predictor; target selection occurs in the wrapper loss, not as a raw
feature input. Predictor forward has no explicit item()/host tensor reads.

The frozen teacher sees the unmasked image under no_grad and temporary eval.
Its Lv1 cache.h1 targets are FP32 layer-normalized over the feature dimension.
SmoothL1 is averaged over masked patches only; its target is detached. Thus
corrupting hidden original pixels must not change student inputs/slots/predictions,
but **can legitimately change teacher targets and loss**. This is target
supervision, not student information leakage. Masked-pixel input gradients are
zero because the student reads zeros and the teacher path has no autograd.

SIGRegLoss is reused from hnets.model. A separate RMSNorm+Linear d3->ssl_dim head
projects flattened B*K slots (default ssl_dim=128). Projection and SIGReg run in
an autocast-disabled FP32 island, including the random-direction matrix multiply.
Existing SIGReg draws random projection directions from the global Torch RNG;
mask-generator state alone does not make the whole loss deterministic. It returns
zero when fewer than four flattened slot observations are available, so the SSL
head has no useful regularizer gradient in that case. The fixed mode's aux loss
is scalar zero; dynamic mode uses cache_s.aux_loss without changing its definition.

`total = jepa + sigreg_weight * sigreg + aux_weight * group_balance`.
Weights must be finite/nonnegative. Predictor dimensions/heads/depth and SSL
dimensions/slices must be positive integers; predictor_dim must divide by heads
and four for the positional embedding. There is no guarantee of collapse-free
or semantic learning merely from finite losses; evaluate downstream behavior.

## Mask sampling

block_patch_mask(B, (H1,W1), ...) returns bool `[B,N1]`, True=hidden target.
It forms a union of num_blocks rectangles with area fraction scale and log-uniform
aspect_ratio, then caps/fills counts. Each row has at least min_masked targets,
at most floor(max_mask_ratio*N1), and at least one visible patch. Infeasible
count bounds or invalid geometry/ranges fail explicitly. Clipping/capping/fill
can fragment rectangle edges; this is a bounded multi-block-inspired sampler,
not a claim of an exact external paper's sampling distribution.

Default sampling uses CPU metadata and copies the final mask to the requested
device. A supplied CPU or device-specific Torch Generator is honored; a device
generator may synchronize when rectangle parameters return to CPU. Pass a seeded
CPU generator to avoid GPU-to-CPU sampling reads. Reusing a generator advances
its stream; reset it for identical masks. A supplied target_mask must be bool,
on the image device, with at least one hidden and one visible patch per row.
Wrapper validation and masked target selection may synchronize; only the
predictor's forward contract excludes explicit item()/CPU reads.

## Teacher / EMA lifecycle

Construction deep-copies the student into a requires_grad=False teacher. Calling
model.train() keeps the teacher in eval; forward temporarily evals the teacher
and restores its previous flag even if a caller explicitly set teacher.train().
The wrapper/student training flag is not changed by forward. Backward never
creates teacher gradients, and forward never updates teacher weights.

Call model.update_ema() after each successful optimizer update (not each gradient-
accumulation microbatch or skipped NaN/AMP update). Momentum defaults to .996 and
must be finite in [0,1]. Momentum 0 copies parameters exactly; 1 keeps parameters.
Structural buffers are copied directly at every update. Standalone
update_ema(student, teacher, momentum) validates all names/shapes/dtypes/devices
and rejects shared parameter/buffer storage before making any write. It is not
an optimizer or a principal/permission boundary. FP32 master parameters with AMP
are recommended; actual RTX 2060 GPU stability remains untested here.

In dynamic mode, cached encoder h2 work/parameters remain for existing optional
skip consumers but do not feed the direct grouped slots; those parameters may
have None gradients in JEPA. Optimizers must tolerate unused parameters. Teacher
encode_with_cache also computes unused deeper outputs while only its h1 is used;
no target-only encoder fast path is added in this new-files-only task. Two
encoders plus predictor/SSL work have real memory/runtime costs to measure.

For downstream linear probes, freeze/use student features (e.g. mean compressed
slots) with explicit train/eval splits and budgets. Keep that probe distinct from
JEPA pretraining loss. Hard group boundaries are diagnostic overlays, not ground-
truth segmentation labels. No GPU training, data download or semantic quality
claim is established by the CPU implementation tests.


## Optional visible Lv1 SIGReg and preserving background slot

VisionJEPAConfig(h1_sigreg_weight=0.0) leaves the old objective and RNG stream
bit-exact. Its h1_sigreg_loss metric is a scalar zero when disabled. Positive
finite weights apply the existing FP32 SIGRegLoss directly to student cache.h1
rows selected by ~target_mask, adding weight * h1_sigreg_loss to total. No extra
parameters/projector are created. Fewer than four visible rows make the existing
SIGReg return zero. The student image is masked before encoding, so this loss
cannot read hidden original pixels; it may backpropagate through the student's
visible-context computation. This is an anti-collapse candidate, not a verified
semantic-quality improvement. Target loss and teacher labels remain unchanged.

For GPU A/B, instantiate VisionHiTConfig(grouping_mode='dynamic_merge',
grouping_bg_sink=True, num_slots=32, n_registers=4, ...) and
VisionJEPAConfig(h1_sigreg_weight=0.1, ...). The last of K slots preserves a
global background summary. Registers participate in Lv3 attention and are
stripped before VisionPacket; the predictor still receives exactly K slots.
EMA includes register parameters; update only after successful optimizer steps.
Keep each option's effect distinguishable under a fixed budget/split/probe.
Ordinary disabled configs create no extra parameters or random draws. See
vision_recon.md for the background load objective and limitations.
