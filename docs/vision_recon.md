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
