# Dialogue SFT plumbing (v1)

This implements input/loss contracts, not a trained dialogue model. Actual SFT
quality, CUDA precision and task retention are unverified.

## Cache-free masks

`model(input_ids, target_ids, attention_mask=mask)` accepts a `[B,L]` bool or
strict 0/1 mask; each row must contain a valid token. It passes validity through
the recursive body and auxiliary losses, then masks invalid targets to `-100`.
Caller `-100` targets remain ignored. An entirely ignored target batch has zero
LM loss with a gradient path. Auxiliary losses still apply if requested.
Use right-padding from `collate_sft_batch`; holes do not represent packed
independent conversations or reset recurrent state. Separate examples are rows.

Common trailing padding is removed before body **and head** computation and zero
logits restored afterward. This avoids padding-only changes in kernel tiling.
Exact comparisons of stochastic SIGReg require the same RNG state; training
dropout and different batch composition are not bit-exact contracts. With
`last_token_only`, the physical final column is returned (zero if common padding),
not an automatic per-row gather of the last valid token.

`attention_mask` is cache-free only. Streaming rejects it (including when also
passing `valid_mask`); use the existing bool `valid_mask` for cache/prefill/step.

## Explicit vocabulary migration

```python
from hnets import migrate_model_control_tokens, encode_dialogue_turns, collate_sft_batch
migrated = migrate_model_control_tokens(model)  # independent copy, vocab 263
x, y, mask = collate_sft_batch([
    encode_dialogue_turns([('user', '안녕'), ('assistant', '반가워')])])
out = migrated(x, y, attention_mask=mask)
```

Version `CONTROL_VERSION=1`: bytes 0..255, BOS 256, MASK 257 remain unchanged.
System/user/assistant/obs role IDs are 258/259/260/261; EOT is 262. The read-only
`CONTROL_IDS` mapping exposes names. No sensor/action payload enters this vocab.

Migration copies the model, preserves every non-vocabulary tensor and old
embedding/head row bit-for-bit, normal-initializes only new embedding rows, and
zeros only new head rows. No WP pass or non-strict load occurs. It requires
canonical BOS/MASK and `258 <= old_vocab < target_vocab` with target >=263;
repeat/shrink is rejected. Old raw logits remain identical on tested CPU byte
inputs; full softmax probabilities change because vocabulary size increases.

Run migration before building sessions/optimizers; discard old caches, rebuild
optimizer parameter groups and save the migrated config with its state dict.
The returned copy temporarily doubles model storage; this task does not migrate
optimizer states or rewrite checkpoints on disk. Preserve the original checkpoint.

Priors map controls to a special non-continuation class. Engram contributions
spanning controls are suppressed; UTF-8 streaming continuation state resets on
controls. Existing 258-entry LUT buffers keep their checkpoint shape.

## Turn encoding and generation

`encode_dialogue_turns` returns 1D long input/target and bool validity tensors.
It builds BOS + role + UTF-8 bytes + EOT per turn and shifts targets **once**.
Only assistant response bytes and its EOT are supervised at the preceding input
position. Role markers/system/user/obs targets are `-100`; empty assistant text
still supervises EOT. Text resembling token names is encoded as raw bytes and
cannot inject role IDs. `collate_sft_batch` right-pads with MASK/-100/False.
Do not shift these targets again. Move the resulting tensors to the model device.

`generate` defaults to UTF-8-safe bytes only. `allow_control_ids=[262]` explicitly
allows installed IDs >=258 at character boundaries only. Controls reset the DFA;
BOS and MASK are never allowed through this option. Controls require
`utf8_safe=True`. A valid incomplete prompt cannot emit a control mid-character,
even if the remaining budget is too short to finish it; the budget may still end
with an incomplete byte sequence. Existing byte-only short-budget behavior is
unchanged when no controls are requested.

`stop_token_ids=[262]` requires batch size 1; the emitted stop remains in returned
IDs. In UTF-8-safe mode special stop IDs must also be explicitly allowed. Byte
stop IDs are supported too. No per-row padding/finished-row protocol is implied.
With `utf8_safe=False` and no control list, the legacy unconstrained path remains.
