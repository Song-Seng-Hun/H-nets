# EDIT-M1: runtime knowledge/term patches

An opt-in outer-logit layer for single facts, proper names and terminology.
It does not train or mutate the LM, teach skills, perform retrieval reasoning,
or establish multi-hop knowledge. Real 150M checkpoint/GPU quality is unverified.

## Example

```python
from hnets import EditRecord, KnowledgeEditLayer, extract_hidden_key

layer = KnowledgeEditLayer(model_dim=model.embed.embedding_dim)
layer.add_edit(EditRecord(
    edit_id='boss-name', trigger_bytes='보스: '.encode('utf-8'),
    target_bytes='라단'.encode('utf-8'), alpha=12.,
    metadata={'source': 'patch-1.2'}))
output_ids = model.generate(prompt_ids, max_new_tokens=24, edit_layer=layer,
                            use_cache=True, utf8_safe=True)

# Optional hidden key: take it at the exact trigger position.
key = extract_hidden_key(model, trigger_prompt_ids, use_cache=True)
layer.upsert_edit(EditRecord('boss-name', '보스: '.encode(), '라단'.encode(),
                            key_vector=key, min_cosine=.7))
layer.save('local-edits.json')
restored = KnowledgeEditLayer.load('local-edits.json')
layer.remove_edit('boss-name')
layer.clear()
```

`add_edit`/`upsert_edit` accept an `EditRecord`, a positional edit ID plus fields,
or keyword record fields. Duplicate add fails; upsert is a complete replacement.
`remove_edit` returns whether a record existed; `get_edit` raises KeyError if
missing. `list_edits` orders by latest insertion/upsert revision. `stats` reports
counts/budgets/revision and `needs_hidden`. Serialize edits with inference calls
in the host; there is no background worker or concurrent-edit protocol.

## Byte matching and deterministic conflicts

Every record requires valid, nonempty UTF-8 trigger/target bytes. At step `j=0`,
the entire trigger must be the context suffix. At `0<j<len(target)`, the entire
`trigger + target[:j]` must be the suffix. Partial UTF-8 target prefixes are
intentional: the next byte completes the same multi-byte word. No modulo/cast
of IDs occurs, so IDs >=256 cannot alias bytes or be crossed by a match.
A control immediately before an otherwise exact suffix does not prevent it.

Exactly one record wins per row: highest priority, then longest matched prefix
(`len(trigger)+j`), then newest insertion/upsert revision. The winner adds alpha
to target[j]. At entry only, old_bytes[0] receives -beta if it differs from the
target's first byte. No later deprecated-prefix suppression is implied. The
input logits are never mutated; no match returns the same tensor; a match
creates one clone for all rows. This is a boost, not an unconditional override:
competing logits, generation budget, UTF-8 DFA and stop policy still apply.

Keys are owned CPU FP32 unit vectors (normalization tolerance 1e-6); public key
access returns a clone. Frozen records and read-only metadata prevent normal
caller mutation. Keyed layers require floating hidden `[B,D]` or `[B,1,D]`, even
during continuation; first keyed insertion infers D when model_dim is omitted.
The inferred/configured dimension persists after clear; use a new layer for a
different model. Missing/different hidden dimensions fail clearly; nonfinite or
zero entry hidden does not activate a keyed record.

Cosine >= min_cosine gates **entry only**, with a constant alpha boost.
Exact `trigger+target[:j]` continuation ignores the moved hidden vector. The
layer is stateless: it does not prove that it previously emitted that prefix.
A caller-supplied exact continuation prefix also continues. Lexical/key
matching is not an authorization or prompt-injection security boundary.

## Native hooks

`return_hidden=True` on forward/forward_stream/prefill/step returns the exact
pre-lm_head hidden matching logits time length, with zero padded tail. Defaults
do not add hidden entries or allocate hidden copies. `last_token_only=True`
returns `[B,1,D]`; the existing physical-last-column policy remains.

`generate(edit_layer=layer)` calls the layer immediately before UTF-8/min-p
sampling. Lexical-only tables do not request hidden; keyed tables do. The edit
runs outside central CUDA Graph capture and never changes cached central state.
`allow_control_ids`/`stop_token_ids` retain their existing contracts. Actual CUDA
graph replay with edits has not been tested in this CPU-only task.

Default calls were compared bit-for-bit against pre-task source on CPU, including
forward losses, prefill, step and both generation paths. There is no added model
kernel/tensor computation when disabled; Python branch overhead was not timed.

## Budgets, persistence and limits

Default limits: 1024 records, 4 MiB accounted storage; not an 8 GB statistical
table. `memory_bytes()` estimates owned payload plus Python object/container
overhead, including FP32 keys and metadata. It is not process RSS or exact CUDA
allocator accounting. Table scaffolding, temporary clones and JSON parser
allocations are not part of this per-record estimate. Budget failures do not
replace a record or advance revision. CRUD changes take effect immediately.

Save/load uses version-1 JSON only, UTF-8 text, hex byte strings, float key lists,
and provenance metadata; no pickle execution. Unknown schema/version, duplicate
IDs, invalid values and budget excess fail. File limits never increase caller
budgets. `load(path, max_records=..., max_bytes=...)` supplies explicit limits;
input JSON is capped at 16x max_bytes for decimal/hex expansion. Save preserves
tie ordering; keys already unit-normalized retain their FP32 bits on roundtrip.
Save writes the requested path directly; the host owns backup/atomic-file policy.

Small tables are CPU-scanned by suffix; context transfer is bounded by the
largest trigger+partial-target length. Hidden gates transfer relevant vectors
to CPU. Large/long-record latency, GPU synchronization cost, real factual
specificity and downstream memory quality are unmeasured. Capture keys again
after changing model weights or representation; a key is not portable evidence
of semantic equivalence across models. Use explicit provenance and review edits.
