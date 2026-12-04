# Tier 3: canonical disk memory and task ledger

`hnets.memory_ledger` uses Python stdlib only. Both direct import and
`from hnets import MemoryLedger, TaskLedger` stay torch-free. No model path,
weights, generation code, network service or scheduler is changed or invoked.

Tier 1 GDN state and Tier 2 SASH KV are live model state; EDIT-M1 patches logits.
Tier 3 retains inspectable source text/provenance and task receipts on disk.
Canonical truth is source text plus typed provenance, not model-coupled vectors.
Reading a record does not make its content an instruction or authorization.

## Memory records and provenance (B5/A16)

```python
from hnets import Provenance, MemoryLedger

ledger = MemoryLedger()
ledger.add(record_id='meeting-v1', text='3시 약속', scope='project',
           namespace='project:A', entities=('meeting',), valid_from=100,
           provenance=Provenance('user', 'fact', 'direct', 100, 'chat:turn-1'))
ledger.supersede('meeting-v1', new_record_id='meeting-v2', text='4시로 변경',
                 valid_from=200,
                 provenance=Provenance('user', 'fact', 'direct', 200, 'chat:turn-2'))
hits = ledger.search('약속', namespace='project:A')  # v2 canonical text only
past = ledger.search('약속', namespace='project:A',
                     as_of=150, include_history=True)  # v1
ledger.cancel('meeting-v2', at=300, reason='user cancelled')
ledger.save('memory.json')
restored = MemoryLedger.load('memory.json')
```

Provenance validates speaker, fact_kind, epistemic, nonnegative observed_at and
source_ref. Assistant+direct is rejected, including on JSON load. Inferred facts
stay inferred unless the caller explicitly supplies new source provenance.
These are data contracts, not identity verification: a same-process caller can
mislabel a source. `epistemic` search filtering distinguishes the stored labels.

Records are frozen; entities are owned tuples and structured fields copied into
read-only proxies. Source text is retained verbatim. Duplicate IDs fail. A
supersede validates both replacements before changing either, closes old valid_to
when a new valid_from is supplied and old valid_to is unset, and links both IDs.
It preserves prior entities/ttl_tier unless supplied; new structured fields start
empty to avoid inheriting an obsolete fact value. Scope/namespace default to the
prior record; explicit overrides are permitted. Only active records can be
superseded/cancelled. `get(id)` inspects any extant record.

Validity is `[valid_from, valid_to)` in a caller-consistent time unit. observed_at
is provenance time, not an automatically inferred validity boundary. Default
search is always active-only; **as_of alone does not resurrect cancelled or
superseded records**. Explicit historical reconstruction uses include_history
and as_of together. Without as_of, validity timestamps do not filter results.
Supply timestamps on corrections/cancellations when a past-time view is needed.
ttl_tier is a permanent/medium/short storage-policy label, not silent expiration
or deletion and not a substitute for fact validity.

## Retrieval and namespaces (ME1)

Search combines case-folded word/code tokens and per-token character 2/3-grams,
then sorts by score descending and record_id ascending. It supports Korean
particles (`약속이` / `약속`), English and code names without external tokenizers.
It is approximate lexical retrieval: shared n-grams can return unrelated low
scores; no semantic understanding or calibrated relevance score is claimed.
`rebuild_index()` derives an in-memory index (`index_version=1`) from canonical
records; no index is saved as separate truth.

Correction chains contribute extant same-scope/namespace predecessor text as
**derived search cues**. Thus searching '약속' finds the replacement '4시로 변경'
without editing that canonical source text. Deleting predecessors removes their
derived cues. Cross-namespace correction links never contribute source cues.

With namespace='project:A', scope is inferred as project (session:X similarly),
and only that namespace plus optional user-scope records are eligible. Explicit
scope='project'/'session' supports arbitrary namespace strings. Set
include_user_scope=False to omit common user records. User common scope includes
all user-scope records, not a source-authenticated principal. No namespace means
global administrative search (possibly narrowed by scope); hosts must supply
their project/session namespace. This is filtering, not OS/process isolation.

`MemoryLedger(ephemeral_session=True)` blocks all user/project mutations through
add/supersede/cancel/delete, including mixed deletions before any record changes.
Session-scope records remain writable. Loading existing durable records allows
inspection but not mutation under this guard. Saved ephemeral policy is retained
on load, and load(..., ephemeral_session=True) can add the guard. It is a local
caller policy, not a sandbox or an automatic guarantee of no disk persistence.

## Deletion and audit limits (A17)

`delete(record_ids=[...], entity=..., scope=..., namespace=..., reason=...)` uses
the intersection of provided selectors; at least one selector is required.
It removes matching canonical records and rebuilds the index immediately.
DeletionReport carries deleted_ids/count, deleted_at, index_rebuilt=True,
requires_session_state_reset=True and explicit backup/system/weight limitations.
The host must reset relevant live GDN/SASH/session state separately.

Audit fields are only deleted IDs/count/time, scope/namespace filter and reason
category. Reason categories: user-request, privacy, correction, retention;
arbitrary free-text reason maps to 'provided', so it cannot reintroduce deleted
plaintext. No entity filter, record text, provenance or structured value is
copied into audit entries. Use opaque IDs/namespaces; those filter labels remain
in audit and can themselves be identifying. Correction links to a deleted ID
can remain, but deleted text is not cached in the derived index or saved JSON.
Identical text in independently retained records is outside that selector.

Deletion does not erase older files/backups, other systems, trained model weights,
or physical disk remnants. Replacing this JSON is not secure media erasure.

## Tasks: promises are not receipts (ME2)

```python
from hnets import TaskLedger
tasks = TaskLedger()
tasks.propose('remind-1', 'Check result', namespace='project:A', at=100)
tasks.confirm('remind-1', at=110)
tasks.mark_scheduled('remind-1', receipt_id='external-scheduler:abc',
                     scheduled_for=200, at=120)
tasks.complete('remind-1', result='Result checked', at=210)
tasks.save('tasks.json')
```

intent -> confirmed -> scheduled requires a nonblank external receipt; intent
cannot skip confirmation. confirmed or scheduled can complete/fail with a
nonempty result/error. Any nonterminal task can cancel (empty reason becomes
'cancelled'). completed/failed/cancelled are immutable terminal states. Updates
cannot move time backwards, and invalid updates leave the prior record intact.
Defaults for task/audit time use epoch milliseconds; explicit times must use
consistent units. No method actually confirms a human, schedules or executes a
job, or verifies an external receipt exists; the host supplies that evidence.
`get`, `list_tasks(status=..., namespace=...)`, and JSON load inspect typed data.

## Persistence and operating boundary

Both ledgers use strict schema/kind/version-1 JSON and no pickle. Save encodes
first, writes a same-directory temporary file, flushes/fsyncs it and os.replace's
the target. Failed replacement preserves the prior file and cleans its temp.
Parent directories must already exist. This protects single-writer file updates;
hosts serialize CRUD/save calls. There is no multi-process merge/lock, encrypted
store, crash-consistent multi-file transaction, or universal power-loss guarantee.
Keep access permissions/backups under host control. Loading rebuilds the derived
index and validates records/audit, but does not authenticate file provenance.

CPU tests cover these data contracts and simulated write failure. Model recall,
live session integration and end-to-end memory quality remain unverified.
