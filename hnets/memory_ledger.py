"""Torch-free canonical memory and receipt-backed task lifecycle (schema v1)."""
from dataclasses import dataclass, field, fields, replace
import json
import os
from pathlib import Path
import re
import tempfile
import time
from types import MappingProxyType
from typing import Mapping, Optional

_SCOPES = ('user', 'project', 'session')
_MEMORY_STATES = ('active', 'superseded', 'cancelled')
_TASK_STATES = ('intent', 'confirmed', 'scheduled', 'completed', 'failed', 'cancelled')
_TERMINAL = ('completed', 'failed', 'cancelled')
_DELETE_LIMITS = ('External backups are outside this local store.',
                  'External systems and live session states require separate reset/deletion.',
                  'Trained model weights are not erased by local record deletion.')
_AUDIT_REASONS = ('', 'user-request', 'privacy', 'correction', 'retention', 'provided')


def _text(value, name, *, empty=False):
    if not isinstance(value, str) or (not empty and not value.strip()):
        raise ValueError(f'{name} must be text' + ('' if empty else ' and nonempty'))
    return value


def _stamp(value, name, *, optional=False):
    if value is None and optional: return value
    if type(value) is not int or value < 0: raise ValueError(f'{name} must be a nonnegative integer')
    return value


def _now():
    return time.time_ns() // 1_000_000


def _atomic_json(path, payload):
    path = Path(path)
    # Encode first: serialization failure cannot damage an existing file.
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix='.' + path.name + '-', suffix='.tmp', delete=False) as stream:
            temp = Path(stream.name)
            stream.write(data); stream.flush(); os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None and temp.exists(): temp.unlink()


def _read_json(path, kind, keys):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(data, dict) or set(data) != set(keys) | {'version', 'kind'}:
        raise ValueError('invalid ledger JSON schema')
    if type(data['version']) is not int or data['version'] != 1 or data['kind'] != kind:
        raise ValueError('unsupported ledger kind/version')
    return data


@dataclass(frozen=True)
class Provenance:
    speaker: str
    fact_kind: str
    epistemic: str
    observed_at: int
    source_ref: str = ''

    def __post_init__(self):
        if self.speaker not in ('user', 'system', 'tool', 'assistant', 'external'): raise ValueError('invalid speaker')
        if self.fact_kind not in ('preference', 'fact', 'observation', 'hypothesis', 'procedure'): raise ValueError('invalid fact_kind')
        if self.epistemic not in ('direct', 'inferred'): raise ValueError('invalid epistemic')
        if self.speaker == 'assistant' and self.epistemic == 'direct': raise ValueError('assistant statements cannot be direct facts')
        _stamp(self.observed_at, 'observed_at'); _text(self.source_ref, 'source_ref', empty=True)


@dataclass(frozen=True)
class MemoryRecord:
    record_id: str
    text: str
    scope: str
    namespace: str
    provenance: Provenance
    status: str = 'active'
    valid_from: Optional[int] = None
    valid_to: Optional[int] = None
    supersedes: Optional[str] = None
    superseded_by: Optional[str] = None
    entities: tuple[str, ...] = ()
    structured: Mapping[str, str] = field(default_factory=dict)
    ttl_tier: str = 'medium'

    def __post_init__(self):
        for name in ('record_id', 'text', 'namespace'): _text(getattr(self, name), name)
        if self.scope not in _SCOPES or self.status not in _MEMORY_STATES: raise ValueError('invalid memory scope/status')
        if not isinstance(self.provenance, Provenance): raise ValueError('Provenance required')
        _stamp(self.valid_from, 'valid_from', optional=True); _stamp(self.valid_to, 'valid_to', optional=True)
        if self.valid_from is not None and self.valid_to is not None and self.valid_from > self.valid_to: raise ValueError('invalid validity window')
        for name in ('supersedes', 'superseded_by'):
            value = getattr(self, name)
            if value is not None:
                _text(value, name)
                if value == self.record_id: raise ValueError('memory cannot supersede itself')
        if self.status == 'superseded' and self.superseded_by is None: raise ValueError('superseded record requires superseded_by')
        if self.status != 'superseded' and self.superseded_by is not None: raise ValueError('only superseded records have successors')
        if not isinstance(self.entities, (tuple, list)) or any(not isinstance(v, str) or not v.strip() for v in self.entities): raise ValueError('entities must be text tags')
        object.__setattr__(self, 'entities', tuple(self.entities))
        if not isinstance(self.structured, Mapping): raise ValueError('structured must be a string mapping')
        tags = dict(self.structured)
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in tags.items()): raise ValueError('structured requires string keys/values')
        object.__setattr__(self, 'structured', MappingProxyType(tags))
        if self.ttl_tier not in ('permanent', 'medium', 'short'): raise ValueError('invalid ttl_tier')


@dataclass(frozen=True)
class SearchHit:
    record: MemoryRecord
    score: float


@dataclass(frozen=True)
class DeletionReport:
    deleted_ids: tuple[str, ...]
    deleted_at: int
    index_rebuilt: bool = True
    requires_session_state_reset: bool = True
    limitations: tuple[str, ...] = _DELETE_LIMITS

    @property
    def deleted_count(self): return len(self.deleted_ids)


def _features(text):
    words = frozenset(re.findall(r'\w+', text.casefold(), flags=re.UNICODE))
    return (words, *(frozenset(w[i:i+n] for w in words for i in range(len(w)-n+1)) for n in (2, 3)))


def _memory_payload(record):
    out = {f.name: getattr(record, f.name) for f in fields(MemoryRecord)}
    out['structured'] = dict(record.structured)
    out['provenance'] = {f.name: getattr(record.provenance, f.name) for f in fields(Provenance)}
    return out


class MemoryLedger:
    version = 1
    index_version = 1

    def __init__(self, *, ephemeral_session: bool = False):
        if type(ephemeral_session) is not bool: raise ValueError('ephemeral_session must be bool')
        self.ephemeral_session = ephemeral_session
        self._records = {}; self._index = {}; self._audit = []

    @property
    def audit_log(self): return tuple(self._audit)

    def _guard(self, scope):
        if self.ephemeral_session and scope in ('user', 'project'): raise PermissionError('ephemeral session cannot mutate durable scopes')

    def add(self, record: Optional[MemoryRecord] = None, **values) -> MemoryRecord:
        if record is None: record = MemoryRecord(**values)
        elif not isinstance(record, MemoryRecord) or values: raise ValueError('provide MemoryRecord or record fields')
        self._guard(record.scope)
        if record.record_id in self._records: raise ValueError('duplicate record_id')
        self._records[record.record_id] = record; self.rebuild_index()
        return record

    def get(self, record_id: str) -> MemoryRecord: return self._records[record_id]

    def supersede(self, old_record_id: str, *, new_record_id: str, text: str, provenance: Provenance,
                  valid_from: Optional[int] = None, valid_to: Optional[int] = None,
                  scope: Optional[str] = None, namespace: Optional[str] = None,
                  entities=None, structured=None, ttl_tier=None) -> MemoryRecord:
        old = self.get(old_record_id); self._guard(old.scope)
        if old.status != 'active': raise ValueError('only active records can be superseded')
        if new_record_id in self._records: raise ValueError('duplicate record_id')
        new = MemoryRecord(new_record_id, text, old.scope if scope is None else scope,
                           old.namespace if namespace is None else namespace, provenance,
                           valid_from=valid_from, valid_to=valid_to, supersedes=old_record_id,
                           entities=old.entities if entities is None else entities,
                           structured={} if structured is None else structured,
                           ttl_tier=old.ttl_tier if ttl_tier is None else ttl_tier)
        self._guard(new.scope)
        prior = replace(old, status='superseded', superseded_by=new_record_id,
                        valid_to=valid_from if valid_from is not None and old.valid_to is None else old.valid_to)
        # Both validated replacements are ready before changing the canonical map.
        self._records[old_record_id] = prior; self._records[new_record_id] = new
        self.rebuild_index(); return new

    def cancel(self, record_id: str, *, at: Optional[int] = None, reason: str = '') -> MemoryRecord:
        old = self.get(record_id); self._guard(old.scope)
        if old.status != 'active': raise ValueError('only active records can be cancelled')
        _text(reason, 'reason', empty=True); _stamp(at, 'at', optional=True)
        tags = dict(old.structured)
        if reason: tags['cancellation_reason'] = reason
        new = replace(old, status='cancelled', valid_to=old.valid_to if at is None else at, structured=tags)
        self._records[record_id] = new; self.rebuild_index(); return new

    def rebuild_index(self) -> None:
        index = {}
        for record in self._records.values():
            texts = [record.text, *record.entities, *record.structured.keys(), *record.structured.values()]
            # Correction cues are derived from extant same-namespace predecessors,
            # never inserted into canonical new text or persisted as copied aliases.
            seen = {record.record_id}; prior_id = record.supersedes
            while prior_id in self._records and prior_id not in seen:
                seen.add(prior_id); prior = self._records[prior_id]
                if (prior.scope, prior.namespace) != (record.scope, record.namespace): break
                texts.append(prior.text); prior_id = prior.supersedes
            index[record.record_id] = _features(' '.join(texts))
        self._index = index

    def search(self, query: str, *, scope: Optional[str] = None, namespace: Optional[str] = None,
               include_user_scope: bool = True, as_of: Optional[int] = None,
               include_history: bool = False, epistemic: Optional[str] = None, top_k: int = 5) -> list[SearchHit]:
        _text(query, 'query', empty=True); _stamp(as_of, 'as_of', optional=True)
        if scope is not None and scope not in _SCOPES: raise ValueError('invalid scope')
        if namespace is not None: _text(namespace, 'namespace')
        if epistemic is not None and epistemic not in ('direct', 'inferred'): raise ValueError('invalid epistemic')
        if type(top_k) is not int or top_k < 0: raise ValueError('top_k must be nonnegative integer')
        if type(include_user_scope) is not bool or type(include_history) is not bool: raise ValueError('search policy flags must be bool')
        wanted_scope = scope
        if wanted_scope is None and namespace is not None:
            prefix = namespace.partition(':')[0]
            wanted_scope = prefix if prefix in _SCOPES else None
        q = _features(query); hits = []
        if not any(q) or top_k == 0: return hits
        for record in self._records.values():
            own = (wanted_scope is None or record.scope == wanted_scope) and (namespace is None or record.namespace == namespace)
            common = include_user_scope and wanted_scope in ('project', 'session') and record.scope == 'user'
            if not own and not common: continue
            if not include_history and record.status != 'active': continue
            if epistemic is not None and record.provenance.epistemic != epistemic: continue
            if as_of is not None and ((record.valid_from is not None and as_of < record.valid_from) or
                                      (record.valid_to is not None and as_of >= record.valid_to)): continue
            feats = self._index[record.record_id]
            score = sum(w * len(a & b) / max(1, len(a)) for w, a, b in zip((3., .7, 1.), q, feats))
            if score > 0: hits.append(SearchHit(record, score))
        return sorted(hits, key=lambda hit: (-hit.score, hit.record.record_id))[:top_k]

    def delete(self, *, record_ids=None, entity=None, scope=None, namespace=None, reason: str = '') -> DeletionReport:
        if all(v is None for v in (record_ids, entity, scope, namespace)): raise ValueError('explicit deletion selector required')
        if scope is not None and scope not in _SCOPES: raise ValueError('invalid scope')
        if namespace is not None: _text(namespace, 'namespace')
        if entity is not None: _text(entity, 'entity')
        _text(reason, 'reason', empty=True)
        ids = None
        if record_ids is not None:
            if isinstance(record_ids, str): raise ValueError('record_ids must be a collection, not text')
            ids = set(record_ids)
            for ident in ids: _text(ident, 'record_id')
        selected = sorted(r.record_id for r in self._records.values()
                          if (ids is None or r.record_id in ids) and (entity is None or entity in r.entities)
                          and (scope is None or r.scope == scope) and (namespace is None or r.namespace == namespace))
        for ident in selected: self._guard(self._records[ident].scope)
        for ident in selected: del self._records[ident]
        self.rebuild_index(); now = _now()
        # Never retain arbitrary reason text: it can itself contain deleted data.
        label = reason if reason in _AUDIT_REASONS else 'provided'
        self._audit.append(MappingProxyType(dict(deleted_ids=tuple(selected), deleted_count=len(selected),
                                                deleted_at=now, scope=scope, namespace=namespace, reason=label)))
        return DeletionReport(tuple(selected), now)

    def save(self, path) -> None:
        _atomic_json(path, dict(version=1, kind='memory', ephemeral_session=self.ephemeral_session,
                               records=[_memory_payload(r) for r in self._records.values()],
                               audit_log=[dict(a) for a in self._audit]))

    @classmethod
    def load(cls, path, *, ephemeral_session: bool = False):
        data = _read_json(path, 'memory', ('ephemeral_session', 'records', 'audit_log'))
        if type(data['ephemeral_session']) is not bool or type(ephemeral_session) is not bool: raise ValueError('invalid ephemeral policy')
        ledger = cls(ephemeral_session=ephemeral_session or data['ephemeral_session'])
        if not isinstance(data['records'], list) or not isinstance(data['audit_log'], list): raise ValueError('invalid memory collections')
        names = {f.name for f in fields(MemoryRecord)}
        provenance_names = {f.name for f in fields(Provenance)}
        for values in data['records']:
            if not isinstance(values, dict) or set(values) != names: raise ValueError('invalid memory record schema')
            p = values['provenance']
            if not isinstance(p, dict) or set(p) != provenance_names: raise ValueError('invalid provenance schema')
            record = MemoryRecord(**{**values, 'provenance': Provenance(**p)})
            if record.record_id in ledger._records: raise ValueError('duplicate record_id')
            ledger._records[record.record_id] = record
        for audit in data['audit_log']:
            if not isinstance(audit, dict) or set(audit) != {'deleted_ids','deleted_count','deleted_at','scope','namespace','reason'}: raise ValueError('invalid deletion audit schema')
            if not isinstance(audit['deleted_ids'], list): raise ValueError('invalid deleted_ids')
            for ident in audit['deleted_ids']: _text(ident, 'deleted_id')
            if type(audit['deleted_count']) is not int or audit['deleted_count'] != len(audit['deleted_ids']): raise ValueError('invalid deleted_count')
            _stamp(audit['deleted_at'], 'deleted_at')
            if audit['scope'] is not None and audit['scope'] not in _SCOPES: raise ValueError('invalid audit scope')
            if audit['namespace'] is not None: _text(audit['namespace'], 'namespace')
            if audit['reason'] not in _AUDIT_REASONS: raise ValueError('invalid sanitized reason')
            ledger._audit.append(MappingProxyType({**audit, 'deleted_ids': tuple(audit['deleted_ids'])}))
        ledger.rebuild_index(); return ledger


@dataclass(frozen=True)
class TaskRecord:
    task_id: str
    text: str
    namespace: str
    status: str
    created_at: int
    updated_at: int
    receipt_id: str = ''
    scheduled_for: Optional[int] = None
    result: str = ''

    def __post_init__(self):
        for name in ('task_id', 'text', 'namespace'): _text(getattr(self, name), name)
        _text(self.receipt_id, 'receipt_id', empty=True); _text(self.result, 'result', empty=True)
        if self.status not in _TASK_STATES: raise ValueError('invalid task status')
        _stamp(self.created_at, 'created_at'); _stamp(self.updated_at, 'updated_at'); _stamp(self.scheduled_for, 'scheduled_for', optional=True)
        if self.updated_at < self.created_at: raise ValueError('task time moved backwards')
        if self.status == 'scheduled' and not self.receipt_id.strip(): raise ValueError('scheduled task requires external receipt_id')
        if self.status in ('intent', 'confirmed') and (self.receipt_id or self.scheduled_for is not None): raise ValueError('unscheduled task cannot carry schedule fields')
        if self.status in _TERMINAL and not self.result.strip(): raise ValueError('terminal task requires a result summary')
        if self.status not in _TERMINAL and self.result: raise ValueError('pending task cannot carry a terminal result')
        if self.scheduled_for is not None and not self.receipt_id.strip(): raise ValueError('schedule time requires external receipt_id')


class TaskLedger:
    version = 1

    def __init__(self): self._tasks = {}

    def propose(self, task_id: str, text: str, *, namespace: str = 'default', at: Optional[int] = None) -> TaskRecord:
        if task_id in self._tasks: raise ValueError('duplicate task_id')
        now = _now() if at is None else _stamp(at, 'at')
        task = TaskRecord(task_id, text, namespace, 'intent', now, now)
        self._tasks[task_id] = task; return task

    def get(self, task_id: str) -> TaskRecord: return self._tasks[task_id]

    def _transition(self, task_id, status, allowed, at, **values):
        task = self.get(task_id)
        if task.status not in allowed: raise ValueError(f'invalid task transition: {task.status} -> {status}')
        now = _now() if at is None else _stamp(at, 'at')
        if now < task.updated_at: raise ValueError('task time moved backwards')
        new = replace(task, status=status, updated_at=now, **values)
        self._tasks[task_id] = new; return new

    def confirm(self, task_id: str, *, at: Optional[int] = None) -> TaskRecord:
        return self._transition(task_id, 'confirmed', ('intent',), at)

    def mark_scheduled(self, task_id: str, *, receipt_id: str, scheduled_for: Optional[int] = None,
                       at: Optional[int] = None) -> TaskRecord:
        _text(receipt_id, 'receipt_id')
        return self._transition(task_id, 'scheduled', ('confirmed',), at, receipt_id=receipt_id, scheduled_for=scheduled_for)

    def complete(self, task_id: str, *, result: str, at: Optional[int] = None) -> TaskRecord:
        _text(result, 'result')
        return self._transition(task_id, 'completed', ('confirmed','scheduled'), at, result=result)

    def fail(self, task_id: str, *, error: str, at: Optional[int] = None) -> TaskRecord:
        _text(error, 'error')
        return self._transition(task_id, 'failed', ('confirmed','scheduled'), at, result=error)

    def cancel(self, task_id: str, *, reason: str = '', at: Optional[int] = None) -> TaskRecord:
        _text(reason, 'reason', empty=True)
        return self._transition(task_id, 'cancelled', ('intent','confirmed','scheduled'), at, result=reason or 'cancelled')

    def list_tasks(self, status=None, namespace=None) -> list[TaskRecord]:
        if status is not None and status not in _TASK_STATES: raise ValueError('invalid task status')
        if namespace is not None: _text(namespace, 'namespace')
        return sorted((t for t in self._tasks.values() if (status is None or t.status == status)
                       and (namespace is None or t.namespace == namespace)), key=lambda t: t.task_id)

    def save(self, path) -> None:
        _atomic_json(path, dict(version=1, kind='tasks', records=[{f.name: getattr(t,f.name) for f in fields(TaskRecord)} for t in self.list_tasks()]))

    @classmethod
    def load(cls, path):
        data = _read_json(path, 'tasks', ('records',)); ledger = cls()
        if not isinstance(data['records'], list): raise ValueError('invalid task records')
        names = {f.name for f in fields(TaskRecord)}
        for values in data['records']:
            if not isinstance(values, dict) or set(values) != names: raise ValueError('invalid task record schema')
            task = TaskRecord(**values)
            if task.task_id in ledger._tasks: raise ValueError('duplicate task_id')
            ledger._tasks[task.task_id] = task
        return ledger
