"""EDIT-M1: bounded, training-free byte-logit patches; no weight mutation."""
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import sys
from types import MappingProxyType
from typing import Mapping, Optional
import torch


@dataclass(frozen=True, init=False, eq=False)
class EditRecord:
    edit_id: str
    trigger_bytes: bytes
    target_bytes: bytes
    old_bytes: Optional[bytes]
    alpha: float
    beta: float
    min_cosine: float
    priority: int
    metadata: Mapping[str, str]
    _key_vector: Optional[torch.Tensor] = field(repr=False)

    def __init__(self, edit_id: str, trigger_bytes: bytes, target_bytes: bytes,
                 old_bytes: Optional[bytes] = None, alpha: float = 12., beta: float = 0.,
                 key_vector: Optional[torch.Tensor] = None, min_cosine: float = .5,
                 priority: int = 0, metadata: Optional[Mapping[str, str]] = None):
        if not isinstance(edit_id, str) or not edit_id.strip(): raise ValueError('nonempty edit_id required')
        for name, value in (('trigger_bytes', trigger_bytes), ('target_bytes', target_bytes), ('old_bytes', old_bytes)):
            if value is None and name == 'old_bytes': continue
            if not isinstance(value, bytes) or not value: raise ValueError(f'{name} must be nonempty UTF-8 bytes')
            value.decode('utf-8', errors='strict')
        if not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError('alpha must be finite and positive')
        if not isinstance(beta, (int, float)) or not math.isfinite(beta) or beta < 0:
            raise ValueError('beta must be finite and nonnegative')
        if not isinstance(min_cosine, (int, float)) or not math.isfinite(min_cosine) or not -1 <= min_cosine <= 1:
            raise ValueError('min_cosine must be in [-1,1]')
        if type(priority) is not int: raise ValueError('priority must be integer')
        tags = {} if metadata is None else dict(metadata)
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in tags.items()):
            raise ValueError('metadata requires string keys and values')
        key = None
        if key_vector is not None:
            if not torch.is_tensor(key_vector) or key_vector.ndim != 1 or not key_vector.numel() or not key_vector.is_floating_point():
                raise ValueError('key_vector must be a nonempty 1D floating tensor')
            # A compact owned CPU FP32 copy; public access returns a clone.
            key = key_vector.detach().to(device='cpu', dtype=torch.float32).clone()
            norm = key.norm()
            if not bool(torch.isfinite(key).all()) or not bool(torch.isfinite(norm)) or norm <= 0:
                raise ValueError('key_vector must be finite and nonzero')
            key = key / norm if abs(norm.item() - 1.) > 1e-6 else key
        values = dict(edit_id=edit_id, trigger_bytes=trigger_bytes, target_bytes=target_bytes,
                      old_bytes=old_bytes, alpha=float(alpha), beta=float(beta),
                      min_cosine=float(min_cosine), priority=priority,
                      metadata=MappingProxyType(tags), _key_vector=key)
        for name, value in values.items(): object.__setattr__(self, name, value)

    @property
    def key_vector(self) -> Optional[torch.Tensor]:
        return None if self._key_vector is None else self._key_vector.clone()


class KnowledgeEditLayer:
    """Stateless suffix patcher. Key gates entry; exact target prefixes continue.

    Runtime edits and inference calls must be serialized by the caller. Revision
    is local monotonic insertion/upsert order; higher/newer wins exact ties.
    """
    version = 1

    def __init__(self, *, model_dim: Optional[int] = None, max_records: int = 1024,
                 max_bytes: int = 4 * 1024 * 1024):
        if model_dim is not None and (type(model_dim) is not int or model_dim < 1):
            raise ValueError('positive model_dim required')
        if any(type(v) is not int or v < 1 for v in (max_records, max_bytes)):
            raise ValueError('positive integer record/byte budgets required')
        self.model_dim = model_dim
        self.max_records, self.max_bytes = max_records, max_bytes
        self._records = {}
        self._revision = 0
        self._sizes = {}
        self._trigger_index = None

    @property
    def needs_hidden(self) -> bool:
        return any(r._key_vector is not None for r, _ in self._records.values())

    def _put(self, record, fields, *, replace):
        if isinstance(record, str): record = EditRecord(edit_id=record, **fields)
        elif record is None: record = EditRecord(**fields)
        elif not isinstance(record, EditRecord) or fields: raise ValueError('provide EditRecord or record fields')
        if not replace and record.edit_id in self._records: raise ValueError('duplicate edit_id')
        key = record._key_vector
        if key is not None and self.model_dim is not None and key.numel() != self.model_dim:
            raise ValueError('key_vector model dimension mismatch')
        # Account owned payload plus Python object/container overhead; an estimate,
        # not process RSS or allocator accounting. Bound both it and record count.
        size = (sys.getsizeof(record) + sys.getsizeof(record.__dict__) + 128
                + sum(sys.getsizeof(v) for v in (record.edit_id, record.trigger_bytes, record.target_bytes, record.old_bytes))
                + sys.getsizeof(dict(record.metadata))
                + sum(sys.getsizeof(k) + sys.getsizeof(v) for k, v in record.metadata.items())
                + (sys.getsizeof(key) + key.numel() * key.element_size() if key is not None else 0))
        count = len(self._records) + (record.edit_id not in self._records)
        total = self.memory_bytes() - self._sizes.get(record.edit_id, 0) + size
        if count > self.max_records or total > self.max_bytes: raise ValueError('knowledge edit budget exceeded')
        self._revision += 1
        self._records[record.edit_id] = (record, self._revision)
        self._sizes[record.edit_id] = size
        self._trigger_index = None
        if key is not None and self.model_dim is None: self.model_dim = key.numel()
        return record

    def add_edit(self, record: Optional[EditRecord] = None, **fields) -> EditRecord:
        return self._put(record, fields, replace=False)

    def upsert_edit(self, record: Optional[EditRecord] = None, **fields) -> EditRecord:
        return self._put(record, fields, replace=True)

    def remove_edit(self, edit_id: str) -> bool:
        if edit_id not in self._records: return False
        del self._records[edit_id]; del self._sizes[edit_id]
        self._trigger_index = None
        return True

    def clear(self) -> None:
        self._records.clear(); self._sizes.clear()
        self._trigger_index = None

    def get_edit(self, edit_id: str) -> EditRecord:
        return self._records[edit_id][0]

    def list_edits(self) -> list[EditRecord]:
        return [r for r, rev in sorted(self._records.values(), key=lambda pair: pair[1])]

    def memory_bytes(self) -> int:
        return sum(self._sizes.values())

    def stats(self) -> dict:
        return dict(version=self.version, records=len(self._records), revision=self._revision,
                    memory_bytes=self.memory_bytes(), model_dim=self.model_dim,
                    max_records=self.max_records, max_bytes=self.max_bytes, needs_hidden=self.needs_hidden)

    def begin_generation(self, batch_size: int) -> list[set[tuple[str, int]]]:
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError('positive integer batch_size required')
        return [set() for _ in range(batch_size)]

    def apply_logits(self, logits: torch.Tensor, context_ids: torch.Tensor,
                     hidden: Optional[torch.Tensor] = None,
                     *, gate_state: Optional[list[set[tuple[str, int]]]] = None) -> torch.Tensor:
        if logits.ndim != 2 or not logits.is_floating_point() or logits.size(1) < 256:
            raise ValueError('logits must be floating [B,V] with V>=256')
        if context_ids.ndim != 2 or context_ids.size(0) != logits.size(0) or context_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError('context_ids must be integer [B,T] matching logits batch')
        if gate_state is not None and (not isinstance(gate_state, list) or len(gate_state) != logits.size(0)):
            raise ValueError('gate_state must be a batch-sized list from begin_generation')
        if self.needs_hidden:
            if hidden is None: raise ValueError('hidden required for keyed edits')
            if hidden.ndim == 3 and hidden.size(1) == 1: hidden = hidden[:, 0]
            if hidden.ndim != 2 or hidden.shape != (logits.size(0), self.model_dim) or not hidden.is_floating_point():
                raise ValueError('hidden must be floating [B,D] or [B,1,D] with model_dim')
        result = logits
        # Transfer only the bounded suffix that any record can inspect.
        if self._trigger_index is None:
            records = tuple(self._records.values())
            by_width = {}
            limit = max_target = 0
            for index, (record, _) in enumerate(records):
                trigger = record.trigger_bytes
                entries = by_width.setdefault(len(trigger), {})
                entries[trigger] = entries.get(trigger, 0) | (1 << index)
                limit = max(limit, len(trigger) + len(record.target_bytes) - 1)
                max_target = max(max_target, len(record.target_bytes))
            self._trigger_index = records, by_width, limit, max_target
        records, by_width, limit, max_target = self._trigger_index
        ctx_len = context_ids.size(1)
        tails = context_ids[:, -limit:].tolist() if limit else [[] for _ in range(logits.size(0))]
        for row, tail in enumerate(tails):
            active_gates = None if gate_state is None else gate_state[row]
            if active_gates:
                active_gates.intersection_update({g for g in active_gates if ctx_len - g[1] < max_target})
            start = len(tail)
            while start and 0 <= tail[start - 1] < 256:
                start -= 1
            suffix = bytes(tail[start:])
            end = len(suffix)
            candidates = 0
            for width, entries in by_width.items():
                for stop in range(end, max(width - 1, end - max_target), -1):
                    candidates |= entries.get(suffix[stop - width:stop], 0)
            winner = None
            while candidates:
                bit = candidates & -candidates
                candidates ^= bit
                record, revision = records[bit.bit_length() - 1]
                trigger, target = record.trigger_bytes, record.target_bytes
                for j in range(min(len(target) - 1, end - len(trigger)), -1, -1):
                    if not suffix.endswith(trigger, 0, end - j) or (j and not suffix.endswith(target[:j])):
                        continue
                    if record._key_vector is not None:
                        if j > 0:
                            if active_gates is not None and (record.edit_id, ctx_len - j) not in active_gates:
                                continue
                        else:
                            h = hidden[row].detach().to(device='cpu', dtype=torch.float32)
                            norm = h.norm()
                            if not bool(torch.isfinite(h).all()) or not bool(torch.isfinite(norm)) or norm <= 0: break
                            cosine = torch.dot(h / norm, record._key_vector).clamp(-1, 1).item()
                            if cosine < record.min_cosine: break
                    rank = (record.priority, len(trigger) + j, revision)
                    if winner is None or rank > winner[0]: winner = (rank, record, j)
                    break
            if winner is not None:
                _, record, j = winner
                if active_gates is not None and j == 0 and record._key_vector is not None:
                    active_gates.add((record.edit_id, ctx_len))
                if result is logits: result = logits.clone()
                result[row, record.target_bytes[j]] += record.alpha
                if j == 0 and record.old_bytes is not None and record.old_bytes[0] != record.target_bytes[0]:
                    result[row, record.old_bytes[0]] -= record.beta
        return result

    def save(self, path) -> None:
        records = []
        for r in self.list_edits():
            records.append(dict(edit_id=r.edit_id, trigger_hex=r.trigger_bytes.hex(), target_hex=r.target_bytes.hex(),
                                old_hex=None if r.old_bytes is None else r.old_bytes.hex(), alpha=r.alpha, beta=r.beta,
                                key_vector=None if r._key_vector is None else r._key_vector.tolist(),
                                min_cosine=r.min_cosine, priority=r.priority, metadata=dict(r.metadata)))
        Path(path).write_text(json.dumps(dict(version=self.version, model_dim=self.model_dim, records=records),
                                         ensure_ascii=False, allow_nan=False, separators=(',', ':')), encoding='utf-8')

    @classmethod
    def load(cls, path, *, max_records: int = 1024, max_bytes: int = 4 * 1024 * 1024):
        # Caller owns limits; file content can never raise them.
        layer = cls(max_records=max_records, max_bytes=max_bytes)
        path = Path(path)
        if path.stat().st_size > max_bytes * 16: raise ValueError('edit JSON exceeds input budget')
        payload = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(payload, dict) or set(payload) != {'version', 'model_dim', 'records'} or type(payload['version']) is not int or payload['version'] != cls.version:
            raise ValueError('unsupported edit JSON schema/version')
        layer = cls(model_dim=payload['model_dim'], max_records=max_records, max_bytes=max_bytes)
        records = payload['records']
        if not isinstance(records, list) or len(records) > max_records: raise ValueError('invalid edit record count')
        fields = {'edit_id','trigger_hex','target_hex','old_hex','alpha','beta','key_vector','min_cosine','priority','metadata'}
        for r in records:
            if not isinstance(r, dict) or set(r) != fields: raise ValueError('invalid edit record schema')
            key = r['key_vector']
            if key is not None:
                if not isinstance(key, list) or not key or any(type(v) not in (int,float) for v in key):
                    raise ValueError('invalid JSON key vector')
                key = torch.tensor(key, dtype=torch.float32)
            layer.add_edit(EditRecord(r['edit_id'], bytes.fromhex(r['trigger_hex']), bytes.fromhex(r['target_hex']),
                                      None if r['old_hex'] is None else bytes.fromhex(r['old_hex']),
                                      r['alpha'], r['beta'], key, r['min_cosine'], r['priority'], r['metadata']))
        return layer


def extract_hidden_key(model, prompt_ids: torch.Tensor, *, use_cache: bool = False) -> torch.Tensor:
    """Extract one owned CPU FP32 unit key; preserve the caller's training mode."""
    if prompt_ids.ndim != 2 or prompt_ids.size(0) != 1 or not prompt_ids.size(1):
        raise ValueError('key extraction requires a nonempty B=1 prompt')
    training = model.training
    try:
        model.eval()
        with torch.inference_mode():
            out = (model.prefill(prompt_ids, last_token_only=True, return_hidden=True) if use_cache
                   else model(prompt_ids, compute_aux=False, last_token_only=True, return_hidden=True))
            key = out['hidden'][0, -1].float().cpu()
            norm = key.norm()
            if not bool(torch.isfinite(key).all()) or not bool(torch.isfinite(norm)) or norm <= 0:
                raise ValueError('hidden key is nonfinite or zero')
            key = (key / norm).clone()
        return key
    finally:
        model.train(training)
