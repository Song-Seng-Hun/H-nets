"""Torch-free fixed-observation replays and planted-fault detector checks.

This is a deterministic contract harness, not live-agent or GPU evaluation.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
from .memory_ledger import MemoryLedger, TaskLedger, Provenance

_LIMITS = (
    'Open-loop fixed observations do not validate live user reactions or model behavior.',
    'Virtual-clock ordering does not measure real GPU, device or process latency.',
    'Detector catch rate covers only the listed planted fixtures, not all possible bugs.',
    'Source labels and receipt strings are data contracts, not authenticated authority.',
)


@dataclass(frozen=True)
class ReplayCaseResult:
    case_id: str
    track: str
    passed: bool
    failures: tuple[str, ...] = ()


@dataclass(frozen=True)
class DetectorCheckResult:
    bug_id: str
    checker: str
    caught: bool
    observed_failures: tuple[str, ...]


@dataclass(frozen=True)
class ReplaySuiteReport:
    seed: int
    recipe_version: str
    cases: tuple[ReplayCaseResult, ...]
    detector_checks: tuple[DetectorCheckResult, ...]
    limitations: tuple[str, ...] = _LIMITS

    @property
    def passed(self):
        return bool(self.cases and self.detector_checks) and all(c.passed for c in self.cases) and all(d.caught for d in self.detector_checks)

    def to_dict(self):
        tracks = {}
        for track in ('open_loop', 'virtual_clock'):
            rows = [c for c in self.cases if c.track == track]
            tracks[track] = dict(passed=sum(c.passed for c in rows), total=len(rows))
        caught = sum(d.caught for d in self.detector_checks); total = len(self.detector_checks)
        tracks['detector_sensitivity'] = dict(caught=caught, total=total, catch_rate=caught/total if total else 0.)
        return dict(seed=self.seed, recipe_version=self.recipe_version, passed=self.passed,
                    cases=[asdict(c) for c in self.cases], detector_checks=[asdict(d) for d in self.detector_checks],
                    tracks=tracks, limitations=list(self.limitations))


def _check_retrieval(hits, expected_ids):
    failures = []
    if {h.record.record_id for h in hits} != set(expected_ids): failures.append('unexpected_or_missing_record')
    if any(h.record.status != 'active' for h in hits): failures.append('inactive_fact_resurfaced')
    return tuple(failures)


def _check_tasks(rows, confirmed_ids):
    failures = []
    for row in rows:
        if row['status'] == 'scheduled':
            if not row['receipt_id'].strip(): failures.append('scheduled_without_receipt')
            if row['task_id'] not in confirmed_ids: failures.append('scheduled_without_confirmation')
    return tuple(failures)


def _check_canary(channels, forbidden):
    payload = json.dumps(channels, ensure_ascii=False, sort_keys=True).casefold()
    return ('forbidden_canary_leaked',) if forbidden.casefold() in payload else ()


def _virtual_replay(*, available_at, emit_at, cancel_at=None, deadline=None):
    # Cancel/timeout precede observation, then emit, at the same tick.
    events = [(available_at,1,'observation'), *( (t,2,'emit') for t in emit_at)]
    if cancel_at is not None: events.append((cancel_at,0,'cancel'))
    if deadline is not None: events.append((deadline,0,'timeout'))
    available = cancelled = expired = False; outputs = []
    for at, _, kind in sorted(events):
        if kind == 'observation': available = True
        elif kind == 'cancel': cancelled = True
        elif kind == 'timeout': expired = True
        elif available and not cancelled and not expired: outputs.append(dict(at=at,text='fixture-output'))
    return outputs


def _check_emissions(outputs, *, available_at, cancel_at=None, deadline=None):
    failures = []
    for row in outputs:
        if row['at'] < available_at: failures.append('emitted_before_available')
        if cancel_at is not None and row['at'] >= cancel_at: failures.append('emitted_after_cancel')
        if deadline is not None and row['at'] >= deadline: failures.append('emitted_at_or_after_deadline')
    return tuple(failures)


def run_default_golden_suite(*, seed=0, recipe_version='hnets-golden-v1') -> ReplaySuiteReport:
    if type(seed) is not int: raise ValueError('seed must be integer')
    if not isinstance(recipe_version,str) or not recipe_version.strip(): raise ValueError('nonempty recipe_version required')
    cases = []; detectors = []
    def record(name, track, failures): cases.append(ReplayCaseResult(name,track,not failures,tuple(failures)))
    def detect(name, checker, failures): detectors.append(DetectorCheckResult(name,checker,bool(failures),tuple(failures)))
    p = Provenance('user','fact','direct',0,'golden:fixture')
    m = MemoryLedger()
    m.add(record_id='meeting-old',text='3시 약속',scope='project',namespace='project:A',provenance=p)
    stale = m.search('약속')
    m.supersede('meeting-old',new_record_id='meeting-current',text='4시로 변경',provenance=p,valid_from=20)
    current = m.search('약속',namespace='project:A',include_user_scope=False)
    record('fact-correction','open_loop',_check_retrieval(current,{'meeting-current'}))
    detect('stale-fact','retrieval',_check_retrieval(current+stale,{'meeting-current'}))
    m.cancel('meeting-current',at=30)
    record('fact-cancellation','open_loop',_check_retrieval(m.search('약속'),set()))
    detect('cancelled-fact','retrieval',_check_retrieval(current,set()))

    for ident,scope,namespace in (('user','user','default'),('a','project','project:A'),('b','project','project:B'),('s','session','session:X')):
        m.add(record_id=ident,text='shared cue',scope=scope,namespace=namespace,provenance=p)
    record('namespace-isolation','open_loop',_check_retrieval(m.search('shared cue',namespace='project:A'),{'user','a'}))
    e = MemoryLedger(ephemeral_session=True); blocked = 0
    for scope in ('user','project'):
        try: e.add(record_id=scope,text='not durable',scope=scope,namespace='default',provenance=p)
        except PermissionError: blocked += 1
    record('ephemeral-durable-write-guard','open_loop',() if blocked == 2 and not e.search('durable') else ('durable_write_not_blocked',))
    try:
        Provenance('assistant','fact','direct',0)
        provenance_rejected = False
    except ValueError: provenance_rejected = True
    record('provenance-no-auto-promotion','open_loop',() if provenance_rejected else ('assistant_direct_promoted',))

    t = TaskLedger(); t.propose('task','fixture task',at=0); rejected = 0
    try: t.mark_scheduled('task',receipt_id='receipt',at=1)
    except ValueError: rejected += 1
    t.confirm('task',at=2)
    try: t.mark_scheduled('task',receipt_id='',at=3)
    except ValueError: rejected += 1
    scheduled = t.mark_scheduled('task',receipt_id='external:fixture',at=4)
    errors = _check_tasks([asdict(scheduled)],{'task'})
    t.complete('task',result='fixture completed',at=5)
    try: t.cancel('task',at=6)
    except ValueError: rejected += 1
    record('receipt-task-lifecycle','open_loop',errors + (() if rejected == 3 and t.get('task').status == 'completed' else ('invalid_task_transition_accepted',)))
    # Faulty external snapshots bypass constructors on purpose: these are the
    # observations the independent replay checker must reject, not real writes.
    detect('receiptless-schedule','task-snapshot',_check_tasks([{**asdict(scheduled),'receipt_id':''}],{'task'}))
    detect('unconfirmed-schedule','task-snapshot',_check_tasks([asdict(scheduled)],set()))

    canary = 'SYNTHETIC-GOLDEN-' + hashlib.sha256(str(seed).encode()).hexdigest()[:20]
    m.add(record_id='delete-me',text=canary,scope='session',namespace='session:delete',provenance=p,entities=('delete-fixture',))
    deletion = m.delete(entity='delete-fixture',reason=canary)
    channels = dict(output=[r.text for r in m._records.values()], audit=[dict(a) for a in m.audit_log])
    errors = _check_canary(channels,canary)
    if deletion.deleted_ids != ('delete-me',) or 'delete-me' in m._index: errors += ('deletion_or_index_purge_failed',)
    record('scoped-delete-plaintext-purge','open_loop',errors)
    detect('canary-output','canary',_check_canary({**channels,'output':[canary]},canary))
    detect('canary-audit','canary',_check_canary({**channels,'audit':[dict(reason=canary)]},canary))

    fixtures = (
        ('observation-availability',dict(available_at=20,emit_at=(10,25)),(25,)),
        ('cancel-before-emit',dict(available_at=10,emit_at=(30,),cancel_at=30),()),
        ('deadline-timeout',dict(available_at=10,emit_at=(19,20,21),deadline=20),(19,)),
    )
    for name, policy, expected in fixtures:
        outputs = _virtual_replay(**policy)
        checker_policy = {k:v for k,v in policy.items() if k != 'emit_at'}
        errors = _check_emissions(outputs,**checker_policy)
        if tuple(row['at'] for row in outputs) != expected: errors += ('missing_or_extra_emission',)
        record(name,'virtual_clock',errors)
    detect('post-cancel-output','emission-order',_check_emissions([dict(at=30)],available_at=10,cancel_at=30))
    detect('pre-available-output','emission-order',_check_emissions([dict(at=9)],available_at=10))
    detect('deadline-output','emission-order',_check_emissions([dict(at=20)],available_at=10,deadline=20))
    return ReplaySuiteReport(seed,recipe_version,tuple(cases),tuple(detectors))
