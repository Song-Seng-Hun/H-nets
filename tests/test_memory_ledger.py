"""Stdlib ledger contracts; CPU test suite never needs a model or torch."""
from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
from hnets import Provenance, MemoryRecord, MemoryLedger, TaskRecord, TaskLedger
import hnets.memory_ledger as owner


def prov(*,speaker='user',epistemic='direct',at=1):
    return Provenance(speaker,'fact',epistemic,at,'source:1')


def add(ledger,ident,text,scope='project',namespace='project:A',**kw):
    return ledger.add(record_id=ident,text=text,scope=scope,namespace=namespace,provenance=prov(),**kw)


def ids(hits):return [h.record.record_id for h in hits]


def test_torch_free_import():
    root=str(Path(__file__).resolve().parents[1])
    code=f"import sys;sys.path.insert(0,{root!r});import hnets;import hnets.memory_ledger;from hnets import MemoryLedger,TaskLedger,Provenance,MemoryRecord,SearchHit,DeletionReport,TaskRecord;assert 'torch' not in sys.modules"
    subprocess.run([sys.executable,'-I','-B','-c',code],check=True)


def test_correction_history_cancel_and_half_open_time():
    l=MemoryLedger();old=add(l,'old','3시 약속',valid_from=10,entities=('meeting',))
    new=l.supersede('old',new_record_id='new',text='4시로 변경',provenance=prov(at=20),valid_from=20)
    assert l.get('old').status=='superseded' and l.get('old').superseded_by=='new'
    assert l.get('old').valid_to==20 and new.supersedes=='old'
    assert old.status=='active' and old.text=='3시 약속' # prior snapshot immutable
    assert ids(l.search('약속'))==['new'] and l.search('약속')[0].record.text=='4시로 변경'
    assert ids(l.search('약속',as_of=19,include_history=True))==['old']
    assert ids(l.search('약속',as_of=20,include_history=True))==['new']
    assert set(ids(l.search('약속',include_history=True)))=={'old','new'}
    assert l.search('약속',as_of=19)==[] # explicit default active-only contract
    before=dict(l._records)
    with pytest.raises(ValueError):l.supersede('new',new_record_id='invalid',text='x',provenance=prov(),valid_from=1)
    assert l._records==before
    l.cancel('new',at=30,reason='user cancelled')
    assert l.search('약속')==[] and l.get('new').status=='cancelled'
    assert ids(l.search('약속',as_of=25,include_history=True))==['new']
    assert l.search('약속',as_of=30,include_history=True)==[]
    with pytest.raises(ValueError):l.cancel('new')
    with pytest.raises(ValueError):l.supersede('old',new_record_id='x',text='x',provenance=prov())


def test_namespace_epistemic_and_ephemeral_mutation_guards(tmp_path):
    l=MemoryLedger()
    add(l,'u','공통 약속 preference','user','default')
    add(l,'a','약속 project A')
    add(l,'b','약속 project B','project','project:B')
    add(l,'s','약속 private session','session','session:X')
    l.add(record_id='guess',text='약속 inferred',scope='project',namespace='project:A',provenance=prov(speaker='assistant',epistemic='inferred'))
    assert set(ids(l.search('약속',namespace='project:A')))=={'u','a','guess'}
    assert set(ids(l.search('약속',scope='project',namespace='project:A',include_user_scope=False)))=={'a','guess'}
    assert set(ids(l.search('약속',namespace='session:X')))=={'u','s'}
    assert set(ids(l.search('약속',namespace='project:A',epistemic='direct')))=={'u','a'}
    assert ids(l.search('약속',namespace='project:A',epistemic='inferred'))==['guess']
    path=tmp_path/'memory.json';l.save(path);e=MemoryLedger.load(path,ephemeral_session=True)
    for scope in ('user','project'):
        with pytest.raises(PermissionError):add(e,'blocked-'+scope,'x',scope)
    with pytest.raises(PermissionError):e.cancel('a')
    with pytest.raises(PermissionError):e.supersede('a',new_record_id='q',text='q',provenance=prov())
    with pytest.raises(PermissionError):e.delete(record_ids=['a','s'])
    assert e.get('s').status=='active' # mixed deletion is atomic
    add(e,'temp','temporary','session','session:Y')
    with pytest.raises(PermissionError):e.supersede('temp',new_record_id='q',text='q',scope='user',provenance=prov())
    assert e.get('temp').status=='active'
    e.cancel('temp');e.delete(namespace='session:Y')
    e.save(path);assert MemoryLedger.load(path).ephemeral_session


def test_provenance_frozen_validation():
    with pytest.raises(ValueError):prov(speaker='assistant')
    for kw in ({'speaker':'???'},{'epistemic':'verified'},{'observed_at':True},{'observed_at':-1}):
        values=dict(speaker='tool',fact_kind='observation',epistemic='direct',observed_at=0);values.update(kw)
        with pytest.raises(ValueError):Provenance(**values)
    tags={'value':'original'};entities=['x']
    r=MemoryRecord('r','verbatim','user','default',prov(),structured=tags,entities=entities)
    tags['value']='changed';entities.append('y')
    assert r.structured['value']=='original' and r.entities==('x',)
    with pytest.raises(FrozenInstanceError):r.text='changed'
    with pytest.raises(TypeError):r.structured['value']='changed'
    for changes in ({'valid_from':3,'valid_to':2},{'ttl_tier':'delete'},{'text':''},{'supersedes':'r'}):
        with pytest.raises(ValueError):replace(r,**changes)


def test_scoped_delete_purges_correction_cues_and_audit_plaintext(tmp_path):
    l=MemoryLedger();secret='PRIVATE-NEVER-RETAIN-92847'
    add(l,'old',secret,entities=('erase',))
    l.supersede('old',new_record_id='new',text='replacement',provenance=prov())
    assert ids(l.search(secret))==['new']
    add(l,'keep','other project','project','project:B')
    report=l.delete(record_ids=['old'],reason=secret)
    assert report.deleted_ids==('old',) and report.deleted_count==1
    assert report.index_rebuilt and report.requires_session_state_reset and len(report.limitations)==3
    assert l.search('92847',include_history=True)==[]
    assert 'old' not in l._index
    assert all('92847' not in features[0] for features in l._index.values())
    assert secret not in repr(l.audit_log) and l.audit_log[-1]['reason']=='provided'
    with pytest.raises(TypeError):l.audit_log[-1]['reason']='x'
    p=tmp_path/'memory.json';l.save(p);assert secret not in p.read_text(encoding='utf-8')
    loaded=MemoryLedger.load(p);assert loaded.search('92847',include_history=True)==[]
    assert loaded.get('new').supersedes=='old' # IDs, not deleted text, can remain
    loaded.delete(entity='erase',scope='project',namespace='project:A',reason='privacy')
    assert loaded.search('replacement')==[] and loaded.get('keep').text=='other project'
    loaded.delete(namespace='project:B');assert loaded.search('other')==[]
    with pytest.raises(ValueError):loaded.delete()


def test_korean_english_code_search_and_rebuild():
    l=MemoryLedger();add(l,'ko','약속이 오후에 있습니다')
    add(l,'en','Use parse_config() for HTTP requests')
    assert ids(l.search('약속'))==['ko']
    assert ids(l.search('HTTP parse_config'))[0]=='en'
    original=[(h.record.record_id,h.score) for h in l.search('config HTTP')]
    l.rebuild_index();assert original==[(h.record.record_id,h.score) for h in l.search('config HTTP')]
    assert l.index_version==1 and l.search('HTTP',top_k=0)==[]
    # Cross-namespace correction cannot inherit private lexical source aliases.
    l.supersede('ko',new_record_id='cross',text='different',namespace='project:B',provenance=prov())
    assert l.search('약속',namespace='project:B',include_user_scope=False)==[]


def test_memory_atomic_roundtrip_and_failure_preserves_old_file(tmp_path,monkeypatch):
    l=MemoryLedger();add(l,'a','source',structured={'key':'value'})
    path=tmp_path/'memory.json';l.save(path);original=path.read_bytes()
    loaded=MemoryLedger.load(path);assert loaded.get('a')==l.get('a')
    assert loaded.search('source')==l.search('source')
    def fail(*args):raise OSError('simulated replace failure')
    with monkeypatch.context() as m:
        m.setattr(owner.os,'replace',fail)
        with pytest.raises(OSError):l.save(path)
    assert path.read_bytes()==original and not list(tmp_path.glob('*.tmp'))
    for change in ({'version':2},{'version':True},{'kind':'tasks'}):
        payload=json.loads(original);payload.update(change);path.write_text(json.dumps(payload))
        with pytest.raises(ValueError):MemoryLedger.load(path)


def test_task_lifecycle_receipts_terminal_and_atomic_roundtrip(tmp_path,monkeypatch):
    t=TaskLedger();intent=t.propose('t','Do thing',namespace='project:A',at=10)
    assert intent.status=='intent'
    with pytest.raises(ValueError):t.mark_scheduled('t',receipt_id='external',at=11)
    with pytest.raises(ValueError):t.complete('t',result='not done',at=11)
    t.confirm('t',at=11)
    with pytest.raises(ValueError):t.mark_scheduled('t',receipt_id='',at=12)
    with pytest.raises(ValueError):t.mark_scheduled('t',receipt_id='   ',at=12)
    scheduled=t.mark_scheduled('t',receipt_id='scheduler:123',scheduled_for=20,at=12)
    assert scheduled.status=='scheduled' and scheduled.receipt_id=='scheduler:123'
    assert t.complete('t',result='done',at=21).status=='completed'
    for method in (lambda:t.cancel('t'),lambda:t.fail('t',error='oops'),lambda:t.confirm('t'),lambda:t.complete('t',result='again')):
        with pytest.raises(ValueError):method()
    t.propose('f','failed one',namespace='project:B',at=1);t.confirm('f',at=2);t.fail('f',error='network',at=3)
    t.propose('c','cancelled one',at=1);t.cancel('c',at=2)
    assert len(t.list_tasks(status='failed'))==1 and [x.task_id for x in t.list_tasks(namespace='project:A')]==['t']
    with pytest.raises(ValueError):t.cancel('c')
    path=tmp_path/'tasks.json';t.save(path);assert TaskLedger.load(path).list_tasks()==t.list_tasks()
    old=path.read_bytes()
    def fail(*args):raise OSError('replace error')
    with monkeypatch.context() as m:
        m.setattr(owner.os,'replace',fail)
        with pytest.raises(OSError):t.save(path)
    assert path.read_bytes()==old and not list(tmp_path.glob('*.tmp'))
    payload=json.loads(old);payload['version']=9;path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):TaskLedger.load(path)
    for record in (dict(status='scheduled',receipt_id=''),dict(status='completed',result='')):
        with pytest.raises(ValueError):TaskRecord('x','text','default',created_at=0,updated_at=0,**record)


def test_task_failed_updates_leave_state_unchanged():
    t=TaskLedger();t.propose('x','text',at=10);t.confirm('x',at=20)
    old=t.get('x')
    with pytest.raises(ValueError):t.complete('x',result='done',at=19)
    with pytest.raises(ValueError):t.mark_scheduled('x',receipt_id='r',scheduled_for=-1,at=21)
    assert t.get('x')==old
    t.complete('x',result='direct completion without scheduler',at=21)
    assert t.get('x').receipt_id==''
    with pytest.raises(ValueError):TaskRecord('y','text','default','intent',0,0,result='already complete')
    with pytest.raises(ValueError):TaskRecord('y','text','default','completed',0,0,scheduled_for=5,result='done')
