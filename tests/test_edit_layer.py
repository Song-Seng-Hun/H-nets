"""CPU behavior contracts for EDIT-M1, including real native generate hooks."""
import copy
from dataclasses import FrozenInstanceError
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest
import torch
from hnets import EditRecord, KnowledgeEditLayer, extract_hidden_key
from hnets.control_tokens import migrate_model_control_tokens
from hnets.model import HierarchicalHNetLM, HierarchicalHNetConfig, StageSpec, CenterSpec, softcap


def model():
    torch.set_num_threads(2); torch.manual_seed(91)
    return HierarchicalHNetLM(HierarchicalHNetConfig(
        stages=(StageSpec(dim=32, enc_layers=1, dec_layers=1, target_ratio=.5,
                         head_dim=16, gdn_chunk_size=8, gate_rank=16, skip_dropout=0.),),
        center=CenterSpec(dim=64, pattern='GA', head_dim=16, kv_ratio=2,
                          gdn_chunk_size=8, gate_rank=16, lattice_dim=16),
        n_depth_regs=2, attnres_dyn_rank=8, sigreg_num_slices=8)).eval()


def equal(a,b):
    if torch.is_tensor(a): assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: equal(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    elif hasattr(a,'rows'):equal(a.rows,b.rows)
    else:assert a==b


def test_default_false_and_hidden_native_paths():
    m=model();x=torch.tensor([[256,65,66,67,68,69,70,71]])
    before=copy.deepcopy(m.state_dict())
    with torch.no_grad():
        for call in (lambda **kw:m(x,compute_aux=False,**kw),lambda **kw:m.prefill(x,**kw)):
            a=call();b=call(return_hidden=False);equal(a,b);assert 'hidden' not in a
            hidden=call(return_hidden=True)
            assert hidden['hidden'].shape==(1,8,32)
            equal(a['logits'],hidden['logits'])
            equal(hidden['logits'],softcap(m.lm_head(hidden['hidden']),m.cfg.lm_softcap))
        pre=m.prefill(x[:,:-1]);a=m.step(x[:,-1:],pre['cache'])
        b=m.step(x[:,-1:],pre['cache'],return_hidden=False);equal(a,b)
        h=m.step(x[:,-1:],pre['cache'],return_hidden=True)
        equal(a['logits'],h['logits']);assert h['hidden'].shape==(1,1,32)
        f=m(x,compute_aux=False,return_hidden=True)
        bulk=m.prefill(x,return_hidden=True)
        torch.testing.assert_close(f['hidden'],bulk['hidden'],atol=2e-5,rtol=1e-5)
        torch.testing.assert_close(h['hidden'],bulk['hidden'][:,-1:],atol=2e-5,rtol=1e-5)
        for cache in (False,True):
            a=m.generate(x,3,0.,use_cache=cache)
            equal(a,m.generate(x,3,0.,use_cache=cache,edit_layer=None))
        for call in (lambda:m(x,compute_aux=False,last_token_only=True,return_hidden=True),
                     lambda:m.prefill(x,last_token_only=True,return_hidden=True),
                     lambda:m(x,use_cache=True,compute_aux=False,last_token_only=True,return_hidden=True)):
            out=call();assert out['hidden'].shape==(1,1,32)
        padded=torch.nn.functional.pad(x,(0,4),value=257)
        mask=torch.arange(12).unsqueeze(0)<8
        out=m(padded,attention_mask=mask,return_hidden=True,compute_aux=False)
        equal(out['hidden'][:,:8],f['hidden']);assert not out['hidden'][:,8:].count_nonzero()
        last=m(padded,attention_mask=mask,last_token_only=True,return_hidden=True,compute_aux=False)
        assert not last['hidden'].count_nonzero()
        stream=m.prefill(padded,valid_mask=mask,return_hidden=True)
        assert not stream['hidden'][:,8:].count_nonzero()
    equal(before,m.state_dict())


@pytest.mark.parametrize('cache',[False,True])
def test_korean_generate_crud_and_hidden_request(cache):
    m=model();prompt=torch.tensor([[256,*'보스: '.encode()]])
    layer=KnowledgeEditLayer();r=EditRecord('boss','보스: '.encode(),'라단'.encode(),alpha=100.)
    # Observe only opt-in hidden requests while using the real model math.
    calls=[]; original=m.forward
    def spy(*a,**kw):
        calls.append(kw.get('return_hidden',False));return original(*a,**kw)
    m.forward=spy
    original_stream=m._forward_stream
    def stream_spy(*a,**kw):
        calls.append(kw.get('return_hidden',False));return original_stream(*a,**kw)
    m._forward_stream=stream_spy
    baseline=m.generate(prompt,6,0.,use_cache=cache)
    layer.add_edit(r);calls.clear()
    out=m.generate(prompt,6,0.,use_cache=cache,edit_layer=layer)
    assert bytes(out[0,-6:].tolist()).decode()=='라단'
    assert not any(calls)
    layer.upsert_edit(EditRecord('boss',r.trigger_bytes,'말레'.encode(),alpha=100.))
    assert bytes(m.generate(prompt,6,0.,use_cache=cache,edit_layer=layer)[0,-6:].tolist()).decode()=='말레'
    assert layer.remove_edit('boss');assert not layer.remove_edit('boss')
    equal(baseline,m.generate(prompt,6,0.,use_cache=cache,edit_layer=layer))
    key=extract_hidden_key(m,prompt,use_cache=cache)
    layer.add_edit(EditRecord('key',r.trigger_bytes,r.target_bytes,alpha=100.,key_vector=key,min_cosine=.99))
    calls.clear();out=m.generate(prompt,6,0.,use_cache=cache,edit_layer=layer)
    assert any(calls);assert bytes(out[0,-6:].tolist()).decode()=='라단'
    layer.clear();assert layer.memory_bytes()==0 and not layer.needs_hidden


def test_key_gate_continuation_and_record_ownership():
    key=torch.tensor([3.,0.]);tags={'source':'patch'}
    r=EditRecord('r',b'cue:', '가'.encode(),key_vector=key,min_cosine=.5,metadata=tags)
    key.zero_();tags['source']='mutated';public=r.key_vector;public.zero_()
    assert torch.equal(r.key_vector,torch.tensor([1.,0.])) and r.metadata['source']=='patch'
    with pytest.raises(FrozenInstanceError):r.alpha=3
    with pytest.raises(TypeError):r.metadata['source']='x'
    layer=KnowledgeEditLayer(model_dim=2);layer.add_edit(r)
    ids=torch.tensor([list(b'cue:'),list(b'cue:')]);logits=torch.zeros(2,258)
    out=layer.apply_logits(logits,ids,hidden=torch.tensor([[1.,0.],[0.,1.]]))
    assert out[0,0xea]==12 and not out[1].count_nonzero() and not logits.count_nonzero()
    ids=torch.tensor([[*b'cue:',0xea]])
    out=layer.apply_logits(logits[:1],ids,hidden=torch.tensor([[[0.,1.]]]))
    assert out[0,0xb0]==12 # exact prefix continues despite moved hidden
    with pytest.raises(ValueError):layer.apply_logits(logits[:1],ids)
    with pytest.raises(ValueError):layer.apply_logits(logits[:1],ids,hidden=torch.ones(1,3))
    bad=layer.apply_logits(logits[:1],torch.tensor([list(b'cue:')]),hidden=torch.zeros(1,2))
    assert bad is not None and not bad.count_nonzero()


def test_priority_longest_newest_and_control_isolation():
    l=KnowledgeEditLayer();x=torch.tensor([list(b'ab:')]);z=torch.zeros(1,263)
    l.add_edit('short',trigger_bytes=b':',target_bytes=b'S')
    l.add_edit('long',trigger_bytes=b'ab:',target_bytes=b'L',old_bytes=b'O',beta=4.)
    v=l.apply_logits(z,x);assert v[0,76]==12 and v[0,79]==-4 and not z.count_nonzero()
    l.add_edit('tie',trigger_bytes=b'ab:',target_bytes=b'T');assert l.apply_logits(z,x)[0,84]==12
    l.upsert_edit('long',trigger_bytes=b'ab:',target_bytes=b'R');assert l.apply_logits(z,x)[0,82]==12
    l.upsert_edit('short',trigger_bytes=b':',target_bytes=b'P',priority=2);assert l.apply_logits(z,x)[0,80]==12
    l.clear();l.add_edit('r',trigger_bytes=b'ab',target_bytes=b'X')
    assert l.apply_logits(z,torch.tensor([[97,258,98]])) is z
    assert l.apply_logits(z,torch.tensor([[256,97,98]]))[0,88]==12
    assert l.apply_logits(z,torch.tensor([[97,354]])) is z # no byte truncation alias
    l.upsert_edit('r',trigger_bytes=b'ab',target_bytes=b'X',old_bytes=b'X',beta=9)
    assert l.apply_logits(z,torch.tensor([[97,98]]))[0,88]==12


def test_budget_validation_and_json(tmp_path):
    l=KnowledgeEditLayer(model_dim=2,max_records=2)
    l.add_edit('a',trigger_bytes='이름:'.encode(),target_bytes='가'.encode(),key_vector=torch.tensor([1.,2.]),metadata={'source':'v1'})
    l.add_edit('b',trigger_bytes=b':',target_bytes=b'Z',priority=-1)
    before=l.stats();p=tmp_path/'edits.json';l.save(p);n=KnowledgeEditLayer.load(p)
    x=torch.tensor([[*'이름:'.encode()]]);z=torch.zeros(1,263);h=torch.tensor([[1.,2.]])
    equal(l.apply_logits(z,x,h),n.apply_logits(z,x,h))
    assert [r.edit_id for r in n.list_edits()]==['a','b']
    equal(l.get_edit('a').key_vector,n.get_edit('a').key_vector)
    with pytest.raises(ValueError):l.add_edit('c',trigger_bytes=b'x',target_bytes=b'y')
    with pytest.raises(ValueError):l.add_edit('a',trigger_bytes=b'x',target_bytes=b'y')
    with pytest.raises(ValueError):l.upsert_edit('a',trigger_bytes=b'x',target_bytes=b'y',key_vector=torch.ones(3))
    assert l.stats()==before
    with pytest.raises(ValueError):KnowledgeEditLayer(max_bytes=10).add_edit('tiny',trigger_bytes=b'x',target_bytes=b'y')
    with pytest.raises(ValueError):KnowledgeEditLayer.load(p,max_records=1)
    payload=json.loads(p.read_text());payload['version']=2;p.write_text(json.dumps(payload))
    with pytest.raises(ValueError):KnowledgeEditLayer.load(p)
    for kwargs in ({'alpha':float('nan')},{'alpha':0},{'beta':-1},{'min_cosine':2},{'key_vector':torch.zeros(2)},{'metadata':{'x':1}}):
        with pytest.raises(ValueError):EditRecord('x',b'a',b'b',**kwargs)
    with pytest.raises(ValueError):EditRecord('x',b'\xff',b'a')


def test_extract_modes_and_control_stop_compatibility():
    m=migrate_model_control_tokens(model());m.train();x=torch.tensor([[256,*b'cue:']])
    a=extract_hidden_key(m,x);assert m.training and a.shape==(32,) and a.device.type=='cpu' and a.dtype==torch.float32
    b=extract_hidden_key(m,x,use_cache=True);assert m.training
    torch.testing.assert_close(a,b,atol=2e-5,rtol=1e-5)
    assert abs(a.norm().item()-1)<1e-6
    with pytest.raises(ValueError):extract_hidden_key(m,x.expand(2,-1))
    layer=KnowledgeEditLayer();layer.add_edit('x',trigger_bytes=b'cue:',target_bytes=b'X',alpha=100.)
    def stop_after_x(module,args,out):
        v=torch.full_like(out,-10);v[...,262]=100;return v
    handle=m.lm_head.register_forward_hook(stop_after_x)
    try:
        for cache in (False,True):
            y=m.generate(x,4,0.,use_cache=cache,allow_control_ids=[262],stop_token_ids=[262],edit_layer=layer)
            # Boost 100 beats head's softcapped EOT~30 only for one byte.
            assert y[0,-2:].tolist()==[88,262] and m.training
    finally:handle.remove()


def test_gated_continuation_blocks_korean_lead_byte_hijack():
    layer=KnowledgeEditLayer(model_dim=2)
    layer.add_edit('boss',trigger_bytes='이름: '.encode(),target_bytes='라단'.encode(),
                   alpha=20.,key_vector=torch.tensor([1.,0.]),min_cosine=.9)
    gate_state=layer.begin_generation(2)
    cue=list('이름: '.encode())
    ids0=torch.tensor([cue,cue]); logits=torch.zeros(2,258)
    out0=layer.apply_logits(logits,ids0,hidden=torch.tensor([[1.,0.],[0.,1.]]),gate_state=gate_state)
    # Row 0 passes j=0 gate ('라' lead byte 0xeb); Row 1 is rejected.
    assert out0[0,0xeb]==20. and not out0[1].count_nonzero()
    # Both rows now emit 0xeb (Row 0 from '라', Row 1 naturally from '미'=0xeb 0xaf 0xb8).
    ids1=torch.tensor([cue+[0xeb],cue+[0xeb]])
    out1=layer.apply_logits(logits,ids1,hidden=torch.tensor([[0.,1.],[0.,1.]]),gate_state=gate_state)
    # Row 0 continues '라' (0x9d); Row 1 must NOT be hijacked at j=1.
    assert out1[0,0x9d]==20. and not out1[1].count_nonzero()
