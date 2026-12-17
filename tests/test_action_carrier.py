import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
"""Version/units/ownership failures not covered by legacy63 codec fixtures."""
import json
from dataclasses import replace,asdict
import pytest
import hnets.action_codec as codec
from hnets.action import *


def _fixture_action_chunk(*args, **kwargs):
    from hnets.action import ActionChunk as Chunk
    kwargs.setdefault('capabilities', (True,) * 112)
    return Chunk(*args, **kwargs)

def command(name,value):
    values=[0]*112;values[PHYSICAL_CHANNELS.index(name)]=value;return tuple(values)

def test_registry_prefix_and_tamper(tmp_path):
    from hnets.action_registry import load_registry
    assert len(PHYSICAL_CHANNELS)==112 and PHYSICAL_CHANNELS==codec.CHANNELS
    assert PHYSICAL_CHANNELS[63]=='F5' and PHYSICAL_CHANNELS[111]=='IntlBackslash'
    p=tmp_path/'bad.json';p.write_text('{}')
    with pytest.raises(ValueError):load_registry(p)

def test_continuous_roundtrip_diagonal_and_strict_boundaries():
    s=ActionStep('s',0,5.,.3);c=_fixture_action_chunk('c',(s,),1)
    assert codec.decode_chunk(codec.encode_chunk(c))==c
    assert _fixture_action_chunk('d',(replace(s,dx=256.,dy=256.),),1).steps[0].dy==256.
    for bad in (True,float('nan'),float('inf')):
        with pytest.raises(ValueError):replace(s,dx=bad)
    with pytest.raises(ValueError):replace(c,steps=(replace(s,dx=256.01),))
    for update in ({'channel_table_hash':'bad'},{'capabilities':(True,)*111},{'label_mask':(True,)*111},{'motion':MotionSpec('GAME_RAW_COUNTS','raw_count',coordinate_transform_id='raw-counts:recording-v1')}):
        with pytest.raises(ValueError):replace(c,**update)
    obj=json.loads(codec.encode_chunk(c));obj['unknown']=1
    with pytest.raises(ValueError):codec.decode_chunk(json.dumps(obj))
    with pytest.raises(ValueError):MotionSpec(motion_unit='raw_count')

def test_old_motion_ids_without_action_header_are_rejected():
    old = {'schema': 'obsolete', 'steps': [{'dx': 16, 'dy': 16}]}
    with pytest.raises(ValueError):
        codec.decode_chunk(json.dumps(old))
    with pytest.raises(ValueError):
        codec.VirtualExecutor(state=object())

def test_extended_ownership_taps_cleanup_and_no_pending_restore():
    caps=TRUE112;state=ActionState(supported=caps);ex=create_executor(motion=MotionSpec(),state=state)
    def chunk(name,st,start=0):return ActionChunk(name,(st,),1,capabilities=caps,start_ms=start)
    ex.submit(chunk('x',ActionStep('0',0,commands=command('F5',3))));ex.advance(0)
    snap=ex.snapshot();assert snap.held[63] and snap.owned[63] and snap.pending_tap[63] and len(snap.supported)==112
    with pytest.raises(ValueError):create_executor(motion=MotionSpec(),state=snap)
    ex.advance(40);assert not ex.snapshot().held[63]
    held=command('F5',1);foreign=ActionState(held=tuple(bool(x) for x in held),supported=caps);other=create_executor(motion=MotionSpec(),state=foreign)
    other.hard_cancel();assert not other.history and other.held[63]
    with pytest.raises(ValueError):ActionState(held=(False,)*112,owned=(True,)+(False,)*111)

def test_raw_compiler_keeps_non_codebook_motion_and_extended_key():
    events=[codec.RawEvent(0,'down','F5'),codec.RawEvent(0,'move',value=(5.,.3)),codec.RawEvent(50,'up','F5')]
    result=compile_continuous(events,motion=MotionSpec(),observed_label_mask=TRUE112)
    assert not result.unsupported and result.steps[0].dx==5. and result.steps[0].dy==.3
    step,carrier=decode_label(encode_label(result.steps[0],motion=MotionSpec(),observed_label_mask=TRUE112));assert step.dx==5. and step.dy==.3 and carrier.action_format=='action-v2'
    assert compile_continuous([codec.RawEvent(0,'move',value=(257,0))],motion=MotionSpec()).unsupported

def test_ties_even_fractional_carry_is_a_preview_only():
    carry=(0.,0.);total=[0,0]
    for _ in range(100):
        delta,carry=quantize_motion((.3,-.3),carry);total=[total[i]+delta[i] for i in range(2)]
    assert total==[30,-30] and max(abs(x) for x in carry)<=.5
    assert quantize_motion((.5,1.5),(0.,0.))[0]==(0,2)


def test_observed_labels_do_not_grant_execution_authority():
    step=ActionStep('seen',0,5.,.3,commands=command('F5',1))
    payload=encode_label(step,motion=MotionSpec(),observed_label_mask=TRUE112)
    decoded,label=decode_label(payload)
    assert decoded==step and label.actuator_capabilities is None and label.observed_label_mask[63]
    unsupported=encode_label(step,motion=MotionSpec(),observed_label_mask=TRUE112,actuator_capabilities=FALSE112)
    assert decode_label(unsupported)[1].actuator_capabilities==FALSE112
    with pytest.raises(ValueError):codec.decode_chunk(payload)
    ex=create_executor(motion=MotionSpec(),state=ActionState(supported=TRUE112))
    with pytest.raises(codec.ActionConflict):ex.submit(label)
    assert not ex.history and not any(ex.owned)
    with pytest.raises(ValueError):ActionChunk('cannot-authorize',(step,),1,capabilities=FALSE112)
