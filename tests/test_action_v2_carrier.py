import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
"""Version/units/ownership failures not covered by legacy63 codec fixtures."""
import json
from dataclasses import replace,asdict
import pytest
import hnets.action_codec as v1
from hnets.action_v2 import *

def command(name,value):
    values=[0]*112;values[CHANNELS_V2.index(name)]=value;return tuple(values)

def test_registry_prefix_and_tamper(tmp_path):
    from hnets.action_registry import load_registry
    assert len(CHANNELS_V2)==112 and CHANNELS_V2[:63]==v1.CHANNELS
    assert CHANNELS_V2[63]=='F5' and CHANNELS_V2[111]=='IntlBackslash'
    p=tmp_path/'bad.json';p.write_text('{}')
    with pytest.raises(ValueError):load_registry(p)

def test_continuous_roundtrip_diagonal_and_strict_boundaries():
    s=ActionStepV2('s',0,5.,.3);c=ActionChunkV2('c',(s,),1)
    assert v1.decode_chunk(v1.encode_chunk(c))==c
    assert ActionChunkV2('d',(replace(s,dx=256.,dy=256.),),1).steps[0].dy==256.
    for bad in (True,float('nan'),float('inf')):
        with pytest.raises(ValueError):replace(s,dx=bad)
    with pytest.raises(ValueError):replace(c,steps=(replace(s,dx=256.01),))
    for update in ({'channel_table_hash':'bad'},{'capabilities':(True,)*111},{'label_mask':(True,)*63},{'motion':MotionSpec('GAME_RAW_COUNTS','raw_count',coordinate_transform_id='raw-counts:recording-v1')}):
        with pytest.raises(ValueError):replace(c,**update)
    obj=json.loads(v1.encode_chunk(c));obj['unknown']=1
    with pytest.raises(ValueError):v1.decode_chunk(json.dumps(obj))
    with pytest.raises(ValueError):MotionSpec(motion_unit='raw_count')

def test_explicit_v1_migration_and_format_confusion_rejected():
    old=v1.ActionChunk('a',(v1.ActionStep('s',0,dx=v1.MOTION.values.index(6)),),1)
    encoded=v1.encode_chunk(old);assert v1.encode_chunk(v1.decode_chunk(encoded))==encoded
    converted=from_v1(old,motion=MotionSpec(),capabilities=TRUE112)
    assert converted.steps[0].dx==6 and converted.label_mask==(True,)*63+(False,)*49
    assert to_v1(converted,profile=v1.PROFILE)==old
    with pytest.raises(ValueError):to_v1(replace(converted,steps=(replace(converted.steps[0],dx=.3),)),profile=v1.PROFILE)
    with pytest.raises(ValueError):to_v1(replace(converted,steps=(replace(converted.steps[0],commands=command('F5',1)),)),profile=v1.PROFILE)
    with pytest.raises(ValueError):v1.ActionChunk('bad',(ActionStepV2('s',0),),1)
    with pytest.raises(ValueError):ActionChunkV2('bad',(v1.ActionStep('s',0),),1)
    with pytest.raises(ValueError):v1.VirtualExecutor(state=ActionStateV2(),profile='ui_client_px')
    with pytest.raises(ValueError):create_executor(motion=MotionSpec(),state=v1.ActionState(profile='ui_client_px'))

def test_extended_ownership_taps_cleanup_and_no_pending_restore():
    caps=TRUE112;state=ActionStateV2(supported=caps);ex=create_executor(motion=MotionSpec(),state=state)
    def chunk(name,st,start=0):return ActionChunkV2(name,(st,),1,capabilities=caps,start_ms=start)
    ex.submit(chunk('x',ActionStepV2('0',0,commands=command('F5',3))));ex.advance(0)
    snap=ex.snapshot();assert snap.held[63] and snap.owned[63] and snap.pending_tap[63] and len(snap.supported)==112
    with pytest.raises(ValueError):create_executor(motion=MotionSpec(),state=snap)
    ex.advance(40);assert not ex.snapshot().held[63]
    held=command('F5',1);foreign=ActionStateV2(held=tuple(bool(x) for x in held),supported=caps);other=create_executor(motion=MotionSpec(),state=foreign)
    other.hard_cancel();assert not other.history and other.held[63]
    with pytest.raises(ValueError):ActionStateV2(held=(False,)*112,owned=(True,)+(False,)*111)

def test_raw_compiler_keeps_non_codebook_motion_and_extended_key():
    events=[v1.RawEvent(0,'down','F5'),v1.RawEvent(0,'move',value=(5.,.3)),v1.RawEvent(50,'up','F5')]
    result=compile_continuous(events,motion=MotionSpec(),observed_label_mask=TRUE112)
    assert not result.unsupported and result.steps[0].dx==5. and result.steps[0].dy==.3
    step,carrier=decode_label(encode_label(result.steps[0],motion=MotionSpec(),observed_label_mask=TRUE112));assert step.dx==5. and step.dy==.3 and carrier.action_format=='action-v2'
    assert compile_continuous([v1.RawEvent(0,'move',value=(257,0))],motion=MotionSpec()).unsupported

def test_ties_even_fractional_carry_is_a_preview_only():
    carry=(0.,0.);total=[0,0]
    for _ in range(100):
        delta,carry=quantize_motion((.3,-.3),carry);total=[total[i]+delta[i] for i in range(2)]
    assert total==[30,-30] and max(abs(x) for x in carry)<=.5
    assert quantize_motion((.5,1.5),(0.,0.))[0]==(0,2)


def test_observed_labels_do_not_grant_execution_authority():
    step=ActionStepV2('seen',0,5.,.3,commands=command('F5',1))
    payload=encode_label(step,motion=MotionSpec(),observed_label_mask=TRUE112)
    decoded,label=decode_label(payload)
    assert decoded==step and label.actuator_capabilities is None and label.observed_label_mask[63]
    unsupported=encode_label(step,motion=MotionSpec(),observed_label_mask=TRUE112,actuator_capabilities=FALSE112)
    assert decode_label(unsupported)[1].actuator_capabilities==FALSE112
    with pytest.raises(ValueError):v1.decode_chunk(payload)
    ex=create_executor(motion=MotionSpec(),state=ActionStateV2(supported=TRUE112))
    with pytest.raises(v1.ActionConflict):ex.submit(label)
    assert not ex.history and not any(ex.owned)
    with pytest.raises(ValueError):ActionChunkV2('cannot-authorize',(step,),1,capabilities=FALSE112)


def test_direct_v1_s16_decoder_rejects_v2_before_tensorization():
    import torch
    from hnets.action_hnet import ActionHNetConfig
    from hnets.action_parallel import ParallelActionTrajectoryDecoder
    decoder=ParallelActionTrajectoryDecoder(ActionHNetConfig.parallel(d_center=32,hidden_dim=32,horizon=4))
    with pytest.raises(ValueError,match='Step B'):decoder.pack_states([ActionStateV2()],'cpu',torch.float32)
