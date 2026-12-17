"""CPU contracts: each test covers a named R12 state, codec or model failure."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import unittest
from dataclasses import replace
import torch
torch.set_num_threads(1)
from hnets.action_codec import KEYBOARD, MODIFIERS, ActionConflict, VirtualExecutor, RawEvent, compile_raw_events, encode_chunk, decode_chunk
from hnets.action import ActionState, ActionStep, ActionChunk
from hnets.action_registry import PHYSICAL_CHANNELS as CHANNELS
from hnets.action_head import ActionHead, ActionHeadConfig, ActionCentralAdapter


def _fixture_action_chunk(*args, **kwargs):
    from hnets.action import ActionChunk as Chunk
    kwargs.setdefault('capabilities', (True,) * 112)
    return Chunk(*args, **kwargs)


def commands(**values):
    c = [0]*112
    for key, value in values.items():
        c[CHANNELS.index(key)] = value
    return tuple(c)


def step(sid='s0', offset=0, **kw):
    return ActionStep(sid, offset, **kw)


def chunk(steps, cid='c0', k=None, **kw):
    return _fixture_action_chunk(cid, tuple(steps), len(steps) if k is None else k, **kw)


class CodecTests(unittest.TestCase):
    def test_fractional_motion_and_serialization(self):
        self.assertEqual(len(CHANNELS), 112)
        self.assertEqual(len(set(CHANNELS)), 112)
        a = chunk([step(dx=-.5, dy=.25), step('s1', 50, text='한글🙂')])
        self.assertEqual(decode_chunk(encode_chunk(a)), a)
        with self.assertRaises(ValueError):
            step(dx=float('nan'))
        with self.assertRaises(ValueError):
            chunk([step(dx=257)])
        with self.assertRaises(ValueError):
            decode_chunk('{"unexpected": 1}')

    def test_state_table_and_pending(self):
        for held in (False,True):
            for cmd in range(4):
                state=ActionState(held=(held,)+(False,)*111,owned=(held,)+(False,)*111)
                ex=VirtualExecutor(state=state)
                ex.submit(chunk([step(commands=commands(LMB=cmd))]))
                if held and cmd==3:
                    with self.assertRaises(ActionConflict): ex.advance(0)
                    self.assertTrue(ex.held[0]); continue
                ex.advance(0)
                expected=held if cmd==0 else cmd in (1,3)
                self.assertEqual(ex.held[0],expected)
                ex.advance(40)
                self.assertEqual(ex.held[0],False if cmd==3 else expected)
        ex=VirtualExecutor()
        ex.submit(chunk([step(commands=commands(LMB=3))])); ex.advance(0)
        ex.submit(chunk([step('s1',commands=commands(LMB=3))],cid='new'))
        with self.assertRaises(ActionConflict): ex.advance(0)
        ex.advance(40)
        self.assertFalse(ex.held[0])
        for cmd in (0,1,2):
            ex=VirtualExecutor(); ex.submit(chunk([step(commands=commands(LMB=3))])); ex.advance(0)
            ex.submit(chunk([step('pending',commands=commands(LMB=cmd))],cid='pending'))
            if cmd==1:
                with self.assertRaises(ActionConflict): ex.advance(0)
            else: ex.advance(0)
            ex.advance(40)
            self.assertFalse(ex.held[0])

    def test_golden_joint_order(self):
        cases=[(dict(dx=(8),commands=commands(LMB=3)),['move','down','up']),
               (dict(dx=(8),commands=commands(LMB=1)),['down','move']),
               (dict(commands=commands(LCtrl=1,C=3)),['down','down','up'])]
        for fields,kinds in cases:
            ex=VirtualExecutor(); ex.submit(chunk([step(**fields)])); ex.advance(40)
            self.assertEqual([e.kind for e in ex.history],kinds)
        ex=VirtualExecutor(); ex.submit(chunk([step(commands=commands(LMB=1))])); ex.advance(0)
        ex.submit(chunk([step('end',dx=(8),commands=commands(LMB=2))],cid='end'))
        ex.advance(0)
        self.assertEqual([e.kind for e in ex.history][-2:],['move','up'])
        ex=VirtualExecutor(); ex.submit(chunk([step(commands=commands(LCtrl=1,C=3,LMB=3,W=1))]))
        ex.advance(40)
        self.assertEqual(ex.history[0].channel,'LCtrl')
        self.assertTrue(ex.held[CHANNELS.index('W')])

    def test_replan_cancel_timeout_and_tie(self):
        ex=VirtualExecutor(pulse_ms=50)
        ex.submit(chunk([step(commands=commands(LMB=3))])); ex.advance(0)
        ex.submit(chunk([step('again',50,commands=commands(LMB=1))],cid='next'))
        ex.advance(50)
        self.assertEqual([e.kind for e in ex.history],['down','up','down'])
        self.assertTrue(ex.held[0]); ex.advance(90); self.assertTrue(ex.held[0])
        ex.hard_cancel(); self.assertFalse(any(ex.held))
        held=list((False,)*112); held[CHANNELS.index('W')]=True
        ex=VirtualExecutor(state=ActionState(held=tuple(held)))
        ex.submit(chunk([step(commands=commands(LMB=1))])); ex.advance(0); ex.hard_cancel()
        self.assertTrue(ex.held[CHANNELS.index('W')]); self.assertFalse(ex.held[0])
        self.assertEqual([e.channel for e in ex.history if e.kind=='up'],['LMB'])
        ex=VirtualExecutor(lease_until_ms=20)
        ex.submit(chunk([step(commands=commands(LMB=3))],lease_until_ms=20)); ex.advance(60)
        self.assertEqual([(e.kind,e.time_ms) for e in ex.history],[('down',0),('up',20)])
        ex=VirtualExecutor(); ex.submit(chunk([step(commands=commands(LCtrl=1,C=3)),step('release',50,commands=commands(LCtrl=2))]))
        ex.advance(50)
        self.assertEqual([(e.kind,e.channel) for e in ex.history][-2:],[('up','C'),('up','LCtrl')])

    def test_prefix_replacement_and_history(self):
        for h in (4,8):
            ex=VirtualExecutor()
            ex.submit(chunk([step(str(i),i*50,dx=(1)) for i in range(h)],k=2))
            ex.advance(50)
            ex.submit(chunk([step('replacement',50,dy=(2))],cid='new',start_ms=50))
            ex.advance(500)
            self.assertEqual(len(ex.history),3)
            self.assertEqual([e.value for e in ex.history],[(1,0),(1,0),(0,2)])

    def test_raw_fidelity(self):
        raw=tuple(RawEvent(t,k,'LMB',0) for t,k in [(0,'down'),(10,'up'),(20,'down'),(30,'up')])
        result=compile_raw_events(raw)
        self.assertEqual(result.raw,raw); self.assertTrue(result.unsupported)
        raw=(RawEvent(0,'wheel','',1),RawEvent(10,'wheel','',-1))
        self.assertTrue(compile_raw_events(raw).unsupported)
        raw=(RawEvent(0,'down','A',0),RawEvent(10,'up','A',0))
        result=compile_raw_events(raw)
        self.assertFalse(result.unsupported)
        self.assertEqual(result.steps[0].commands[CHANNELS.index('A')],3)
        raw=(RawEvent(0,'move','',(8,0)),RawEvent(10,'down','LMB'),RawEvent(30,'up','LMB'))
        self.assertFalse(compile_raw_events(raw).unsupported)
        raw=(RawEvent(0,'down','A'),RawEvent(60,'down','A'))
        self.assertTrue(compile_raw_events(raw).unsupported)

    def test_execution_boundary_and_dedup(self):
        for kw in [dict(source='wrong'),dict(target='wrong'),dict(obs_id='old'),dict(profile='wrong')]:
            with self.assertRaises((ActionConflict, ValueError)): VirtualExecutor().submit(chunk([step()],**kw))
        ex=VirtualExecutor(); a=chunk([step(dx=(1))])
        ex.submit(a); ex.advance(0); ex.submit(a); ex.advance(0)
        self.assertEqual(len(ex.history),1)
        allowed=(False,)+(True,)*111
        ex=VirtualExecutor(allowed=allowed)
        ex.submit(chunk([step(commands=commands(LMB=1))]))
        with self.assertRaises(ActionConflict): ex.advance(0)
        self.assertFalse(any(ex.held))
        ex=VirtualExecutor(); ex.submit(a); ex.obs_id='changed'
        with self.assertRaises(ActionConflict): ex.advance(0)

    def test_unicode_and_kind_boundaries(self):
        for text in ('한글🙂',''):
            a=chunk([step(text=text)])
            self.assertEqual(decode_chunk(encode_chunk(a)),a)
            ex=VirtualExecutor(text_focus=True); ex.submit(a); ex.advance(0)
            self.assertEqual(ex.history[0].value,text)
        with self.assertRaises(ValueError): step(text='가'*1000)
        ex=VirtualExecutor(text_focus=True)
        ex.submit(chunk([step(commands=commands(LCtrl=1))])); ex.advance(0)
        ex.submit(chunk([step('text',text='한글')],cid='text'))
        with self.assertRaises(ActionConflict): ex.advance(0)
        with self.assertRaises(ValueError): step(text='a',dx=(1))
        ex=VirtualExecutor()
        for kind in ('IDLE','PAD','NO_UPDATE','SOURCE_MISSING'):
            ex.submit(chunk([step(kind,kind=kind)],cid=kind)); ex.advance(0)
        self.assertFalse(ex.history)


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.net=ActionHead(ActionHeadConfig(d_center=64,hidden_dim=48,horizon=4))
        self.states=[ActionState(kind='PAD',text_ready=True,text_focus=True),ActionState(kind='IDLE',text_ready=True,text_focus=True)]
        self.center=torch.randn(2,1,64)
        self.targets={'channel_label_mask':torch.ones(2,4,112,dtype=torch.bool),
                      'training_capabilities':torch.ones(2,4,112,dtype=torch.bool),
                      'dx':torch.full((2,4),0,dtype=torch.long),'dy':torch.full((2,4),0,dtype=torch.long),
                      'channels':torch.zeros(2,4,112,dtype=torch.long),'wheel':torch.zeros(2,4,dtype=torch.long),
                      'text':torch.zeros(2,4)}

    def test_gradients_and_shared_rollout(self):
        result=self.net.compute_action_losses(self.center,self.states,self.targets)
        result['loss'].backward()
        for head in ('xy_head','channel_head','wheel_head','text_head'):
            g=getattr(self.net.decoder,head).weight.grad
            self.assertIsNotNone(g); self.assertGreater(g.abs().sum().item(),0)
        self.assertGreater(self.net.state_encoder.kind.weight.grad.abs().sum().item(),0)
        self.net.eval()
        a=self.net(self.center,self.states)
        b=self.net.generate_action_chunk(self.center,self.states,commit_prefix=2,prepared_text=['한글','🙂'])
        for key in ('coarse_logits','channel_logits','wheel_logits','text_commit_gate'):
            self.assertLess((a[key]-b[key]).abs().max().item(),1e-5)
        self.assertEqual(b['channel_logits'].shape,(2,4,112,4))
        self.assertEqual(b['commit_mask'].sum().item(),4)

    def test_all_padding_short_batch_and_feasibility(self):
        valid=torch.tensor([[True,False,False,False],[False]*4])
        r=self.net.compute_action_losses(self.center,self.states,self.targets,valid_steps=valid)
        self.assertTrue(torch.isfinite(r['loss']))
        zero=self.net.compute_action_losses(self.center,self.states,self.targets,valid_steps=torch.zeros(2,4,dtype=torch.bool))
        self.assertEqual(zero['loss'].item(),0); zero['loss'].backward()
        held=(True,)+(False,)*111
        supported=(True,False)+(True,)*110
        st=[ActionState(held=held,supported=supported)]
        o=self.net.generate_action_chunk(self.center[:1],st)
        self.assertFalse((o['commands'][:,:,1]!=0).any())
        self.assertNotEqual(o['commands'][0,0,0].item(),3)
        expected=(torch.tensor([st[0].cursor_uv])+o['motion'].sum(1)/255).clamp(0,1)
        torch.testing.assert_close(o['wp_uv'],expected)

    def test_bridge_metadata_batch_and_frozen_gradient(self):
        from hnets.model import CenterSpec, HierarchicalHNetConfig, HierarchicalHNetLM
        cfg=HierarchicalHNetConfig(stages=(),center=CenterSpec(dim=64,pattern='GA',head_dim=16,kv_ratio=2,n_sinks=2,gdn_chunk_size=8,gate_rank=16,lattice_dim=16),n_depth_regs=2,attnres_dyn_rank=8)
        center=HierarchicalHNetLM(cfg).body.eval()
        adapter=ActionCentralAdapter(64)
        tokens=self.net.state_encoder(self.states[:1])
        batch=adapter.forward_center(center,tokens,cum_ratio=.5)
        stream,state=adapter.append_action_to_center(center,tokens,cum_ratio=.5)
        self.assertLess((batch-stream).abs().max().item(),1e-5)
        meta=dict(state,has_vision=True,last_raw_text_byte_pos=9,last_raw_audio_meta={'utterance':2},has_audio=True)
        _,new=adapter.append_action_to_center(center,tokens,meta,cum_ratio=.5)
        for k in ('has_vision','last_raw_text_byte_pos','last_raw_audio_meta','has_audio'):
            self.assertEqual(new[k],meta[k])
        for p in center.parameters(): p.requires_grad_(False)
        y,_=adapter.append_action_to_center(center,tokens)
        y.square().sum().backward()
        self.assertGreater(adapter.proj.weight.grad.abs().sum().item(),0)
        self.assertTrue(all(p.grad is None for p in center.parameters()))

    def test_real_modal_interleave_and_default_compile(self):
        from hnets.model import CenterSpec, HierarchicalHNetConfig, HierarchicalHNetLM
        from hnets.vision_hit import CentralPrefixAdapter, VisionPacket
        from hnets.audio_hnet import AudioCentralAdapter, AudioPacket
        cfg=HierarchicalHNetConfig(stages=(),center=CenterSpec(dim=64,pattern='GA',head_dim=16,kv_ratio=2,n_sinks=2,gdn_chunk_size=8,gate_rank=16,lattice_dim=16),n_depth_regs=2,attnres_dyn_rank=8)
        c=HierarchicalHNetLM(cfg).body.eval()
        va=CentralPrefixAdapter(64); aa=AudioCentralAdapter(64,6)
        _,s=va.append_text_to_center(c,torch.randn(1,2,64),byte_pos=torch.tensor([[0,2]]))
        vp=VisionPacket(torch.randn(1,2,64),torch.ones(1,2,dtype=torch.bool),torch.rand(1,2,2),torch.ones(1,2,16)/16)
        _,s=va.append_vision_to_center(c,vp,s)
        ap=AudioPacket(torch.randn(1,2,64),torch.ones(1,2,dtype=torch.bool),torch.tensor([[0,3]]),torch.zeros(1,2,6),torch.zeros(1,2,dtype=torch.bool))
        _,s=aa.append_audio_to_center(c,ap,s)
        s.update(last_raw_audio_meta={'utterance':3},custom_session='keep')
        meta={k:v for k,v in s.items() if k not in ('blocks','last_byte_pos','count')}
        _,ns=self.net.central_adapter.append_action_to_center(c,self.net.state_encoder(self.states[:1]),s)
        for k,v in meta.items(): self.assertEqual(ns[k],v)
        _,end=va.append_text_to_center(c,torch.randn(1,1,64),ns,byte_pos=torch.tensor([[4]]))
        self.assertGreater(end['count'],s['count'])
        full=ActionHead()
        counts={name:sum(p.numel() for p in getattr(full,name).parameters()) for name in ('state_encoder','central_adapter','decoder')}
        print('ACTION_PARAMETERS',json.dumps(dict(counts,total=sum(counts.values()))))
        default=full.generate_action_chunk(torch.randn(1,1,1024),[ActionState(supported=(True,)*112)],commit_prefix=2,compile_program=True)
        self.assertEqual(default['channel_logits'].shape,(1,4,112,4))
        for h in (4,8):
            model=ActionHead(ActionHeadConfig(d_center=64,hidden_dim=48,horizon=h))
            proposal=model.generate_action_chunk(torch.randn(2,1,64),[ActionState(),ActionState()],commit_prefix=2,compile_program=True)
            self.assertEqual(len(proposal['programs']),2)
            self.assertEqual(len(proposal['chunks'][0].steps),h)

    def test_geometry_and_live_virtual_cleanup(self):
        a=ActionState(width=256,height=256)
        b=ActionState(width=512,height=512)
        self.assertFalse(torch.allclose(self.net.state_encoder([a]),self.net.state_encoder([b])))
        ex=VirtualExecutor()
        ex.submit(chunk([step(commands=commands(LMB=3))])); ex.advance(0)
        state=ex.snapshot()
        # Existing cleanup is passed by ownership, never reconstructed without time.
        result=self.net.generate_action_chunk(self.center[:1],[state],commit_prefix=1,
            compile_program=True,virtual_executors=[ex])
        self.assertTrue(any(e.kind=='up' and e.channel=='LMB' for e in result['programs'][0]))

    def test_standalone_modifier_tap_is_supported(self):
        with torch.no_grad():
            self.net.decoder.channel_head.weight.zero_()
            bias=self.net.decoder.channel_head.bias.view(112,4)
            bias.zero_(); bias[:,0]=10
            bias[CHANNELS.index('LCtrl'),0]=0
            bias[CHANNELS.index('LCtrl'),3]=20
        result=self.net.generate_action_chunk(self.center[:1],[ActionState(supported=(True,)*112)],commit_prefix=1,compile_program=True)
        self.assertEqual(result['commands'][0,0,CHANNELS.index('LCtrl')].item(),3)
        self.assertEqual([(e.kind,e.channel) for e in result['programs'][0] if e.channel=='LCtrl'],[('down','LCtrl'),('up','LCtrl')])

    def test_review_regressions_modifier_loss_and_all_released_session(self):
        # 1) All 6 standalone modifier taps must remain trainable (not masked infeasible).
        with torch.no_grad():
            self.net.decoder.channel_head.weight.zero_()
            bias=self.net.decoder.channel_head.bias.view(112,4)
            bias.zero_(); bias[:,0]=10
        for mod_name in ('LShift','RShift','LCtrl','RCtrl','LAlt','RAlt'):
            t=dict(channel_label_mask=torch.ones(1,4,112,dtype=torch.bool),
                   training_capabilities=torch.ones(1,4,112,dtype=torch.bool),dx=torch.full((1,4),0),dy=torch.full((1,4),0),
                   channels=torch.zeros(1,4,112,dtype=torch.long),
                   wheel=torch.zeros(1,4,dtype=torch.long),
                   text=torch.zeros(1,4,dtype=torch.long))
            t['channels'][0,0,CHANNELS.index(mod_name)]=3
            out=self.net.compute_action_losses(self.center[:1],[ActionState(supported=(True,)*112)],t)
            self.assertEqual(out['masked_infeasible_targets'].item(),0,f'{mod_name} tap masked infeasible')
            self.assertTrue(bool(out['feasible'][0,0,CHANNELS.index(mod_name),3]))
        # 2) ALL_RELEASED releases owned holds without permanently closing executor.
        foreign=tuple(i==CHANNELS.index('A') for i in range(112))
        ex=VirtualExecutor(state=ActionState(held=foreign,owned=(False,)*112))
        ex.submit(chunk([step('s0',0,commands=commands(W=1,LShift=1)),step('s1',50,kind='ALL_RELEASED')],k=2))
        ex.advance(50)
        self.assertEqual(ex.held[CHANNELS.index('W')],False)
        self.assertEqual(ex.held[CHANNELS.index('LShift')],False)
        self.assertEqual(ex.held[CHANNELS.index('A')],True)
        ex.submit(chunk([step('s2',0,commands=commands(LMB=3))],cid='c2',start_ms=100))
        ev=ex.advance(150)
        self.assertTrue(any(e.kind=='down' and e.channel=='LMB' for e in ev))

if __name__=='__main__':
    unittest.main()
