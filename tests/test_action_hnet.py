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
from hnets.action_codec import (
    CHANNELS, KEYBOARD, MODIFIERS, MOTION, ZERO, ActionState, ActionStep,
    ActionChunk, ActionConflict, VirtualExecutor, RawEvent, compile_raw_events,
    encode_chunk, decode_chunk,
)
from hnets.action_hnet import ActionHNet, ActionHNetConfig, ActionCentralAdapter


def commands(**values):
    c = [0] * 63
    for key, value in values.items():
        c[CHANNELS.index(key)] = value
    return tuple(c)


def step(sid='s0', offset=0, **kw):
    return ActionStep(sid, offset, **kw)


def chunk(steps, cid='c0', k=None, **kw):
    return ActionChunk(cid, tuple(steps), len(steps) if k is None else k, **kw)


class CodecTests(unittest.TestCase):
    def test_codebook_and_serialization(self):
        self.assertEqual((len(CHANNELS), len(KEYBOARD), len(MOTION.values)), (63,60,33))
        self.assertEqual(len(set(CHANNELS)),63)
        self.assertEqual(MOTION.values,tuple(sorted(set(MOTION.values))))
        for i, value in enumerate(MOTION.values):
            self.assertEqual(MOTION.quantize(value),i)
            self.assertEqual(MOTION.quantize(-value),32-i)
            lo,hi=MOTION.cell_bounds(i)
            for x in (lo,hi,(lo+hi)/2):
                self.assertLessEqual(abs(x-value),MOTION.error_bound(i)+1e-9)
        self.assertEqual(MOTION.quantize(999),32)
        self.assertEqual(MOTION.quantize(-999),0)
        self.assertEqual(MOTION.quantize(.5),ZERO)
        self.assertEqual(MOTION.quantize(-.5),ZERO)
        with self.assertRaises(ValueError): MOTION.quantize(float('nan'))
        a=chunk([step(),step('s1',50,text='한글🙂')])
        self.assertEqual(decode_chunk(encode_chunk(a)),a)
        with self.assertRaises(ValueError): decode_chunk('{"unexpected": 1}')

    def test_state_table_and_pending(self):
        for held in (False,True):
            for cmd in range(4):
                state=ActionState(held=(held,)+(False,)*62,owned=(held,)+(False,)*62)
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
        cases=[(dict(dx=MOTION.quantize(8),commands=commands(LMB=3)),['move','down','up']),
               (dict(dx=MOTION.quantize(8),commands=commands(LMB=1)),['down','move']),
               (dict(commands=commands(LCtrl=1,C=3)),['down','down','up'])]
        for fields,kinds in cases:
            ex=VirtualExecutor(); ex.submit(chunk([step(**fields)])); ex.advance(40)
            self.assertEqual([e.kind for e in ex.history],kinds)
        ex=VirtualExecutor(); ex.submit(chunk([step(commands=commands(LMB=1))])); ex.advance(0)
        ex.submit(chunk([step('end',dx=MOTION.quantize(8),commands=commands(LMB=2))],cid='end'))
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
        held=list((False,)*63); held[CHANNELS.index('W')]=True
        ex=VirtualExecutor(state=ActionState(held=tuple(held)))
        ex.submit(chunk([step(commands=commands(LMB=1))])); ex.advance(0); ex.hard_cancel()
        self.assertTrue(ex.held[CHANNELS.index('W')]); self.assertFalse(ex.held[0])
        self.assertEqual([e.channel for e in ex.history if e.kind=='up'],['LMB'])
        ex=VirtualExecutor(lease_until_ms=20)
        ex.submit(chunk([step(commands=commands(LMB=3))],lease_until_ms=20)); ex.advance(60)
        self.assertEqual([(e.kind,e.time_ms) for e in ex.history],[('down',0),('up',20)])
        ex=VirtualExecutor(); ex.submit(chunk([step(commands=commands(LCtrl=1,C=3)),step('release',10,commands=commands(LCtrl=2))]))
        ex.advance(40)
        self.assertEqual([(e.kind,e.channel) for e in ex.history][-2:],[('up','C'),('up','LCtrl')])

    def test_prefix_replacement_and_history(self):
        for h in (4,8):
            ex=VirtualExecutor()
            ex.submit(chunk([step(str(i),i*50,dx=MOTION.quantize(1)) for i in range(h)],k=2))
            ex.advance(50)
            ex.submit(chunk([step('replacement',50,dy=MOTION.quantize(2))],cid='new',start_ms=50))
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
            with self.assertRaises(ActionConflict): VirtualExecutor().submit(chunk([step()],**kw))
        ex=VirtualExecutor(); a=chunk([step(dx=MOTION.quantize(1))])
        ex.submit(a); ex.advance(0); ex.submit(a); ex.advance(0)
        self.assertEqual(len(ex.history),1)
        allowed=(False,)+(True,)*62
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
        with self.assertRaises(ValueError): step(text='a',dx=MOTION.quantize(1))
        ex=VirtualExecutor()
        for kind in ('IDLE','PAD','NO_UPDATE','SOURCE_MISSING'):
            ex.submit(chunk([step(kind,kind=kind)],cid=kind)); ex.advance(0)
        self.assertFalse(ex.history)


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.net=ActionHNet(ActionHNetConfig(d_center=64,hidden_dim=48,horizon=4))
        self.states=[ActionState(kind='PAD',text_ready=True,text_focus=True),ActionState(kind='IDLE',text_ready=True,text_focus=True)]
        self.center=torch.randn(2,1,64)
        self.targets={'dx':torch.full((2,4),ZERO,dtype=torch.long),'dy':torch.full((2,4),ZERO,dtype=torch.long),
                      'channels':torch.zeros(2,4,63,dtype=torch.long),'wheel':torch.zeros(2,4,dtype=torch.long),
                      'text':torch.zeros(2,4)}

    def test_gradients_and_shared_rollout(self):
        result=self.net.compute_action_losses(self.center,self.states,self.targets)
        result['loss'].backward()
        for head in ('dx_head','dy_head','channel_head','wheel_head','text_head'):
            g=getattr(self.net.decoder,head).weight.grad
            self.assertIsNotNone(g); self.assertGreater(g.abs().sum().item(),0)
        for name in ('ACTION_PAD','ACTION_IDLE'):
            self.assertGreater(getattr(self.net.state_encoder,name).grad.abs().sum().item(),0)
        self.net.eval()
        a=self.net(self.center,self.states)
        b=self.net.generate_action_chunk(self.center,self.states,commit_prefix=2,prepared_text=['한글','🙂'])
        for key in ('dx_logits','dy_logits','channel_logits','wheel_logits','text_commit_gate'):
            self.assertLess((a[key]-b[key]).abs().max().item(),1e-5)
        self.assertEqual(b['channel_logits'].shape,(2,4,63,4))
        self.assertEqual(b['commit_mask'].sum().item(),4)

    def test_all_padding_short_batch_and_feasibility(self):
        valid=torch.tensor([[True,False,False,False],[False]*4])
        r=self.net.compute_action_losses(self.center,self.states,self.targets,valid_steps=valid)
        self.assertTrue(torch.isfinite(r['loss']))
        zero=self.net.compute_action_losses(self.center,self.states,self.targets,valid_steps=torch.zeros(2,4,dtype=torch.bool))
        self.assertEqual(zero['loss'].item(),0); zero['loss'].backward()
        held=(True,)+(False,)*62
        supported=(True,False)+(True,)*61
        st=[ActionState(held=held,supported=supported)]
        o=self.net.generate_action_chunk(self.center[:1],st)
        self.assertFalse((o['commands'][:,:,1]!=0).any())
        self.assertNotEqual(o['commands'][0,0,0].item(),3)
        delta=o['cursor_after']-o['cursor_before']
        expected=(o['cursor_before']+o['motion']/255).clamp(0,1)-o['cursor_before']
        self.assertTrue(torch.allclose(delta,expected))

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
        full=ActionHNet()
        counts={name:sum(p.numel() for p in getattr(full,name).parameters()) for name in ('state_encoder','central_adapter','decoder')}
        print('ACTION_V01_PARAMETERS',json.dumps(dict(counts,total=sum(counts.values()))))
        default=full.generate_action_chunk(torch.randn(1,1,1024),[ActionState()],commit_prefix=2,compile_program=True)
        self.assertEqual(default['channel_logits'].shape,(1,8,63,4))
        for h in (4,8):
            model=ActionHNet(ActionHNetConfig(d_center=64,hidden_dim=48,horizon=h))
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
            bias=self.net.decoder.channel_head.bias.view(63,4)
            bias.zero_(); bias[:,0]=10
            bias[CHANNELS.index('LCtrl'),0]=0
            bias[CHANNELS.index('LCtrl'),3]=20
        result=self.net.generate_action_chunk(self.center[:1],[ActionState()],commit_prefix=1,compile_program=True)
        self.assertEqual(result['commands'][0,0,CHANNELS.index('LCtrl')].item(),3)
        self.assertEqual([(e.kind,e.channel) for e in result['programs'][0] if e.channel=='LCtrl'],[('down','LCtrl'),('up','LCtrl')])

    def test_review_regressions_modifier_loss_and_all_released_session(self):
        # 1) All 6 standalone modifier taps must remain trainable (not masked infeasible).
        with torch.no_grad():
            self.net.decoder.channel_head.weight.zero_()
            bias=self.net.decoder.channel_head.bias.view(63,4)
            bias.zero_(); bias[:,0]=10
        for mod_name in ('LShift','RShift','LCtrl','RCtrl','LAlt','RAlt'):
            t=dict(dx=torch.full((1,4),ZERO),dy=torch.full((1,4),ZERO),
                   channels=torch.zeros(1,4,63,dtype=torch.long),
                   wheel=torch.zeros(1,4,dtype=torch.long),
                   text=torch.zeros(1,4,dtype=torch.long))
            t['channels'][0,0,CHANNELS.index(mod_name)]=3
            out=self.net.compute_action_losses(self.center[:1],[ActionState()],t)
            self.assertEqual(out['masked_infeasible_targets'].item(),0,f'{mod_name} tap masked infeasible')
            self.assertTrue(bool(out['feasible'][0,0,CHANNELS.index(mod_name),3]))
        # 2) ALL_RELEASED releases owned holds without permanently closing executor.
        foreign=tuple(i==CHANNELS.index('A') for i in range(63))
        ex=VirtualExecutor(state=ActionState(held=foreign,owned=(False,)*63))
        ex.submit(chunk([step('s0',0,commands=commands(W=1,LShift=1)),step('s1',50,kind='ALL_RELEASED')],k=2))
        ex.advance(50)
        self.assertEqual(ex.held[CHANNELS.index('W')],False)
        self.assertEqual(ex.held[CHANNELS.index('LShift')],False)
        self.assertEqual(ex.held[CHANNELS.index('A')],True)
        ex.submit(chunk([step('s2',0,commands=commands(LMB=3))],cid='c2',start_ms=100))
        ev=ex.advance(150)
        self.assertTrue(any(e.kind=='down' and e.channel=='LMB' for e in ev))

    def test_s3_opt_in_preset_gradients_rollout_and_strict_compat(self):
        # 1) Default ActionHNetConfig must remain strictly free of S3 modules.
        base_keys=set(self.net.state_dict().keys())
        for forbidden in ('angle_head','speed_head','wp_head','motion_to_btn',
                          'hands_ctx_proj','hands_btn_proj','local_ch_state'):
            self.assertFalse(any(forbidden in k for k in base_keys), f'default leaked {forbidden}')

        # 2) S3 preset forward, loss, and gradients across all new heads.
        torch.manual_seed(42)
        s3_cfg=ActionHNetConfig.s3(d_center=64,hidden_dim=48,horizon=4)
        s3=ActionHNet(s3_cfg)
        held_lctrl=tuple(i==CHANNELS.index('LCtrl') for i in range(63))
        states=[
            ActionState(cursor_uv=(0.25,0.5),held=held_lctrl,owned=held_lctrl,text_ready=True,text_focus=True),
            ActionState(cursor_uv=(0.75,0.25),text_ready=True,text_focus=True),
        ]
        targets=dict(
            dx=torch.tensor([[MOTION.quantize(16),MOTION.quantize(-8),ZERO,MOTION.quantize(4)],
                             [ZERO,MOTION.quantize(12),MOTION.quantize(2),ZERO]],dtype=torch.long),
            dy=torch.tensor([[MOTION.quantize(-8),MOTION.quantize(16),ZERO,MOTION.quantize(-2)],
                             [ZERO,MOTION.quantize(4),MOTION.quantize(-6),ZERO]],dtype=torch.long),
            channels=torch.zeros(2,4,63,dtype=torch.long),
            wheel=torch.zeros(2,4,dtype=torch.long),
            text=torch.zeros(2,4,dtype=torch.long),
        )
        targets['channels'][0,0,CHANNELS.index('LCtrl')]=2
        targets['channels'][1,1,CHANNELS.index('LMB')]=3
        res=s3.compute_action_losses(self.center,states,targets)
        self.assertTrue(torch.isfinite(res['loss']))
        for k in ('speed','angle','dx','dy','channels','wheel','text','wp'):
            self.assertIn(k,res['losses'])
        res['loss'].backward()
        for attr in ('angle_head','angle_to_speed','speed_head','channel_head','wheel_head','text_head',
                     'hands_ctx_proj','hands_btn_proj','local_ch_state'):
            g=getattr(s3.decoder,attr).weight.grad
            self.assertIsNotNone(g,f'missing grad on {attr}')
            self.assertGreater(g.abs().sum().item(),0,f'zero grad on {attr}')
        self.assertGreater(s3.decoder.wp_head[0].weight.grad.abs().sum().item(),0)
        self.assertGreater(s3.decoder.motion_to_btn[0].weight.grad.abs().sum().item(),0)

        # 3) All-padding batch yields exact zero loss and finite gradients.
        s3.zero_grad()
        z=s3.compute_action_losses(self.center,states,targets,valid_steps=torch.zeros(2,4,dtype=torch.bool))
        self.assertEqual(z['loss'].item(),0.0)
        z['loss'].backward()

        # 4) Shared rollout parity + first_step_only(commit=1) + VirtualExecutor compile.
        s3.eval()
        a=s3(self.center,states)
        b=s3.generate_action_chunk(self.center,states,commit_prefix=2,prepared_text=['한글','🙂'])
        for key in ('angle_logits','speed_logits','channel_logits','wheel_logits','text_commit_gate','wp_uv'):
            self.assertLess((a[key]-b[key]).abs().max().item(),1e-5)
        st_notext=[ActionState(cursor_uv=(0.3,0.4)),ActionState(cursor_uv=(0.6,0.7))]
        c1=s3.generate_action_chunk(self.center,st_notext,commit_prefix=1,first_step_only=True,compile_program=True)
        self.assertEqual(c1['angle_logits'].shape,(2,1,24))
        self.assertEqual(c1['speed_logits'].shape,(2,1,17))
        self.assertEqual(len(c1['programs']),2)

    def test_s16_parallel_no_gru_preset_multitoken_ste_and_split_head(self):
        torch.manual_seed(77)
        pcfg=ActionHNetConfig.parallel(d_center=64,hidden_dim=48,horizon=4)
        pnet=ActionHNet(pcfg)
        # Ensure t=0 does not consume the single text commit slot or randomly hold a modifier.
        with torch.no_grad():
            pnet.decoder.t0_text_head.bias.fill_(-5.0)
            pnet.decoder.t0_channel_head.bias.view(63,4)[:,0].fill_(4.0)
        # 1) Strictly zero GRUCell modules anywhere in the parallel action model.
        self.assertEqual(sum(1 for m in pnet.modules() if isinstance(m,torch.nn.GRUCell)),0)

        # 2) Multi-token [B, N, D] input with central_mask (Vision-in-context + Brain prefix).
        multi=torch.randn(2,12,64,requires_grad=True)
        cmask=torch.ones(2,12,dtype=torch.bool)
        cmask[1,8:]=False
        held_lctrl=tuple(i==CHANNELS.index('LCtrl') for i in range(63))
        states=[
            ActionState(cursor_uv=(0.25,0.5),held=held_lctrl,owned=held_lctrl,text_ready=True,text_focus=True),
            ActionState(cursor_uv=(0.75,0.25),text_ready=True,text_focus=True),
        ]
        targets=dict(
            dx=torch.tensor([[MOTION.quantize(16),MOTION.quantize(-8),ZERO,MOTION.quantize(4)],
                             [ZERO,MOTION.quantize(12),MOTION.quantize(2),ZERO]],dtype=torch.long),
            dy=torch.tensor([[MOTION.quantize(-8),MOTION.quantize(16),ZERO,MOTION.quantize(-2)],
                             [ZERO,MOTION.quantize(4),MOTION.quantize(-6),ZERO]],dtype=torch.long),
            channels=torch.zeros(2,4,63,dtype=torch.long),
            wheel=torch.zeros(2,4,dtype=torch.long),
            text=torch.zeros(2,4,dtype=torch.long),
        )
        targets['channels'][0,0,CHANNELS.index('LCtrl')]=2
        targets['channels'][1,1,CHANNELS.index('LMB')]=3
        res=pnet.compute_action_losses(multi,states,targets,central_mask=cmask)
        self.assertTrue(torch.isfinite(res['loss']))
        for k in ('speed','angle','dx','dy','channels','wheel','text','wp'):
            self.assertIn(k,res['losses'])
        res['loss'].backward()
        self.assertIsNotNone(multi.grad)
        self.assertEqual(multi.grad[1,8:].abs().sum().item(),0.0)
        self.assertGreater(multi.grad[1,:8].abs().sum().item(),0.0)
        for attr in ('angle_head','angle_to_speed','speed_head','channel_head','wheel_head','text_head',
                     't0_angle_head','t0_angle_to_speed','t0_speed_head','t0_channel_head',
                     't0_wheel_head','t0_text_head','hands_ctx_proj','hands_btn_proj',
                     't0_hands_btn_proj','local_ch_state','t0_local_ch_state'):
            g=getattr(pnet.decoder,attr).weight.grad
            self.assertIsNotNone(g,f'missing grad on {attr}')
            self.assertGreater(g.abs().sum().item(),0,f'zero grad on {attr}')
        self.assertGreater(pnet.decoder.token_pool.out_proj.weight.grad.abs().sum().item(),0)
        self.assertGreater(pnet.decoder.t0_motion_to_btn[0].weight.grad.abs().sum().item(),0)
        self.assertGreater(pnet.decoder.motion_to_btn[0].weight.grad.abs().sum().item(),0)

        # 3) All-False central_mask row raises explicit ValueError.
        bad_mask=torch.ones(2,12,dtype=torch.bool)
        bad_mask[0]=False
        with self.assertRaises(ValueError):
            pnet(multi.detach(),states,central_mask=bad_mask)

        # 4) All-padding batch yields exact zero loss and finite gradients.
        pnet.zero_grad()
        z=pnet.compute_action_losses(self.center,states,targets,valid_steps=torch.zeros(2,4,dtype=torch.bool))
        self.assertEqual(z['loss'].item(),0.0)
        z['loss'].backward()

        # 5) Single-token [B,1,D] & multi-token [B,N,D] eval parity + first_step_only + VirtualExecutor compile.
        pnet.eval()
        m_det=multi.detach()
        a=pnet(m_det,states,central_mask=cmask)
        b=pnet.generate_action_chunk(m_det,states,commit_prefix=2,prepared_text=['한글','🙂'],central_mask=cmask)
        for key in ('angle_logits','speed_logits','channel_logits','wheel_logits','text_commit_gate','wp_uv'):
            self.assertLess((a[key]-b[key]).abs().max().item(),1e-5)
        st_notext=[ActionState(cursor_uv=(0.3,0.4)),ActionState(cursor_uv=(0.6,0.7))]
        c1=pnet.generate_action_chunk(m_det,st_notext,commit_prefix=1,first_step_only=True,
                                      compile_program=True,central_mask=cmask)
        self.assertEqual(c1['angle_logits'].shape,(2,1,24))
        self.assertEqual(c1['speed_logits'].shape,(2,1,17))
        self.assertEqual(len(c1['programs']),2)


if __name__=='__main__':
    unittest.main()
