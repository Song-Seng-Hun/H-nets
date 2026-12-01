"""CPU integration and real spawn tests; no torch import at module startup."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
import multiprocessing as mp
import time
from dataclasses import replace,asdict
from hnets.action_codec import ActionStep,CHANNELS,ZERO,MOTION
from hnets.action_handover import ActionProposal,HandoverExecutor,VirtualClock,SharedVirtualClock,AcceptAck,RejectAck,worker_main,put_latest


def cmd(**kw):
    a=[0]*63
    for k,v in kw.items(): a[CHANNELS.index(k)]=v
    return tuple(a)


def proposal(snapshot,steps=None,**kw):
    fields=dict(proposal_id='p'+str(snapshot.seq),session_epoch=snapshot.session_epoch,
        steps=tuple(steps or (ActionStep('0',0,dx=MOTION.quantize(1)),)),commit_prefix=1,
        obs_ms=snapshot.now_ms,max_obs_age_ms=200,base_snapshot_seq=snapshot.seq,
        source=snapshot.source,target=snapshot.target,obs_id=snapshot.obs_id,profile=snapshot.profile,
        geometry_version=snapshot.geometry_version,focus_version=snapshot.focus_version,lease_id=snapshot.lease_id)
    fields.update(kw)
    return ActionProposal(**fields)


def send_then_exit(mailbox,p):
    """A simulated model producer that really exits after its one proposal."""
    put_latest(mailbox,p)


class HandoverTests(unittest.TestCase):
    def test_receive_binding_and_freshness(self):
        clock=VirtualClock(); ex=HandoverExecutor(clock=clock)
        snap=ex.snapshot(); clock.value=80
        ack=ex.receive(proposal(snap))
        self.assertIsInstance(ack,AcceptAck); self.assertEqual(ack.start_ms,100)
        clock.value=100; ex.tick()
        self.assertEqual(ex.executor.history[-1].value,(1,0))
        clock.value=400
        self.assertIsInstance(ex.receive(proposal(snap,proposal_id='stale')),RejectAck)

    def test_stall_drops_policy_but_finishes_cleanup(self):
        clock=VirtualClock(); ex=HandoverExecutor(clock=clock)
        s=ex.snapshot()
        steps=(ActionStep('0',0,commands=cmd(LMB=3)),)+tuple(ActionStep(str(i),i*50,dx=MOTION.quantize(1)) for i in range(1,4))
        self.assertIsInstance(ex.receive(proposal(s,steps,commit_prefix=4)),AcceptAck)
        ex.tick(); clock.value=300; ex.tick()
        self.assertEqual([e.kind for e in ex.executor.history],['down','up'])
        self.assertEqual(ex.executor.history[-1].time_ms,300)
        self.assertEqual(ex.cleanup_delays[-1]['delay_ms'],260)
        self.assertEqual(len(ex.dropped_steps),3)

    def test_cleanup_compatible_and_context_mismatch(self):
        clock=VirtualClock(); ex=HandoverExecutor(clock=clock)
        self.assertIsInstance(ex.receive(proposal(ex.snapshot(),[ActionStep('tap',0,commands=cmd(LMB=3))])),AcceptAck)
        ex.tick(); before=ex.snapshot(); clock.value=80
        self.assertIsInstance(ex.receive(proposal(before,proposal_id='after-cleanup')),AcceptAck)
        current=ex.snapshot(); ex.set_context(focus_version=1)
        ack=ex.receive(proposal(current,proposal_id='wrong-focus'))
        self.assertIsInstance(ack,RejectAck); self.assertEqual(ack.snapshot.focus_version,1)
        current=ex.snapshot(); ex.set_context(target='other')
        self.assertIsInstance(ex.receive(proposal(current,proposal_id='wrong-target')),RejectAck)
        current=ex.snapshot(); ex.executor.held[CHANNELS.index('W')]=True
        self.assertIsInstance(ex.receive(proposal(current,proposal_id='wrong-held')),RejectAck)

    def test_heartbeat_cannot_renew_intent_lease(self):
        clock=VirtualClock(); ex=HandoverExecutor(clock=clock,lease_until_ms=100)
        s=ex.snapshot(); ex.receive(proposal(s,[ActionStep('hold',0,commands=cmd(W=1))])); ex.tick()
        clock.value=80; ex.heartbeat(); clock.value=110; ex.tick()
        self.assertFalse(any(ex.executor.owned)); self.assertTrue(ex.snapshot().closed)

    def test_context_or_cursor_change_blocks_old_plan(self):
        clock=VirtualClock(); ex=HandoverExecutor(clock=clock)
        snap=ex.snapshot(); ex.receive(proposal(snap))
        ex.set_context(focus_version=1)
        ex.tick()
        self.assertFalse(ex.executor.history)
        snap=ex.snapshot()
        ex.observe_cursor((.1,.2))
        ack=ex.receive(proposal(snap,proposal_id='cursor-stale'))
        self.assertIsInstance(ack,RejectAck)
        self.assertEqual(ack.snapshot.cursor_uv,(.1,.2))

    def test_spawn_worker_no_torch_stop_and_disconnect_lease(self):
        ctx=mp.get_context('spawn')
        for control in ('STOP','freeze','disconnect'):
            q=ctx.Queue(maxsize=1); cq=ctx.Queue(); acks=ctx.Queue()
            origin=time.monotonic_ns()
            shared=SharedVirtualClock(ctx.Value('q',0))
            proc=ctx.Process(target=worker_main,args=(q,cq,acks,dict(origin_ns=origin,lease_until_ms=900,clock=shared)))
            proc.start()
            try:
                ready=acks.get(timeout=5)
                self.assertEqual(ready['kind'],'ready'); self.assertFalse(ready['torch_imported'])
                snap=ready['snapshot']
                # Clock origin is shared, not reconstructed in the child.
                p=proposal(snap,[ActionStep('hold',0,commands=cmd(W=1))],max_obs_age_ms=800)
                shared.set(80)
                if control=='disconnect':
                    sender=ctx.Process(target=send_then_exit,args=(q,p))
                    sender.start(); sender.join(timeout=3)
                    self.assertEqual(sender.exitcode,0)
                else: put_latest(q,p)
                accepted=acks.get(timeout=5)
                self.assertEqual(accepted['kind'],'accepted')
                self.assertEqual(accepted['ack'].start_ms,100)
                shared.set(100)
                executed=acks.get(timeout=5)
                self.assertEqual(executed['kind'],'executed',
                    (accepted['ack'].start_ms,accepted['ack'].snapshot.now_ms,executed.get('dropped_steps'),executed.get('reason')))
                if control=='STOP': cq.put('STOP')
                else:
                    if control=='freeze': cq.put('HEARTBEAT')
                    shared.set(1000)
                terminal=acks.get(timeout=5)
                self.assertEqual(terminal['kind'],'stopped')
                self.assertFalse(any(terminal['snapshot'].owned))
                self.assertTrue(any(e.kind=='up' and e.channel=='W' for e in terminal['history']))
                proc.join(timeout=3)
                self.assertEqual(proc.exitcode,0)
                print('SPAWN_CASE',control,'torch=False start=100 owned_after=False exit=0')
            finally:
                if proc.is_alive(): cq.put('STOP'); proc.join(timeout=3)
                if proc.is_alive(): proc.terminate(); proc.join()
                q.close(); cq.close(); acks.close()


class SessionTests(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(1); torch.manual_seed(57)
        from hnets.model import HierarchicalHNetConfig,HierarchicalHNetLM,StageSpec,CenterSpec
        from hnets.vision_hit import CentralPrefixAdapter,VisionPacket
        from hnets.action_hnet import ActionHNet,ActionHNetConfig
        from hnets.audio_hnet import AudioCentralAdapter,AudioPacket
        from hnets.multimodal_session import MultimodalSession
        cfg=HierarchicalHNetConfig(stages=(StageSpec(dim=32,enc_layers=1,dec_layers=1,target_ratio=.5,head_dim=16,gdn_chunk_size=8,gate_rank=16,skip_dropout=0.),),center=CenterSpec(dim=64,pattern='GA',head_dim=16,kv_ratio=2,n_sinks=2,gdn_chunk_size=8,gate_rank=16,lattice_dim=16),n_depth_regs=2,attnres_dyn_rank=8)
        self.lm=HierarchicalHNetLM(cfg).eval()
        self.va=CentralPrefixAdapter(64)
        self.am=ActionHNet(ActionHNetConfig(d_center=64,hidden_dim=32,horizon=4))
        self.aa=AudioCentralAdapter(64,6)
        self.make=lambda **kw: MultimodalSession(self.lm,vision_adapter=self.va,action_model=self.am,audio_adapter=self.aa,central_cum_ratio=1.,**kw)
        self.vp=VisionPacket(torch.randn(1,2,64,requires_grad=True),torch.ones(1,2,dtype=torch.bool),torch.rand(1,2,2),torch.ones(1,2,16)/16)
        self.ap=lambda pos: AudioPacket(torch.randn(1,len(pos),64),torch.ones(1,len(pos),dtype=torch.bool),torch.tensor([pos]),torch.zeros(1,len(pos),6),torch.zeros(1,len(pos),dtype=torch.bool))

    def stamp(self,s,n,**kw):
        return s.stamp(n,source='fixture',**kw)

    def test_text_vision_action_text_and_training_path(self):
        import torch
        from hnets.action_codec import ActionState
        s=self.make()
        s.consume_text(torch.tensor([[65,66]]),self.stamp(s,0))
        s.consume_vision(self.vp,self.stamp(s,1,frame_seq=1,target_version='v1'))
        s.consume_action(ActionState(),self.stamp(s,2))
        self.assertEqual(s.action_readout().shape,(1,1,64))
        previous=s.center_state['last_byte_pos']
        out=s.consume_text(torch.tensor([[67,68]]),self.stamp(s,3),target_ids=torch.tensor([[68,69]]))
        self.assertGreaterEqual(s.center_state['last_byte_pos'],previous)
        self.assertTrue(s.center_state['has_vision']); out['loss'].backward()
        self.assertGreater(self.vp.tokens.grad.abs().sum().item(),0)
        # Same weights, same event tape, inference vs differentiable teacher forcing.
        def tape(session):
            session.consume_text(torch.tensor([[65,66]]),self.stamp(session,0))
            session.consume_vision(self.vp,self.stamp(session,1,frame_seq=1,target_version='v1'))
            session.consume_action(ActionState(),self.stamp(session,2))
            return session.consume_text(torch.tensor([[67,68]]),self.stamp(session,3))['logits']
        expected=tape(self.make())
        with torch.no_grad(): got=tape(self.make())
        self.assertLess((got-expected).abs().max().item(),1e-5)

    def test_audio_interleave_revision_budget_reset(self):
        from hnets.action_codec import ActionState
        from hnets.multimodal_session import SessionConflict
        s=self.make(max_center_tokens=6)
        stale=self.stamp(s,0)
        s.consume_audio(self.ap([0,12]),self.stamp(s,0))
        s.consume_action(ActionState(),self.stamp(s,1))
        s.consume_audio(self.ap([24,36]),self.stamp(s,2))
        self.assertEqual(s.center_state['last_byte_pos'],4)
        self.assertEqual(s.raw_cursors['audio']['positions'],[24,36])
        with self.assertRaises(SessionConflict): s.consume_action(ActionState(),stale)
        s.consume_action(ActionState(),self.stamp(s,3))
        revision=s.revision; count=s.center_state['count']
        with self.assertRaises(SessionConflict): s.consume_action(ActionState(),self.stamp(s,4))
        self.assertEqual((s.revision,s.center_state['count']),(revision,count))
        s.note_proposal('p','pending'); old_epoch=s.session_epoch; s.reset()
        self.assertNotEqual(s.session_epoch,old_epoch)
        self.assertIsNone(s.center_state); self.assertIsNone(s.text_cache)
        self.assertFalse(s.raw_cursors); self.assertFalse(s.pending_proposals)
        self.assertEqual(s.session_mode,'text')

    def test_duplicate_frame_and_atomic_text_budget(self):
        import torch
        from hnets.multimodal_session import SessionConflict
        s=self.make(max_center_tokens=3)
        s.consume_vision(self.vp,self.stamp(s,0,frame_seq=1))
        r=s.consume_vision(self.vp,self.stamp(s,1,frame_seq=1))
        self.assertTrue(r['skipped']); self.assertEqual(s.center_state['count'],2)
        self.assertEqual(s.observations['vision']['available_at_ms'],0)
        count=s.center_state['count']; rev=s.revision
        # Budget may fail in the central callback after partial native processing.
        with self.assertRaises(SessionConflict):
            s.consume_text(torch.tensor([[65,66,67]]),self.stamp(s,2),boundary_replay={0:torch.ones(1,3,dtype=torch.bool)})
        self.assertEqual(s.center_state['count'],count); self.assertEqual(s.revision,rev)
        self.assertIsNone(s.text_cache)

    def test_default_native_hook_is_backward_compatible(self):
        import torch
        from hnets.model import _stream_center
        ids=torch.tensor([[65,66,67]])
        a=self.lm.prefill(ids)
        b=self.lm.prefill(ids,central_hook=lambda m,x,state,pos,ratio:_stream_center(m,x,state,pos,ratio))
        self.assertTrue(torch.equal(a['logits'],b['logits']))
        import hnets
        self.assertIs(hnets.HierarchicalHNetLM,type(self.lm))

    def test_three_level_goal_image_action_ack_text_path(self):
        import torch
        from hnets.model import StageSpec,HierarchicalHNetLM
        # Tiny 3L recursion exercises the central leaf mount beyond one stage.
        cfg=replace(self.lm.cfg,stages=(self.lm.cfg.stages[0],StageSpec(dim=48,enc_layers=1,dec_layers=1,target_ratio=.5,head_dim=16,gdn_chunk_size=8,gate_rank=16,skip_dropout=0.)))
        self.lm=HierarchicalHNetLM(cfg).eval()
        s=self.make(); clock=VirtualClock()
        executor=HandoverExecutor(clock=clock,session_epoch=s.session_epoch)
        snap=executor.snapshot(); state=snap.action_state()
        replay={0:torch.ones(1,8,dtype=torch.bool),1:torch.ones(1,8,dtype=torch.bool)}
        s.consume_text(torch.tensor([[65,66]]),s.stamp(0,source='screen'),boundary_replay=replay)
        s.consume_vision(self.vp,s.stamp(1,source='screen',frame_seq=1))
        s.consume_action(state,s.stamp(2,source='screen'))
        generated=self.am.generate_action_chunk(s.action_readout(),[state],commit_prefix=1)
        ch=generated['chunks'][0]
        p=proposal(snap,ch.steps,proposal_id=ch.chunk_id,commit_prefix=1)
        s.note_proposal(p.proposal_id,p)
        clock.value=80; ack=executor.receive(p)
        self.assertIsInstance(ack,AcceptAck)
        clock.value=ack.start_ms; result=executor.tick()
        self.assertEqual(result.last_executed_seq,1)
        s.consume_action(result.action_state(),s.stamp(100,source='screen'))
        before=s.center_state['last_byte_pos']
        s.consume_text(torch.tensor([[67]]),s.stamp(101,source='screen'),boundary_replay=replay)
        self.assertGreater(s.center_state['last_byte_pos'],before)
        self.assertTrue(s.center_state['has_vision'])
        leaf=s.text_cache.rows[0]['body']['inner']['inner']
        self.assertIs(leaf,s.center_state)

    def test_platon_modal_pad_and_idle_slot_fusion(self):
        import torch
        s=self.make()
        d=self.lm.cfg.center.dim
        txt=torch.randn(1,5,d)
        act=torch.randn(1,2,d)
        vis=torch.randn(1,3,d)
        res=s.consume_aligned_slot({'text':txt,'action':act,'vision':vis},s.stamp(10,source='fuse'),idle_modalities=('audio',))
        self.assertEqual(res['length'],5)
        self.assertEqual(res['hidden'].shape,(1,5,d))
        self.assertEqual(s.center_state['count'],5)
        self.assertTrue(res['presence']['text'].all())
        self.assertEqual(res['presence']['action'].sum().item(),2)
        self.assertEqual(res['presence']['vision'].sum().item(),3)
        self.assertEqual(res['presence']['audio'].sum().item(),0)
        # Verify Step-0 gradient flows to learned modal PAD/IDLE vectors.
        res['hidden'].square().mean().backward()
        for m in ('action','vision'):
            self.assertGreater(s.platon_fusion.modal_pad[m].grad.abs().sum().item(),0.0)
        self.assertGreater(s.platon_fusion.modal_idle['audio'].grad.abs().sum().item(),0.0)


if __name__=='__main__':
    unittest.main()
