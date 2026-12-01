"""CPU closed-loop contracts; no OS input."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest
from dataclasses import fields
import torch
torch.set_num_threads(1)
from hnets.synthetic_ui import SyntheticUIEnv, UIObservation, OracleRelativePolicy, run_closed_loop_episode
from hnets.action_codec import Event


class EnvironmentTests(unittest.TestCase):
    def test_reset_split_and_model_boundary(self):
        for task in ('click', 'toggle', 'drag'):
            a = SyntheticUIEnv(); b = SyntheticUIEnv()
            x = a.reset(17, 'train', task); y = b.reset(17, 'train', task)
            self.assertTrue(torch.equal(x.image, y.image))
            self.assertEqual(x.image.shape, (3, 256, 256))
            self.assertEqual(x.image.dtype, torch.float32)
            self.assertTrue(bool(((x.image >= 0) & (x.image <= 1)).all()))
            self.assertEqual(x.cursor_uv, tuple(v/255 for v in a.cursor))
            allowed = {'image','goal_text','obs_id','frame_seq','target_version','cursor_visible',
                       'cursor_position_valid','cursor_uv','width','height','profile'}
            self.assertEqual({f.name for f in fields(UIObservation)}, allowed)
            train_boxes = [w.bbox for w in a.oracle_info().widgets]
            b.reset(17, 'eval', task)
            self.assertNotEqual(train_boxes, [w.bbox for w in b.oracle_info().widgets])
            for split in ('train', 'eval'):
                for seed in range(12):
                    a.reset(seed, split, task)
                    ws = a.oracle_info().widgets
                    self.assertIn(len(ws), (2,3,4))
                    for i, u in enumerate(ws):
                        for v in ws[i+1:]:
                            l,t,r,d = u.bbox; L,T,R,D = v.bbox
                            self.assertTrue(r <= L or R <= l or d <= T or D <= t)

    def test_actual_click_clamp_and_triangulation(self):
        e = SyntheticUIEnv(); initial = e.reset(7, task_type='click')
        x,y=e.cursor
        e.apply_events([Event(0,'move',value=(1,-1))])
        self.assertEqual(e.cursor,(min(255,x+1),max(0,y-1)))
        effect = e.apply_events([Event(0,'move',value=(-999,-999)), Event(0,'down','LMB'), Event(40,'up','LMB')])
        self.assertEqual(e.cursor, (0.,0.)); self.assertEqual(effect.false_click,1)
        self.assertFalse(effect.task_done)
        info = e.oracle_info(); w = next(w for w in info.widgets if w.widget_id == info.target_widget_id)
        x,y = w.center
        effect = e.apply_events([Event(50,'move',value=(x,y)),Event(50,'down','LMB'),Event(90,'up','LMB')])
        self.assertTrue(effect.target_hit); self.assertTrue(effect.state_changed); self.assertTrue(effect.task_done)
        self.assertFalse(torch.equal(initial.image,e.observe().image))
        after = e.oracle_info()
        self.assertNotEqual(after.describe_before, after.describe_after)
        self.assertIn('clicked',after.describe_after)
        # Down outside followed by release on target is not a click.
        e.reset(7); e.apply_events([Event(0,'move',value=(-999,-999)),Event(0,'down','LMB')])
        effect = e.apply_events([Event(1,'move',value=(x,y)),Event(2,'up','LMB')])
        self.assertFalse(effect.task_done)

    def test_drag_and_replay_guard(self):
        e = SyntheticUIEnv(); e.reset(8, task_type='drag')
        w = next(w for w in e.oracle_info().widgets if w.kind == 'slider')
        x,y = w.handle; dx=x-e.cursor[0]; dy=y-e.cursor[1]
        e.apply_events([Event(0,'move',value=(dx,dy)),Event(0,'down','LMB')])
        fx = e.apply_events([Event(50,'move',value=(w.bbox[2]-8-x,0)),Event(100,'up','LMB')])
        self.assertTrue(fx.task_done); self.assertTrue(fx.target_hit)
        with self.assertRaises(ValueError): e.apply_events([Event(90,'down','LMB')])

    def test_oracle_eval_and_recovery(self):
        for task in ('click','toggle','drag'):
            for recovery in (False,True):
                for seed in range(12):
                    e = SyntheticUIEnv(); e.reset(seed,'eval',task)
                    score = run_closed_loop_episode(e, oracle_policy=OracleRelativePolicy(overshoot_recovery=recovery))
                    self.assertTrue(score.success,(task,recovery,seed,score))
                    self.assertEqual(score.false_clicks,0)
                    self.assertEqual(score.stuck_holds,0)
                    self.assertTrue(score.stop_cleanup_ok)
                    self.assertGreaterEqual(score.chunks_used,2)
                    self.assertTrue(score.samples)
                    sample=score.samples[-1]
                    self.assertEqual(sample.frame1.shape,(3,256,256))
                    self.assertTrue(sample.effect.task_done)
                    self.assertNotEqual(score.describe_before,score.describe_after)
        print('ORACLE_EVAL 72/72 success; false_clicks=0 stuck_holds=0')

    def test_cleanup_and_exception(self):
        from hnets.action_handover import HandoverExecutor,VirtualClock
        clock=VirtualClock(); ex=HandoverExecutor(clock=clock,session_epoch='test',lease_until_ms=5000)
        e=SyntheticUIEnv(); e.reset(4)
        score=run_closed_loop_episode(e,executor=ex,clock=clock,max_chunks=1)
        self.assertFalse(score.success); self.assertTrue(score.stop_cleanup_ok)
        self.assertTrue(ex.snapshot().closed)
        # Invalid budget is rejected before mutating an executor.
        with self.assertRaises(ValueError): run_closed_loop_episode(e,max_chunks=0)


class IntegrationTests(unittest.TestCase):
    def test_tiny_model_and_oracle_full_path(self):
        from hnets.model import HierarchicalHNetConfig,HierarchicalHNetLM,StageSpec,CenterSpec
        from hnets.vision_hit import VisionHiTConfig,VisionHiTEncoder,CentralPrefixAdapter
        from hnets.multimodal_session import MultimodalSession
        from hnets.action_hnet import ActionHNet,ActionHNetConfig
        torch.manual_seed(23)
        cfg=HierarchicalHNetConfig(stages=(StageSpec(dim=32,enc_layers=1,dec_layers=1,target_ratio=.5,
            head_dim=16,gdn_chunk_size=8,gate_rank=16,skip_dropout=0.),),center=CenterSpec(dim=64,pattern='GA',
            head_dim=16,kv_ratio=2,n_sinks=2,gdn_chunk_size=8,gate_rank=16,lattice_dim=16),n_depth_regs=2,attnres_dyn_rank=8)
        lm=HierarchicalHNetLM(cfg).eval()
        vision=VisionHiTEncoder(VisionHiTConfig(patch_size=32,d_lv1=32,d_lv2=48,d_lv3=64,
            heads_lv1=4,heads_lv2=4,heads_lv3=4,window_size=2,num_slots=2,ffn_mult=2.)).eval()
        action=ActionHNet(ActionHNetConfig(d_center=64,hidden_dim=32,horizon=4)).eval()
        s=MultimodalSession(lm,vision_adapter=CentralPrefixAdapter(64),action_model=action,max_center_tokens=2048)
        for policy in ('oracle','model'):
            e=SyntheticUIEnv(); e.reset(9,'eval','toggle')
            score=run_closed_loop_episode(e,session=s,vision_encoder=vision,policy=policy,max_chunks=12 if policy=='oracle' else 2)
            if policy=='oracle': self.assertTrue(score.success)
            self.assertTrue(score.stop_cleanup_ok)
            self.assertIsNone(s.center_state); self.assertIsNone(s.text_cache)
            self.assertFalse(s.pending_proposals)
            self.assertGreater(score.vision_frames,1)
            self.assertGreater(score.steps_executed,0)
            print('FULL_PATH',policy,'success=',score.success,'frames=',score.vision_frames,'steps=',score.steps_executed)
        # Cleanup must run even when a frontend fails mid-episode.
        from hnets.action_handover import HandoverExecutor,VirtualClock
        class BrokenVision(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.anchor=torch.nn.Parameter(torch.zeros(1))
            def forward(self,*args,**kw): raise RuntimeError('injected frontend failure')
        clock=VirtualClock(); ex=HandoverExecutor(clock=clock)
        with self.assertRaisesRegex(RuntimeError,'injected frontend failure'):
            run_closed_loop_episode(e,session=s,vision_encoder=BrokenVision(),executor=ex,clock=clock)
        self.assertTrue(ex.snapshot().closed)
        self.assertIsNone(s.center_state)


if __name__ == '__main__': unittest.main()
