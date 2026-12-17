"""Single owned center event and full-context S16 readout contracts."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from unittest.mock import patch
from hnets.model import HierarchicalHNetLM,HierarchicalHNetConfig,CenterSpec,StageSpec
from hnets.vision_hit import CentralPrefixAdapter,VisionPacket
from hnets.action_head import ActionHead,ActionHeadConfig
from hnets.action import ActionState
from hnets.multimodal_session import MultimodalSession
import hnets.multimodal_session as session_module
import hnets.model as model_module

torch.set_num_threads(1)


def setup():
    torch.manual_seed(101)
    lm=HierarchicalHNetLM(HierarchicalHNetConfig(stages=(StageSpec(dim=32,enc_layers=1,dec_layers=1,target_ratio=.5,head_dim=16,gate_rank=16),),center=CenterSpec(dim=64,pattern='GA',head_dim=16,lattice_dim=16,gate_rank=16),n_depth_regs=2,attnres_dyn_rank=8)).eval().requires_grad_(False)
    action=ActionHead(ActionHeadConfig(d_center=64,hidden_dim=32,horizon=4,parallel_layers=1))
    adapter=CentralPrefixAdapter(64,slot_order='row_major',keep_first_slot=False)
    session=MultimodalSession(lm,action_model=action,vision_adapter=adapter,max_center_tokens=64,rolling_window=True,use_cuda_graph=False,session_epoch='test')
    coords=torch.stack(torch.meshgrid(torch.linspace(0,1,4),torch.linspace(0,1,8),indexing='ij'),-1).reshape(1,32,2).flip(-1)
    packet=VisionPacket(torch.randn(1,32,64),torch.ones(1,32,dtype=torch.bool),coords,None)
    return lm,action,adapter,session,packet


def test_one_center_event_full_s16_context_and_rolling_state():
    lm,action,adapter,session,packet=setup();shapes=[]
    hook=action.decoder.register_forward_pre_hook(lambda module,args:shapes.append(tuple(args[0].shape)))
    with torch.no_grad(),patch.object(session_module,'_stream_center',wraps=session_module._stream_center) as center:
        for i in range(4):
            out=session.step_parallel(packet,ActionState(),session.stamp(i*50,frame_seq=i))
            assert center.call_count==i+1 and out['hidden'].shape==(1,33,64)
            assert out['action']['commands'].shape==(1,4,112)
    hook.remove()
    assert shapes==[(1,33,64)]*4 and session.center_state['count']==64
    assert session.center_state['total_count']==132 and session.revision==4
    assert not any(isinstance(m,torch.nn.GRUCell) for m in action.modules())
    session.reset();assert session.revision==0 and session.center_state is None


def test_joint_action_backward_reaches_vision_adapter_through_frozen_center():
    lm,action,adapter,session,packet=setup()
    target=dict(dx=torch.full((1,4),0),dy=torch.full((1,4),0),channels=torch.zeros(1,4,112,dtype=torch.long),wheel=torch.zeros(1,4,dtype=torch.long),text=torch.zeros(1,4,dtype=torch.long))
    target.update(channel_label_mask=torch.ones(1,4,112,dtype=torch.bool),training_capabilities=torch.ones(1,4,112,dtype=torch.bool))
    out=session.step_parallel(packet,ActionState(),session.stamp(0),action_targets=target)
    out['action']['loss'].backward()
    assert adapter.vis_proj.weight.grad is not None and adapter.vis_proj.weight.grad.abs().sum()>0
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in action.decoder.parameters())
    assert all(p.grad is None for p in lm.parameters())


def test_shared_text_uses_outer_decoder_and_no_second_center():
    lm,action,adapter,session,packet=setup();calls=[]
    head=lm.lm_head.register_forward_pre_hook(lambda m,a:calls.append(tuple(a[0].shape)))
    prompt=torch.tensor([[256,65,66]])
    with torch.no_grad(),patch.object(session_module,'_stream_center',wraps=session_module._stream_center) as center,patch.object(model_module,'_stream_center',side_effect=AssertionError('text reentered center')):
        out=session.step_parallel(packet,ActionState(),session.stamp(0),generate_talk=True,talk_prompt_ids=prompt,max_talk_bytes=3)
        assert center.call_count==1 and out['talk']['generated_ids'].shape==(1,3)
        assert len(calls)==3
        before=session.center_state['count']
        base=lm.readout_shared_text(out['hidden'],prompt,text_adapter=adapter.adapt_text)
        changed=lm.readout_shared_text(out['hidden']+torch.randn_like(out['hidden']),prompt,text_adapter=adapter.adapt_text)
        other=lm.readout_shared_text(out['hidden'],torch.tensor([[256,67,68]]),text_adapter=adapter.adapt_text)
        assert center.call_count==1 and session.center_state['count']==before
        assert not torch.equal(base['logits'],changed['logits']) and not torch.equal(base['logits'],other['logits'])
    head.remove()


def test_shared_text_score_gradients_and_action_state_bias():
    lm,action,adapter,session,packet=setup()
    bias=torch.randn(1,1,64,requires_grad=True)
    prompt=torch.tensor([[256,65,66]]);target=torch.tensor([[65,66,67]])
    with patch.object(session_module,'_stream_center',wraps=session_module._stream_center) as center,patch.object(model_module,'_stream_center',side_effect=AssertionError('text reentered center')):
        out=session.step_parallel(packet,ActionState(),session.stamp(0),decode_action=False,action_state_bias=bias,talk_prompt_ids=prompt,talk_target_ids=target)
        assert center.call_count==1
    out['talk']['loss'].backward()
    assert bias.grad.abs().sum()>0 and adapter.vis_proj.weight.grad.abs().sum()>0
    assert adapter.text_w2.weight.grad.abs().sum()>0 and all(p.grad is None for p in lm.parameters())
