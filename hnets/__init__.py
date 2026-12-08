"""H-nets public API, lazily loaded so the CPU action worker stays torch-free."""
from importlib import import_module

_MODEL_EXPORTS=(
    'HierarchicalHNetConfig','HierarchicalHNetLM','PRESETS','apply_weight_programming',
    'expand_hierarchical_checkpoint','inspect_hierarchical_chunks','load_outer_from_stage1','make_config',
)
_OPTIM_EXPORTS=('NorMuonAdamW','mom_warmup_val','wsd_lr_mult','zeropower_via_newtonschulz5')
_SESSION_EXPORTS=('SashConfig',)
_CONTROL_EXPORTS=('CONTROL_VERSION','CONTROL_IDS','BOS_ID','MASK_ID','ROLE_SYSTEM_ID','ROLE_USER_ID','ROLE_ASSISTANT_ID','ROLE_OBS_ID','EOT_ID','CONTROL_VOCAB_SIZE','migrate_model_control_tokens','encode_dialogue_turns','collate_sft_batch')
_EDIT_EXPORTS=('EditRecord','KnowledgeEditLayer','extract_hidden_key')
_LEDGER_EXPORTS=('Provenance','MemoryRecord','SearchHit','DeletionReport','MemoryLedger','TaskRecord','TaskLedger')
_DECODE_EXPORTS=('router_threshold_override','contrastive_logits','generate_contrastive','BpeSample','DEFAULT_BPE_WEAKNESS_SUITE','evaluate_bpe_robustness')
_REPLAY_EXPORTS=('ReplayCaseResult','DetectorCheckResult','ReplaySuiteReport','run_default_golden_suite')
_RECON_EXPORTS=('charbonnier_loss','edge_gradient_loss','fft_amplitude_loss','vision_recon_loss','compute_psnr','compute_ssim','group_boundary_mask')
_JEPA_EXPORTS=('VisionJEPAConfig','VisionJEPAPredictor','VisionJEPAModel','block_patch_mask','update_ema')
_ROI_EXPORTS=('crop_and_resize_rois','merge_vision_packets')
_VWP_EXPORTS=('VISION_WP_PRESETS','apply_vision_weight_programming')
_DEVICE_EXPORTS=('PenValues','GamepadValues','VRValues','Pose6D','ActionPairRegistry','ActionSwitchCoordinator','DeviceArtifact','ActionPair')
_PEN_EXPORTS=('with_pen_adapter','PenActionAdapter','PenActionState','pen_loss','OuterActionSession')
__all__=list(_DEVICE_EXPORTS+_PEN_EXPORTS+_MODEL_EXPORTS+_OPTIM_EXPORTS+_SESSION_EXPORTS+_CONTROL_EXPORTS+_EDIT_EXPORTS+_LEDGER_EXPORTS+_DECODE_EXPORTS+_REPLAY_EXPORTS+_RECON_EXPORTS+_JEPA_EXPORTS+_ROI_EXPORTS+_VWP_EXPORTS)


def __getattr__(name):
    if name not in __all__: raise AttributeError(name)
    module=import_module('.action_devices' if name in _DEVICE_EXPORTS else '.action_pen' if name in _PEN_EXPORTS else '.model' if name in _MODEL_EXPORTS else '.optim' if name in _OPTIM_EXPORTS else '.multimodal_session' if name in _SESSION_EXPORTS else '.control_tokens' if name in _CONTROL_EXPORTS else '.edit_layer' if name in _EDIT_EXPORTS else '.memory_ledger' if name in _LEDGER_EXPORTS else '.decoding_eval' if name in _DECODE_EXPORTS else '.golden_replay' if name in _REPLAY_EXPORTS else '.vision_recon' if name in _RECON_EXPORTS else '.vision_jepa' if name in _JEPA_EXPORTS else '.vision_wp' if name in _VWP_EXPORTS else '.vision_hit',__name__)
    value=getattr(module,name)
    globals()[name]=value
    return value


def __dir__():
    return sorted(set(globals())|set(__all__))
