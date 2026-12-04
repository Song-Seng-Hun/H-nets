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
__all__=list(_MODEL_EXPORTS+_OPTIM_EXPORTS+_SESSION_EXPORTS+_CONTROL_EXPORTS+_EDIT_EXPORTS+_LEDGER_EXPORTS)


def __getattr__(name):
    if name not in __all__: raise AttributeError(name)
    module=import_module('.model' if name in _MODEL_EXPORTS else '.optim' if name in _OPTIM_EXPORTS else '.multimodal_session' if name in _SESSION_EXPORTS else '.control_tokens' if name in _CONTROL_EXPORTS else '.edit_layer' if name in _EDIT_EXPORTS else '.memory_ledger',__name__)
    value=getattr(module,name)
    globals()[name]=value
    return value


def __dir__():
    return sorted(set(globals())|set(__all__))
