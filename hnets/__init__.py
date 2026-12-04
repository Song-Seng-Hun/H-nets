"""H-nets public API, lazily loaded so the CPU action worker stays torch-free."""
from importlib import import_module

_MODEL_EXPORTS=(
    'HierarchicalHNetConfig','HierarchicalHNetLM','PRESETS','apply_weight_programming',
    'expand_hierarchical_checkpoint','inspect_hierarchical_chunks','load_outer_from_stage1','make_config',
)
_OPTIM_EXPORTS=('NorMuonAdamW','mom_warmup_val','wsd_lr_mult','zeropower_via_newtonschulz5')
_SESSION_EXPORTS=('SashConfig',)
__all__=list(_MODEL_EXPORTS+_OPTIM_EXPORTS+_SESSION_EXPORTS)


def __getattr__(name):
    if name not in __all__: raise AttributeError(name)
    module=import_module('.model' if name in _MODEL_EXPORTS else '.optim' if name in _OPTIM_EXPORTS else '.multimodal_session',__name__)
    value=getattr(module,name)
    globals()[name]=value
    return value


def __dir__():
    return sorted(set(globals())|set(__all__))
