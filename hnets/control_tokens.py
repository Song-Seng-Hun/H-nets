"""Version 1 byte/control contract and explicit model migration for T1 SFT."""
import copy
import math
from types import MappingProxyType
import torch
from torch import nn

CONTROL_VERSION = 1
BOS_ID, MASK_ID = 256, 257
ROLE_SYSTEM_ID, ROLE_USER_ID, ROLE_ASSISTANT_ID, ROLE_OBS_ID, EOT_ID = range(258, 263)
CONTROL_VOCAB_SIZE = 263
CONTROL_IDS = MappingProxyType(dict(system=ROLE_SYSTEM_ID, user=ROLE_USER_ID,
                                  assistant=ROLE_ASSISTANT_ID, obs=ROLE_OBS_ID, eot=EOT_ID))


def migrate_model_control_tokens(model, *, target_vocab_size=263, init_std=0.02):
    """Return an independent migrated copy; rebuild optimizers/caches afterward.

    No WP/init pass touches existing parameters. Only new embedding rows are
    normal initialized; new head rows are zero. The input model is untouched.
    """
    from .model import HierarchicalHNetLM
    if not isinstance(model, HierarchicalHNetLM): raise ValueError('native HierarchicalHNetLM required')
    if model.cfg.bos_id != BOS_ID or model.cfg.mask_id != MASK_ID:
        raise ValueError('migration requires canonical BOS=256 and MASK=257')
    old = model.cfg.vocab_size
    if type(target_vocab_size) is not int or not 258 <= old < target_vocab_size or target_vocab_size < CONTROL_VOCAB_SIZE:
        raise ValueError('migration requires 258 <= source < target and target >=263; no shrink or repeat')
    if not math.isfinite(init_std) or init_std <= 0: raise ValueError('positive finite init_std required')
    if model.embed.num_embeddings != old or model.lm_head.out_features != old:
        raise ValueError('configuration and vocabulary weights disagree')
    result = copy.deepcopy(model)
    embed, head = model.embed.weight, model.lm_head.weight
    with torch.no_grad():
        ew = embed.new_empty(target_vocab_size, embed.size(1))
        ew[:old].copy_(embed); ew[old:].normal_(std=init_std)
        hw = head.new_zeros(target_vocab_size, head.size(1)); hw[:old].copy_(head)
    result.embed = nn.Embedding.from_pretrained(ew, freeze=not embed.requires_grad)
    result.lm_head.out_features = target_vocab_size
    result.lm_head.weight = nn.Parameter(hw, requires_grad=head.requires_grad)
    result.embed.train(model.embed.training); result.lm_head.train(model.lm_head.training)
    result.cfg.vocab_size = target_vocab_size
    result.clear_cuda_graphs()
    return result


def encode_dialogue_turns(turns):
    """Return 1D long input/next-token targets and bool valid mask.

    Assistant bytes and EOT are supervised at their preceding input position.
    Empty assistant answers still supervise EOT. Literal control-looking text
    always remains bytes. BOS and role markers are never prediction targets.
    """
    ids, supervised = [BOS_ID], [False]
    for role, text in turns:
        if role not in ('system', 'user', 'assistant', 'obs') or not isinstance(text, str):
            raise ValueError('turn must be (system/user/assistant/obs, text)')
        payload = list(text.encode('utf-8'))
        ids.extend([CONTROL_IDS[role], *payload, EOT_ID])
        supervised.extend([False, *([role == 'assistant'] * len(payload)), role == 'assistant'])
    if len(ids) == 1: raise ValueError('at least one dialogue turn required')
    inputs = torch.tensor(ids[:-1], dtype=torch.long)
    targets = torch.tensor([t if keep else -100 for t, keep in zip(ids[1:], supervised[1:])], dtype=torch.long)
    return inputs, targets, torch.ones_like(inputs, dtype=torch.bool)


def collate_sft_batch(examples):
    """Right-pad encoded triples with MASK / -100 / False; no implicit shifting."""
    if not examples: raise ValueError('nonempty SFT batch required')
    for x, y, mask in examples:
        if x.ndim != 1 or not x.numel() or x.shape != y.shape or x.shape != mask.shape or x.dtype != torch.long or y.dtype != torch.long or mask.dtype != torch.bool:
            raise ValueError('encoded triples require equal nonempty 1D long/long/bool tensors')
    length = max(x.numel() for x, _, _ in examples)
    x = examples[0][0].new_full((len(examples), length), MASK_ID)
    y = x.new_full(x.shape, -100); mask = x.new_zeros(x.shape, dtype=torch.bool)
    for row, (xi, yi, mi) in enumerate(examples):
        n = xi.numel(); x[row, :n] = xi; y[row, :n] = yi; mask[row, :n] = mi
    return x, y, mask
