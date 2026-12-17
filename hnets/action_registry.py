"""Action wire format and canonical physical channel identities."""
import hashlib,json
from pathlib import Path
# Stable identifiers used by stored recordings and policy checkpoints.
ACTION_WIRE_FORMAT='action-v2'
ACTION_LABEL_WIRE_FORMAT='action-label-v2'
CHANNEL_TABLE_ID='physical-112-v2'
CHANNEL_TABLE_HASH='5dded230f26a85d520a31ac9e98677d8dc4b372db63e80a82df0a8ad41e117d6'

def load_registry(path=None):
    raw=Path(path or Path(__file__).with_name('action_channels.json')).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=CHANNEL_TABLE_HASH:
        raise ValueError('Action registry hash mismatch')
    return tuple(json.loads(raw)['channels'])

PHYSICAL_CHANNELS=load_registry()
PHYSICAL_MODIFIERS=tuple(PHYSICAL_CHANNELS.index(k) for k in ('LShift','RShift','LCtrl','RCtrl','LAlt','RAlt'))
PHYSICAL_MOUSE_BUTTONS=('LMB','RMB','MMB','X1','X2')
