"""Canonical physical channel identities. V1 public CHANNELS remains separate."""
import hashlib,json
from pathlib import Path
CHANNEL_TABLE_ID='physical-112-v2'
CHANNEL_TABLE_HASH='5dded230f26a85d520a31ac9e98677d8dc4b372db63e80a82df0a8ad41e117d6'

def load_registry(path=None):
    raw=Path(path or Path(__file__).with_name('action_channels_v2.json')).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=CHANNEL_TABLE_HASH:
        raise ValueError('action-v2 registry hash mismatch')
    return tuple(json.loads(raw)['channels'])

CHANNELS_V2=load_registry()
MODIFIERS_V2=tuple(CHANNELS_V2.index(k) for k in ('LShift','RShift','LCtrl','RCtrl','LAlt','RAlt'))
MOUSE_V2=('LMB','RMB','MMB','X1','X2')
