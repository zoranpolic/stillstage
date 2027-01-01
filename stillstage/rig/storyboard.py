"""Restricted flat REST composition, not Blender parity. No writes or animation."""
from pathlib import Path
import hashlib
import io
import math
import cv2
import numpy as np
from PIL import Image
from .loader import RigAsset, RigError, instantiate, resolve_pose

SIZE = (1920, 1080)
MAX_PIXELS = 16_777_216
MAX_FILE_BYTES = 128 * 1024 * 1024


class UnsupportedRigPreview(ValueError):
    """Valid rig lies outside the intentionally restricted REST subset."""


def _payload(path):
    with Path(path).open('rb') as stream:
        payload = stream.read(MAX_FILE_BYTES + 1)
    if len(payload) > MAX_FILE_BYTES:
        raise RigError('REST image exceeds file bound')
    return payload


def _rgba(path, expected=None):
    payload = _payload(path)
    if expected is not None and hashlib.sha256(payload).hexdigest() != expected:
        raise RigError('REST asset hash mismatch')
    with Image.open(io.BytesIO(payload)) as image:
        if image.width * image.height > MAX_PIXELS:
            raise RigError('REST image exceeds pixel bound')
        return np.asarray(image.convert('RGBA'), dtype=np.float32) / 255


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise RigError('REST placement requires finite numbers')
    return float(value)


def _layer(rgba, rect):
    x, y, w, h = rect
    H, W = rgba.shape[:2]
    matrix = np.array([[w/W, 0, x+.5*w/W-.5], [0, h/H, y+.5*h/H-.5]], dtype=np.float64)
    premult = rgba.copy()
    premult[..., :3] *= premult[..., 3:4]
    return cv2.warpAffine(premult, matrix, SIZE, flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _over(stage, layer):
    return layer + stage * (1-layer[..., 3:4])


def compose_rest(rig: RigAsset, placement: dict, *, background_color=(0, 0, 0)) -> Image.Image:
    """Return an RGBA1920x1080 stage from normalized placement, without writes.

    Shared origin/scale register source rect edges, including half-pixel centers.
    Plate must be absolute plate Path. RGB background is normalized.
    Conservative unsupported cases refuse; explicit preview fallback is external.
    """
    if placement.get('canvas', list(SIZE)) != list(SIZE):
        raise RigError('REST canvas must be1920x1080')
    origin = placement.get('origin')
    if not isinstance(origin, (list, tuple)) or len(origin) != 2:
        raise RigError('REST origin requires two values')
    origin = [_number(v) for v in origin]
    scale = _number(placement.get('scale'))
    if not 0 < scale <= 20:
        raise RigError('REST scale must be >0 and <=20')
    colors = placement.get('background_color', background_color)
    if not isinstance(colors, (list, tuple)) or len(colors) != 3:
        raise RigError('REST background requires normalized RGB')
    colors = [_number(v) for v in colors]
    if any(not 0 <= v <= 1 for v in colors):
        raise RigError('REST background requires normalized RGB')
    selected = resolve_pose(rig, 'REST', blink=False)
    for asset in rig.data['assets']:
        payload = _payload(rig.assets[asset['id']])
        if hashlib.sha256(payload).hexdigest() != asset['sha256']:
            raise RigError('REST asset hash mismatch')
    if placement.get('plate_fit', 'contain') != 'contain':
        raise UnsupportedRigPreview('REST supports contain only')
    if selected['visible_features']:
        raise UnsupportedRigPreview('REST procedural features unsupported')
    bp = (rig.data.get('blink') or {}).get('part')
    if bp and bp in rig.data['mouth_states']['REST']:
        raise UnsupportedRigPreview('REST mouth collides with blink selector')
    parts = {p['id']: p for p in rig.data['parts']}
    if any(parts[pid].get('ear_weight') for pid in selected['visible_parts']):
        raise UnsupportedRigPreview('REST ear-weighted mesh unsupported')
    sprites = instantiate(rig, origin=origin, scale=scale)['sprites']
    prefix = rig.character_id+'__'
    visible = set(selected['visible_parts'])
    path = placement.get('plate')
    if path is None or not Path(path).is_absolute():
        raise RigError('REST normalized plate path required')
    plate = _rgba(path)
    H, W = plate.shape[:2]
    fit = min(SIZE[0]/W, SIZE[1]/H)
    rect = [(SIZE[0]-W*fit)/2, (SIZE[1]-H*fit)/2, W*fit, H*fit]
    stage = np.empty((SIZE[1], SIZE[0], 4), dtype=np.float32)
    stage[..., :3] = colors
    stage[..., 3] = 1
    stage = _over(stage, _layer(plate, rect))
    previous_z = None
    occupied = None
    for sprite in sorted(sprites, key=lambda s: s['z']):
        if sprite['name'][len(prefix):] not in visible:
            continue
        if sprite['z'] <= -.1:
            raise UnsupportedRigPreview('REST sprite depth is at or behind plate')
        rect = sprite['rect']
        x, y, w, h = rect
        if x < 0 or y < 0 or x+w > SIZE[0] or y+h > SIZE[1]:
            raise UnsupportedRigPreview('REST sprite rectangle outside canvas')
        layer = _layer(_rgba(sprite['path'], sprite['sha256']), rect)
        mask = layer[..., 3] > 0
        if previous_z == sprite['z'] and np.any(mask & occupied):
            raise UnsupportedRigPreview('REST overlapping equal-depth sprites unsupported')
        occupied = (occupied | mask) if previous_z == sprite['z'] else mask
        previous_z = sprite['z']
        stage = _over(stage, layer)
    return Image.fromarray(np.rint(np.clip(stage, 0, 1)*255).astype(np.uint8), 'RGBA')
