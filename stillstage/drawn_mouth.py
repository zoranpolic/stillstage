"""Opt-in illustrated mouth shapes for talking shots on cartoon stills.

The existing warp only moves pixels already in the mouth box, which barely shows on a closed cartoon
mouth. This mode instead draws a small set of simple mouth shapes, driven by the same pose track. It
paints NEW illustrated pixels, so it needs two things from the artist, checked before any output:

- ``clean_patch``: an RGBA PNG exactly the size of ``mouth_box``. Its RGB is the face with the mouth
  painted out; its alpha is the mask, the only pixels this mode may change. Its SHA-256 must be given as
  ``clean_patch_sha256``, so a patch cannot be swapped after it was checked.
- ``source_sha256``: the SHA-256 of the source still the patch was made for. A patch approved for one
  image cannot be reused on a changed one of the same size. The source is hashed and decoded from the same
  bytes, and those decoded pixels are the ones rendered.
- ``mouth_smile`` (optional, 0 to 1, default 0): curves the shapes into an upturned smile, for characters
  whose own closed mouth smiles.
- ``mouth_colors`` (optional): ``{"line": [r, g, b], "inside": [r, g, b]}``. The defaults are a dark
  brown line and a deep red inside.

The mask must be binary (alpha 0 or 255 only): a soft edge would blend the old mouth back in. Whoever
makes the patch must check that the whole original mouth lies under its opaque part; the tool cannot
check that. REST and MBP show the original source pixels exactly (the artwork's own closed mouth). E, AI
and O replace the masked pixels with the clean patch and draw one shape centred in the box, clipped to
the mask. ``strength`` does not apply and is refused. Every frame starts from the original image. This is
illustrated animation driven by a supplied track, not recovered facial motion or verified lip-sync.
"""
import hashlib

import numpy as np
from PIL import Image, ImageDraw

# (width, height) of the drawn opening as fractions of the mouth box; None means the original closed mouth.
SHAPES = {'REST': None, 'MBP': None, 'E': (.56, .22), 'AI': (.46, .46), 'O': (.30, .44)}
DEFAULT_COLORS = {'line': (70, 35, 30), 'inside': (125, 40, 48)}
SUPERSAMPLE = 4


def _colour(value, name):
    if (not isinstance(value, (list, tuple)) or len(value) != 3
            or any(isinstance(c, bool) or not isinstance(c, int) or not 0 <= c <= 255 for c in value)):
        raise ValueError(f'mouth_colors.{name} must be three integers 0-255')
    return tuple(value)


def read_source(shot):
    """The source still as RGBA, decoded from the bytes whose SHA-256 must equal ``source_sha256``."""
    import io
    expected = shot.get('source_sha256')
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError('mouth_mode "drawn" needs source_sha256: the still the clean patch was made for')
    if 'strength' in shot:
        raise ValueError('strength applies to the warp only; drawn mouths do not use it')
    with open(shot['src'], 'rb') as f:
        data = f.read()
    if hashlib.sha256(data).hexdigest() != expected.lower():
        raise ValueError(f'source {shot["src"]} does not match source_sha256: its clean patch was made for another image')
    with Image.open(io.BytesIO(data)) as im:
        return im.convert('RGBA')


def load(shot, box):
    """Check and load the drawn-mouth inputs of a talking shot; returns a private config."""
    x, y, w, h = box
    path, expected = shot.get('clean_patch'), shot.get('clean_patch_sha256')
    if not isinstance(path, str) or not path:
        raise ValueError('mouth_mode "drawn" needs a clean_patch PNG (the face with the mouth painted out)')
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError('mouth_mode "drawn" needs clean_patch_sha256')
    with open(path, 'rb') as f:
        data = f.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected.lower():
        raise ValueError(f'clean_patch {path} does not match clean_patch_sha256')
    import io
    with Image.open(io.BytesIO(data)) as im:
        if im.mode != 'RGBA':
            raise ValueError('clean_patch must be an RGBA PNG: its alpha is the mask')
        patch = im.copy()
    if patch.size != (w, h):
        raise ValueError(f'clean_patch is {patch.size[0]}x{patch.size[1]}; mouth_box is {w}x{h}')
    mask = np.asarray(patch)[..., 3]
    if not mask.any():
        raise ValueError('clean_patch alpha is empty: nothing may be drawn')
    if not np.isin(mask, (0, 255)).all():
        raise ValueError('clean_patch alpha must be 0 or 255 only: a soft edge would blend the old mouth back in')
    colors = dict(DEFAULT_COLORS)
    for name, value in (shot.get('mouth_colors') or {}).items():
        if name not in DEFAULT_COLORS:
            raise ValueError(f'unknown mouth_colors entry {name!r}')
        colors[name] = _colour(value, name)
    smile = shot.get('mouth_smile', 0)
    if isinstance(smile, bool) or not isinstance(smile, (int, float)) or not 0 <= smile <= 1:
        raise ValueError('mouth_smile must be a number from 0 (straight) to 1 (strongly upturned corners)')
    return {'patch': np.asarray(patch).copy(), 'mask': mask.astype(np.float32) / 255., 'colors': colors,
            'smile': float(smile), 'sha256': digest,
            'source_sha256': shot['source_sha256'].lower() if isinstance(shot.get('source_sha256'), str) else None}


def shape_layer(w, h, pose, colors, smile=0.):
    """RGBA of the drawn opening for one pose, box-sized, anti-aliased by supersampling.

    ``smile`` lifts each column of the shape by ``smile * h/4 * u**2`` (u = -1 at the left end of the shape,
    0 at its centre, 1 at the right end), curving it into an upturned smile; 0 leaves the shape unchanged."""
    fw, fh = SHAPES[pose]
    s = SUPERSAMPLE
    layer = Image.new('RGBA', (w * s, h * s), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    ow, oh = max(2, round(w * fw * s)), max(2, round(h * fh * s))
    left, top = (w * s - ow) // 2, (h * s - oh) // 2
    d.ellipse((left, top, left + ow - 1, top + oh - 1), fill=colors['inside'] + (255,), outline=colors['line'] + (255,),
              width=max(s, round(min(w, h) * .06 * s)))
    if smile:
        big = np.asarray(layer)
        bent = np.zeros_like(big)
        for col in range(left, left + ow):
            u = (col + .5 - (left + ow / 2)) / (ow / 2)
            lift = round(smile * h * s / 4 * u * u)
            if lift:
                bent[:h * s - lift, col] = big[lift:, col]
            else:
                bent[:, col] = big[:, col]
        layer = Image.fromarray(bent)
    return np.asarray(layer.resize((w, h), Image.LANCZOS)).astype(np.float32)


def frame(image, box, pose, drawn):
    """One RGBA frame: the original image, with the mask filled and a shape drawn for E/AI/O."""
    if pose not in SHAPES:
        raise ValueError(f'unknown mouth pose: {pose}')
    result = np.array(image.convert('RGBA'))
    if SHAPES[pose] is None:
        return Image.fromarray(result)   # REST/MBP: the artwork's own closed mouth, exactly
    x, y, w, h = box
    roi = result[y:y + h, x:x + w].astype(np.float32)
    mask = drawn['mask'][..., None]
    clean = roi * (1 - mask) + drawn['patch'].astype(np.float32) * mask
    layer = shape_layer(w, h, pose, drawn['colors'], drawn.get('smile', 0.))
    a = layer[..., 3:4] / 255. * mask   # the drawing never reaches outside the mask
    out = clean * (1 - a) + layer * a
    out[..., 3] = roi[..., 3]
    result[y:y + h, x:x + w] = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return Image.fromarray(result)
