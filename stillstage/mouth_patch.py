"""Make a deterministic, manually verified clean patch for an illustrated mouth.

The mask must be box-sized: mode 1/L or RGB uses strictly black/white pixels;
RGBA uses its strictly binary alpha channel (RGB is ignored). White/opaque marks
the allowed edit region. This helper cannot identify the mouth, approve its
boundary, or reconstruct skin texture. Inspect the patch before using it.
"""
import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

MAX_INPUT_BYTES = 128 * 1024 * 1024
MAX_PIXELS = 16_777_216
METHOD = 'ring-median-radius3'


def _read(path):
    with open(path, 'rb') as stream:
        data = stream.read(MAX_INPUT_BYTES + 1)
    if len(data) > MAX_INPUT_BYTES:
        raise ValueError('mouth-patch input exceeds 128 MiB')
    return data


def _decode(data):
    with Image.open(io.BytesIO(data)) as image:
        if image.width * image.height > MAX_PIXELS:
            raise ValueError('mouth-patch image exceeds pixel limit')
        image.load()
        return image.copy()


def _mask(image, size):
    if image.size != size:
        raise ValueError('mask must be exactly the mouth box size')
    values = np.asarray(image)
    if image.mode == '1':
        values = values.astype(np.uint8) * 255
    elif image.mode == 'RGBA':
        values = values[..., 3]  # explicitly an alpha mask, not RGB luminance
    elif image.mode == 'RGB':
        if not (values == values[..., :1]).all():
            raise ValueError('RGB mask must contain black and white only')
        values = values[..., 0]
    elif image.mode != 'L':
        raise ValueError('mask must be mode 1, L, RGB black/white, or RGBA binary alpha')
    if not np.isin(values, (0, 255)).all():
        raise ValueError('mask must be binary: 0 or 255 only, without soft edges')
    selected = values == 255
    if not selected.any():
        raise ValueError('mask is empty')
    if all((selected[0].any(), selected[-1].any(), selected[:, 0].any(), selected[:, -1].any())):
        raise ValueError('mask must not touch all four box edges')
    return selected


def _box(image, box):
    # Match the drawn-mouth consumer without importing its OpenCV warp module.
    if (not isinstance(box, (list, tuple)) or len(box) != 4
            or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in box)):
        raise ValueError('box must be four integers: x, y, width, height')
    x, y, w, h = map(int, box)
    if x < 0 or y < 0 or w < 8 or h < 8 or x + w > image.width or y + h > image.height:
        raise ValueError('box must fit the source and be at least 8 by 8 pixels')
    return x, y, w, h


FILLS = ('ring-median', 'strokes')
STROKE_DARKER = 30   # luminance below the masked skin median that counts as a drawn stroke
STROKE_GROW = 2      # pixels added around detected strokes to take their anti-aliased edges
CONTEXT = 12         # source pixels around the box the inpaint may read


def _stroke_fill(source, box, selected):
    """RGB of the box with only the dark strokes inside the mask inpainted (OpenCV TELEA).

    Strokes are masked pixels darker than the masked pixels' median luminance by STROKE_DARKER, grown by
    STROKE_GROW inside the mask. Dark pixels outside the mask (a moustache, hair) are replaced by the
    masked skin median before inpainting so they cannot bleed in. Every other pixel keeps its source RGB."""
    import cv2
    x, y, w, h = box
    rgba = np.asarray(source)
    rgb = rgba[..., :3]
    x0, y0 = max(0, x - CONTEXT), max(0, y - CONTEXT)
    x1, y1 = min(rgb.shape[1], x + w + CONTEXT), min(rgb.shape[0], y + h + CONTEXT)
    if not (rgba[y0:y1, x0:x1, 3] == 255).all():
        # hidden RGB under transparent pixels would steer the inpaint
        raise ValueError(f'strokes fill needs a fully opaque source around the box (+{CONTEXT} px)')
    region = rgb[y0:y1, x0:x1].copy()
    inside = np.zeros(region.shape[:2], bool)
    inside[y - y0:y - y0 + h, x - x0:x - x0 + w] = selected
    lum = region.astype(np.float32) @ np.array([.299, .587, .114], np.float32)
    skin_lum = float(np.median(lum[inside]))
    dark = lum < skin_lum - STROKE_DARKER
    strokes = dark & inside
    if not strokes.any():
        raise ValueError('strokes fill found no dark strokes inside the mask; use the ring-median fill')
    grown = cv2.dilate(strokes.astype(np.uint8), np.ones((2 * STROKE_GROW + 1,) * 2, np.uint8)) > 0
    grown &= inside
    skin = np.rint(np.median(region[inside & ~dark], axis=0)).astype(np.uint8)
    work = region.copy()
    work[dark & ~inside] = skin
    filled = cv2.inpaint(work, grown.astype(np.uint8) * 255, 6, cv2.INPAINT_TELEA)
    region[grown] = filled[grown]
    return region[y - y0:y - y0 + h, x - x0:x - x0 + w], int(grown.sum()), skin


def create_patch(still, box, mask, out=None, fill='ring-median'):
    """Write one exclusive RGBA PNG and return hashes plus mergeable shot fields.

    A square radius-three dilation ring, clipped to the box, supplies the
    component-wise median RGB. At least four unmasked, fully opaque source
    samples are required. Edited source pixels must also be fully opaque.
    Median halves round to even via numpy.rint. All masked RGB becomes that one
    colour; outside-mask RGB stays source-exact, and patch alpha is the binary
    mask. This is a flat fill, not inpainting or approval. Inputs are read once
    and decoded from those same bytes. No directories are created and existing
    outputs, including dangling symlinks, are refused.
    """
    if fill not in FILLS:
        raise ValueError(f'fill must be one of {", ".join(FILLS)}')
    source_path, mask_path = Path(still), Path(mask)
    output = Path(out) if out is not None else source_path.with_name(source_path.stem + '-mouth-patch.png')
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    source_data, mask_data = _read(source_path), _read(mask_path)
    source = _decode(source_data).convert('RGBA')
    x, y, w, h = _box(source, box)
    selected = _mask(_decode(mask_data), (w, h))
    roi = np.asarray(source)[y:y + h, x:x + w].copy()
    if not (roi[..., 3][selected] == 255).all():
        raise ValueError('edited source pixels must be fully opaque')
    patch = roi.copy()
    if fill == 'strokes':
        rgb, stroke_px, colour = _stroke_fill(source, (x, y, w, h), selected)
        patch[..., :3] = rgb
        detail = {'stroke_pixels': stroke_px, 'skin_rgb': colour.tolist()}
        qualification = ('dark strokes inside the mask inpainted (OpenCV TELEA), other masked pixels kept; '
                         'inspect mask, removed mouth and skin match before use')
    else:
        dilation = np.asarray(Image.fromarray(selected.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(7))) > 0
        ring = dilation & ~selected & (roi[..., 3] == 255)
        if ring.sum() < 4:
            raise ValueError('mask needs at least four surrounding opaque unmasked ring samples')
        colour = np.rint(np.median(roi[ring, :3], axis=0)).astype(np.uint8)
        patch[selected, :3] = colour
        detail = {'ring_samples': int(ring.sum()), 'fill_rgb': colour.tolist()}
        qualification = 'flat ring-median fill; inspect mask, removed mouth and skin match before use'
    patch[..., 3] = selected.astype(np.uint8) * 255
    encoded = io.BytesIO()
    Image.fromarray(patch).save(encoded, format='PNG', compress_level=1)
    payload = encoded.getvalue()
    # Exclusive creation also protects against a file or symlink appearing after
    # the early check; no source or mask path is ever opened for writing.
    with output.open('xb') as stream:
        stream.write(payload)
    source_sha = hashlib.sha256(source_data).hexdigest()
    patch_sha = hashlib.sha256(payload).hexdigest()
    output_path = str(output.resolve())
    fields = {'mouth_mode': 'drawn', 'mouth_box': [x, y, w, h], 'src': str(source_path.resolve()),
              'clean_patch': output_path, 'clean_patch_sha256': patch_sha, 'source_sha256': source_sha}
    return dict({'method': METHOD if fill == 'ring-median' else 'dark-stroke-telea',
                 'manual_verification_required': True, 'qualification': qualification,
                 'source_sha256': source_sha, 'mask_sha256': hashlib.sha256(mask_data).hexdigest(),
                 'clean_patch_sha256': patch_sha, 'clean_patch': output_path, 'box': [x, y, w, h]},
                **detail, shot_fields=fields)
