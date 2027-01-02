"""Render a motion plan without Blender: 2D compositing of the plate and actor layers.

The Blender scene is flat planes seen by an orthographic camera, so every frame is exactly a crop of the
picture plus each actor rotated and scaled about its base point. This renderer computes the same frames with
OpenCV affine warps, which is many times faster than starting Blender for every shot.

Conventions match stillstage/blender/motion_scene.py and presets.actor_rect:
  * camera (cx, cy, s): the visible source window is s*W wide and s*W*9/16 high, centred on (cx, cy);
  * actor state (rot, sx, sy, dx): scale about the base point, rotate by rot degrees (positive world rotation
    is counter-clockwise on screen), then shift by dx source pixels;
  * layers are drawn in order (plate first), with premultiplied-alpha bicubic sampling.

Colours are blended in sRGB, where Blender blends in linear light, so soft edges can differ very slightly.
"""
import math
import subprocess

import numpy as np


def _load(path):
    from PIL import Image
    im = Image.open(path).convert('RGBA')
    return np.asarray(im)


def _actor_matrix(base, state):
    """2x3 affine: actor-layer pixel -> source pixel (both y-down), as in presets.actor_rect."""
    bx, by = base
    rot, sx, sy, dx = state
    c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    # p' = B + d + R(S(p - B)), with R = [[c, s], [-s, c]] in y-down pixels
    a, b = c * sx, s * sy
    d, e = -s * sx, c * sy
    return np.array([[a, b, bx + dx - a * bx - b * by],
                     [d, e, by - d * bx - e * by]], np.float64)


def _camera_matrix(W, cam, out_w, out_h):
    """2x3 affine: source pixel -> output pixel for camera (cx, cy, s)."""
    cx, cy, s = cam
    vw = s * W
    k = out_w / vw
    vh = out_h / k
    return np.array([[k, 0, -(cx - vw / 2) * k],
                     [0, k, -(cy - vh / 2) * k]], np.float64)


def _compose(m2, m1):
    """Affine m2 after m1 (both 2x3)."""
    a = np.vstack([m2, [0, 0, 1]]) @ np.vstack([m1, [0, 0, 1]])
    return a[:2]


def _premultiply(src_rgba):
    """uint8 straight RGBA -> float32 premultiplied RGB (0..255) with alpha in 0..1."""
    premult = src_rgba.astype(np.float32)
    premult[:, :, 3] /= 255.0
    premult[:, :, :3] *= premult[:, :, 3:4]
    return premult


INTERPOLATION = {'cubic': 2, 'linear': 1}   # cv2.INTER_CUBIC / INTER_LINEAR; drafts use linear


def _flag(plan):
    interp = plan.get('interp', 'cubic')
    if not isinstance(interp, str) or interp not in INTERPOLATION:
        raise ValueError(f'unknown interpolation {interp!r}; choose from {tuple(INTERPOLATION)}')
    return INTERPOLATION[interp]


def _over(dst, premult, m, out_w, out_h, flag=2):
    """Warp a premultiplied layer by m into a region of dst (float32 RGB, in place), alpha-over."""
    import cv2
    h, w = premult.shape[:2]
    corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], np.float64) @ m.T
    x0 = max(0, int(math.floor(corners[:, 0].min())) - 2)
    y0 = max(0, int(math.floor(corners[:, 1].min())) - 2)
    x1 = min(out_w, int(math.ceil(corners[:, 0].max())) + 2)
    y1 = min(out_h, int(math.ceil(corners[:, 1].max())) + 2)
    if x1 <= x0 or y1 <= y0:
        return
    shifted = m.copy()
    shifted[0, 2] -= x0
    shifted[1, 2] -= y0
    # Interpolate premultiplied colours so invisible RGB cannot tint edges.
    layer = cv2.warpAffine(premult, shifted, (x1 - x0, y1 - y0), flags=flag,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    if flag == INTERPOLATION['cubic']:
        # bicubic overshoot is clamped to 0..alpha (premultiplied colour <= alpha); bilinear cannot overshoot
        b, g, r, alpha = cv2.split(cv2.max(layer, 0.0))
        alpha = cv2.min(alpha, 1.0)
        cap = alpha * 255.0
        rgb = cv2.merge([cv2.min(b, cap), cv2.min(g, cap), cv2.min(r, cap)])
    else:
        b, g, r, alpha = cv2.split(layer)
        rgb = cv2.merge([b, g, r])
    inv = cv2.subtract(1.0, alpha)
    roi = dst[y0:y1, x0:x1]
    # OpenCV arithmetic on contiguous arrays, written back once: faster than NumPy on the strided view
    roi[...] = cv2.add(cv2.multiply(roi, cv2.merge([inv, inv, inv])), rgb)



def frames(plan):
    """Yield output frames (uint8 RGB, res*16/9 x res) for a motion plan."""
    import cv2
    flag = _flag(plan)
    W = plan['W']
    out_h = int(plan['res'])
    out_w = out_h * 16 // 9
    plate = _load(plan['plate'])
    plate_rgb = np.ascontiguousarray(plate[:, :, :3])
    actors = []
    for a in plan['actors']:   # once per shot: crop to visible pixels, then premultiply
        img = _load(a['png'])
        ys, xs = np.nonzero(img[:, :, 3])
        if len(xs) == 0:
            actors.append((None, a['base'], None))
            continue
        x0, y0 = max(0, xs.min() - 2), max(0, ys.min() - 2)
        x1, y1 = min(img.shape[1], xs.max() + 3), min(img.shape[0], ys.max() + 3)
        shift = np.array([[1, 0, x0], [0, 1, y0]], np.float64)   # cropped pixel -> layer pixel
        actors.append((_premultiply(img[y0:y1, x0:x1]), a['base'], shift))
    for f, cam in enumerate(plan['camera']):
        cm = _camera_matrix(W, cam, out_w, out_h)
        frame = cv2.warpAffine(plate_rgb, cm, (out_w, out_h), flags=flag,
                               borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        for k, (img, base, shift) in enumerate(actors):
            if img is not None:
                m = _compose(_compose(cm, _actor_matrix(base, plan['motion'][k][f])), shift)
                _over(frame, img, m, out_w, out_h, flag)
        yield cv2.convertScaleAbs(frame)   # rounds and saturates to uint8


def render_plan(plan, out=None, crf=16, preset='veryfast'):
    """Encode the plan's frames to an H.264 MP4 at plan['fps']; returns the output path."""
    _flag(plan)   # refuse a bad setting before ffmpeg opens (and truncates) the output
    out = out or plan['out']
    out_h = int(plan['res'])
    out_w = out_h * 16 // 9
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{out_w}x{out_h}',
           '-r', str(plan['fps']), '-i', '-', '-c:v', 'libx264', '-preset', preset, '-crf', str(crf),
           '-pix_fmt', 'yuv420p', '-vf', 'setsar=1', '-movflags', '+faststart', out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for fr in frames(plan):
            p.stdin.write(fr.tobytes())
    finally:
        p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError(f'ffmpeg failed writing {out}')
    return out


def coverage(plan, f):
    """Combined actor alpha (0..1, float32) in output pixels for frame f of a plan."""
    import cv2
    out_h = int(plan['res'])
    out_w = out_h * 16 // 9
    cm = _camera_matrix(plan['W'], plan['camera'][f], out_w, out_h)
    clear = np.ones((out_h, out_w), np.float32)
    for k, a in enumerate(plan['actors']):
        alpha = _load(a['png'])[:, :, 3].astype(np.float32) / 255.0
        m = _compose(cm, _actor_matrix(a['base'], plan['motion'][k][f]))
        warped = cv2.warpAffine(alpha, m, (out_w, out_h), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        clear *= 1.0 - np.clip(warped, 0.0, 1.0)
    return 1.0 - clear
