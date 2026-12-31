"""Camera presets and framing, in pure Python so they can be tested without Blender.

A preset moves an orthographic camera over a still of size W x H. Scale is the visible width as a
fraction of W. Framing rules, applied on every frame:
  * the camera never shows past the picture edge (scale is clamped to the picture height for wide stills);
  * the tops of all non-prop actors, plus a 3% margin, stay in frame (the camera lifts or widens).
"""
import math

PRESETS = {  # name: (scale_start, scale_end, x_start, x_end); x is an offset from centre as a fraction of W
    'push': (0.97, 0.90, 0.0, 0.0),
    'pull': (0.90, 0.97, 0.0, 0.0),
    'panL': (0.90, 0.90, 0.035, -0.035),
    'panR': (0.90, 0.90, -0.035, 0.035),
    'hold': (0.95, 0.94, 0.0, 0.003),
    'pushL': (0.97, 0.88, 0.0, -0.03),
    'pushR': (0.97, 0.88, 0.0, 0.03),
}
ASPECT = 16 / 9


def ease(u):
    """Cosine ease-in-out on [0, 1]."""
    return 0.5 - 0.5 * math.cos(math.pi * u)


def camera_path(W, H, actors, preset, frames, aspect=ASPECT):
    """Return [(cx, cy, scale)] per frame, in source pixels; scale = visible width / W."""
    if preset not in PRESETS:
        raise ValueError(f'unknown preset {preset!r}; choose from {sorted(PRESETS)}')
    s0, s1, x0, x1 = PRESETS[preset]
    people = [a for a in actors if not a.get('prop')]
    ytop = max(0.0, min([a['bbox'][1] for a in people], default=H) - 0.03 * H)
    smax = min(1.0, H * aspect / W)
    out = []
    for f in range(frames):
        u = ease(f / max(1, frames - 1))
        s = min(smax, s0 + (s1 - s0) * u)
        while True:
            vh = s * W / aspect
            cy = min(H / 2, ytop + vh / 2)
            cy = max(vh / 2, min(H - vh / 2, cy))
            if cy - vh / 2 <= ytop + 1 or s >= smax:
                break
            s = min(smax, s + 0.01)
        half = s * W / 2
        cx = max(half, min(W - half, W / 2 + W * (x0 + (x1 - x0) * u)))
        out.append((cx, cy, s))
    return out


def actor_motion(actor, W, H, frames, fps, preset, seed_phase):
    """Idle acting for one actor: [(rotation_deg, scale_x, scale_y, dx_px)] per frame.

    Weight-shift sway plus breathing. Props do not move. Very large pieces (usually several figures the
    cutout merged) move gently. dx is depth parallax against the camera pan: lower (nearer) actors slide more.
    """
    big = actor['area'] > 0.18 * W * H
    prop = actor.get('prop')
    sway = 0 if prop else (0.3 if big else 1.2 + 0.8 * ((seed_phase * 7.13) % 1))
    breath = 0 if prop else (0.004 if big else 0.012)
    _, _, x0, x1 = PRESETS[preset]
    depth = actor['base'][1] / H
    k = 0 if prop else (0.15 if big else 0.6)   # props stay fixed to the background; only the camera moves
    out = []
    for f in range(frames):
        t = f / fps
        b = 1 + breath * math.sin(t * 2 * math.pi / 2.6 + seed_phase)
        u = ease(f / max(1, frames - 1))
        out.append((sway * math.sin(t * 1.1 + seed_phase), 1 / b ** 0.5, b, -(x1 - x0) * W * (u - 0.5) * k * depth))
    return out
