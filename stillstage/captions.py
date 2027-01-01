"""Frame-exhaustive caption placement against transformed actor head bounds.

Bounds check only detected actor heads; other plate figures remain unverified.
They are conservative geometry checks, not a semantic face detector. Contexts
without explicit head bounds remain unknown and never receive a collision-free verdict.
"""
import math
from numbers import Real

from .assemble import caption_geometry
from .presets import actor_rect


def _overlap(a, b):
    return max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))


def layout_captions(captions, contexts, res=1080, font_path=None):
    """Return copied captions with resolved caption_pos, and JSON-safe diagnostics.

    Windows use half-open output frame indices. Each position's score is summed
    overlap area over every relevant actor and frame; known ties choose bottom.
    Every non-prop actor needs explicit source-coordinate heads [x, y, w, h].
    Missing, empty or malformed heads leave frames unknown; bbox tops are not faces.
    Unknown auto placement defaults bottom as a heuristic, never a clearance. Explicit
    top/bottom overrides are honored while still reporting their collisions.
    """
    result, diagnostics = [], []
    RW, RH = res * 16 // 9, res
    for index, caption in enumerate(captions):
        requested = caption.get('caption_pos', 'auto')
        if requested not in ('auto', 'top', 'bottom'):
            raise ValueError('caption_pos must be auto, top or bottom')
        start, end = caption['start'], caption['end']
        if start < 0 or end <= start:
            raise ValueError('caption needs a nonnegative, nonempty frame window')
        panels = {}
        for pos in ('top', 'bottom'):
            x0, y0, x1, y1 = caption_geometry(caption['text'], res, font_path, pos)['panel']
            panels[pos] = (x0, y0, x1 + 1, y1 + 1)
        scores = {'top': 0., 'bottom': 0.}
        checked, covered, unknown, names = set(), set(), set(), []
        for ctx in contexts:
            lo, hi = max(start, ctx['out_start']), min(end, ctx['out_end'])
            if hi <= lo:
                continue
            names.append(ctx.get('name', ''))
            covered.update(range(lo, hi))
            plan = ctx.get('plan')
            if not plan or not all(k in plan for k in ('W', 'H', 'camera', 'framing_actors', 'framing_motion')):
                unknown.update(range(lo, hi))
                continue
            actors, motion, camera = plan['framing_actors'], plan['framing_motion'], plan['camera']
            if not any(not actor.get('prop') for actor in actors):
                unknown.update(range(lo, hi))
                continue
            for frame in range(lo, hi):
                local = frame - ctx['out_start']
                if local >= len(camera) or len(motion) != len(actors) or any(local >= len(m) for m in motion):
                    unknown.add(frame)
                    continue
                cx, cy, scale = camera[local]
                vw = scale * plan['W']
                vh = vw / (16 / 9)
                if vw <= 0:
                    raise ValueError('camera scale must be positive')
                heads_known = True
                for ai, actor in enumerate(actors):
                    if actor.get('prop'):
                        continue
                    heads = actor.get('heads')
                    if not isinstance(heads, (list, tuple)) or not heads:
                        heads_known = False
                        continue
                    for bounds in heads:
                        if (not isinstance(bounds, (list, tuple)) or len(bounds) != 4
                                or not all(isinstance(v, Real) and not isinstance(v, bool)
                                           and math.isfinite(v) for v in bounds)
                                or bounds[2] <= 0 or bounds[3] <= 0):
                            heads_known = False
                            continue
                        # Bounds are source coordinates, transformed about the actor's
                        # original pivot, not about an independently inferred head pivot.
                        left, top, right, bottom = actor_rect(
                            dict(actor, bbox=bounds), motion[ai][local])
                        head = ((left - cx + vw / 2) * RW / vw,
                                (top - cy + vh / 2) * RH / vh,
                                (right - cx + vw / 2) * RW / vw,
                                (bottom - cy + vh / 2) * RH / vh)
                        head = (max(0., head[0]), max(0., head[1]), min(RW, head[2]), min(RH, head[3]))
                        for pos in scores:
                            scores[pos] += _overlap(panels[pos], head)
                if heads_known:
                    checked.add(frame)
                else:
                    unknown.add(frame)
        unknown.update(set(range(start, end)) - covered)
        if requested == 'auto':
            pos = 'bottom' if unknown else min(scores, key=lambda p: (scores[p], p != 'bottom'))
        else:
            pos = requested
        unresolved = bool(unknown) or (scores['top'] > 0 and scores['bottom'] > 0)
        status = 'unknown' if unknown else ('collision' if scores[pos] > 0 else 'clear')
        result.append(dict(caption, caption_pos=pos))
        diagnostics.append({'caption': index, 'position': pos, 'requested': requested,
                            'status': status, 'unresolved': unresolved,
                            'coverage': 'detected_actor_heads_only',
                            'plate_figures_unverified': True,
                            'overlap': scores, 'checked_frames': len(checked),
                            'unknown_frames': len(unknown), 'shots': names})
    return result, diagnostics
