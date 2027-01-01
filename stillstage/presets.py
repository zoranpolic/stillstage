"""Camera presets and framing, in pure Python so they can be tested without Blender.

A preset moves an orthographic camera over a still of size W x H. Scale is the visible width as a
fraction of W. Framing rules, applied on every frame:
  * the camera never shows past the picture edge (scale is clamped to the picture height for wide stills);
  * full non-prop motion envelopes stay in frame whenever source/aspect permits.
"""
import math

PRESETS = {  # name: (scale_start, scale_end, x_start, x_end); x is an offset from centre as a fraction of W
    'full': (1.0, 1.0, 0.0, 0.0),  # explicit widest static camera for source composition
    'push': (0.97, 0.90, 0.0, 0.0),
    'pull': (0.90, 0.97, 0.0, 0.0),
    'panL': (0.90, 0.90, 0.035, -0.035),
    'panR': (0.90, 0.90, -0.035, 0.035),
    'hold': (0.95, 0.94, 0.0, 0.003),
    'pushL': (0.97, 0.88, 0.0, -0.03),
    'pushR': (0.97, 0.88, 0.0, 0.03),
}
ASPECT = 16 / 9



def choose_preset(W, H, actors, requested=None):
    """Choose from component bounds, without claiming semantic figure detection."""
    if requested is not None:
        if requested not in PRESETS:
            raise ValueError(f'unknown preset {requested!r}; choose from {sorted(PRESETS)}')
        return {'preset': requested, 'mode': 'explicit', 'reason': 'requested', 'uncertainty': None}
    result = {'preset': 'hold', 'mode': 'auto', 'reason': 'unknown_composition',
              'uncertainty': 'Segmentation bounds do not establish figure identity or count.'}
    figures = [a for a in actors if not a.get('prop')]
    if not figures:
        result['reason'] = 'no_non_prop_actor_bounds'
        return result
    boxes = []
    for a in figures:
        box = a.get('bbox')
        if (not isinstance(box, (list, tuple)) or len(box) != 4 or
                any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) for v in box)):
            result['reason'] = 'invalid_actor_bounds'
            return result
        x, y, w, h = box
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > W or y + h > H:
            result['reason'] = 'invalid_actor_bounds'
            return result
        boxes.append(box)
    # Composition: move toward where the faces are. Head boxes weigh by area (closer faces matter more);
    # components without head estimates count by their own box.
    points = []
    for a, box in zip(figures, boxes):
        def valid_head(h):
            return (isinstance(h, (list, tuple)) and len(h) == 4
                    and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                            and math.isfinite(v) for v in h)
                    and h[2] > 0 and h[3] > 0
                    and math.isfinite(h[0] + h[2] / 2)
                    and math.isfinite(h[2] * h[3])
                    and math.isfinite((h[0] + h[2] / 2) * (h[2] * h[3])))
        heads = [h for h in (a.get('heads') or []) if valid_head(h)]
        for hx, hy, hw, hh in heads or [box]:
            points.append((hx + hw / 2, hw * hh))
    weighted = sum(px * wt for px, wt in points)
    weight = sum(wt for _, wt in points)
    if not math.isfinite(weighted) or not math.isfinite(weight):
        # Even individually finite head contributions can overflow in aggregate.
        points = [(x + w / 2, w * h) for x, y, w, h in boxes]
        weighted = sum(px * wt for px, wt in points)
        weight = sum(wt for _, wt in points)
    cx = weighted / max(1e-9, weight)
    if not math.isfinite(cx):
        cx = W / 2  # conservative centred choice for pathological actor geometry
    x0 = min(b[0] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes)
    offset, span = cx / W - 0.5, (x1 - x0) / W
    result['subject_x'] = round(cx / W, 3)
    if len(boxes) == 1 and span < .45:
        x, _, w, _ = boxes[0]
        left, right = x / W, (W - x - w) / W
        if abs(left - right) >= .20:   # a lone figure walks into the open side
            result.update(preset='panR' if right > left else 'panL', reason='pan_toward_open_side')
            return result
    if abs(offset) >= .07:
        result.update(preset='pushR' if offset > 0 else 'pushL', reason='push_toward_faces')
    elif span >= .85:
        result.update(preset='pull', reason='reveal_wide_centered_group')
    else:
        result.update(preset='push', reason='push_into_centered_group')
    return result


def ease(u):
    """Cosine ease-in-out on [0, 1]."""
    return 0.5 - 0.5 * math.cos(math.pi * u)


def actor_rect(actor, state, head_fraction=None):
    """Source-pixel (left, top, right, bottom) after Blender's pivot transform.

    Positive world rotation becomes negative rotation in y-down source pixels.
    head_fraction selects the top of the original bbox before transforming it.
    """
    x, y, w, h = actor['bbox']
    if head_fraction is not None:
        if not 0 < head_fraction <= 1:
            raise ValueError('head_fraction must be in (0, 1]')
        h *= head_fraction
    bx, by = actor['base']
    rot, sx, sy, dx = state
    c, sn = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    points = []
    for px, py in ((x, y), (x + w, y), (x, y + h), (x + w, y + h)):
        rx, ry = (px - bx) * sx, (py - by) * sy
        points.append((bx + dx + c * rx + sn * ry, by - sn * rx + c * ry))
    return (min(p[0] for p in points), min(p[1] for p in points),
            max(p[0] for p in points), max(p[1] for p in points))


def _frame_rects(actors, motion, frame):
    return [(k, actor_rect(a, motion[k][frame] if motion is not None else (0, 1, 1, 0)))
            for k, a in enumerate(actors) if not a.get('prop')]


def _head_rects(actors, motion, frame):
    rects, unknown = [], []
    for k, actor in enumerate(actors):
        if actor.get('prop'):
            continue
        heads = actor.get('heads')
        if not isinstance(heads, (list, tuple)) or not heads:
            unknown.append(k)
            continue
        for head in heads:
            if (not isinstance(head, (list, tuple)) or len(head) != 4 or
                any(isinstance(v, bool) or not isinstance(v, (int, float)) or
                    not math.isfinite(v) for v in head) or head[2] <= 0 or head[3] <= 0):
                unknown.append(k)
                continue
            state = motion[k][frame] if motion is not None else (0, 1, 1, 0)
            rects.append((k, actor_rect(dict(actor, bbox=head), state)))
    return rects, sorted(set(unknown))


def _framing_rects(actors, motion, frame):
    return _frame_rects(actors, motion, frame) + _head_rects(actors, motion, frame)[0]


def framing_diagnostic(W, H, actors, camera, motion=None, aspect=ASPECT):
    """Report clipped actor envelopes; margins are preferences, not guarantees."""
    unresolved, head_unresolved, head_unknown = [], [], []
    for f, (cx, cy, scale) in enumerate(camera):
        hw, hh = scale * W / 2, scale * W / aspect / 2
        missing = [k for k, (l, t, r, b) in _frame_rects(actors, motion, f)
                   if l < cx - hw - 1e-6 or r > cx + hw + 1e-6
                   or t < cy - hh - 1e-6 or b > cy + hh + 1e-6]
        if missing:
            unresolved.append({'frame': f, 'actors': missing})
        heads, unknown = _head_rects(actors, motion, f)
        clipped = sorted(set(k for k, (l, t, r, b) in heads
                             if l < cx - hw - 1e-6 or r > cx + hw + 1e-6
                             or t < cy - hh - 1e-6 or b > cy + hh + 1e-6))
        if clipped:
            head_unresolved.append({'frame': f, 'actors': clipped})
        if unknown:
            head_unknown.append({'frame': f, 'actors': unknown})
    sufficient = any(not a.get('prop') for a in actors)
    return {'complete': sufficient and not unresolved, 'unresolved': unresolved,
            'metadata_sufficient': sufficient,
            'reason': None if sufficient else 'no_non_prop_actor_bounds',
            'heads': {'complete': sufficient and not head_unknown and not head_unresolved,
                      'unresolved': head_unresolved, 'unknown': head_unknown},
            'frame_index_base': 0}


def camera_path(W, H, actors, preset, frames, aspect=ASPECT, motion=None):
    """Source-pixel camera path; widen before shifting to retain whole figures.

    Source edges are absolute limits. framing_diagnostic reports impossible fits.
    motion, if given, is indexed by actor then frame, like the render plan.
    """
    if preset not in PRESETS:
        raise ValueError(f'unknown preset {preset!r}; choose from {sorted(PRESETS)}')
    s0, s1, x0, x1 = PRESETS[preset]
    smax = min(1.0, H * aspect / W)
    # A shared motion envelope avoids camera jitter as figures sway and breathe.
    rects = [r for f in range(frames) for _, r in _framing_rects(actors, motion, f)]
    bounds = None
    if rects:
        bounds = (min(r[0] for r in rects), min(r[1] for r in rects),
                  max(r[2] for r in rects), max(r[3] for r in rects))
    envelope = bounds
    out = []
    for f in range(frames):
        bounds = envelope
        if envelope and (envelope[2] - envelope[0] > smax * W or
                         envelope[3] - envelope[1] > smax * W / aspect):
            local = [r for _, r in _framing_rects(actors, motion, f)]
            bounds = (min(r[0] for r in local), min(r[1] for r in local),
                      max(r[2] for r in local), max(r[3] for r in local))
        u = ease(f / max(1, frames - 1))
        # Unknown/all-prop segmentation must not authorize a decorative crop.
        s = min(smax, s0 + (s1 - s0) * u) if bounds else smax
        if bounds:
            l, t, r, b = bounds
            padded = (max(0, l - .03 * W), max(0, t - .03 * H),
                      min(W, r + .03 * W), min(H, b + .03 * H))
            s = min(smax, max(s, (padded[2] - padded[0]) / W,
                                 (padded[3] - padded[1]) * aspect / W))
        hw, hh = s * W / 2, s * W / aspect / 2
        cx, cy = W / 2 + (W * (x0 + (x1 - x0) * u) if bounds else 0), H / 2
        if bounds:
            for axis, half, limit in ((0, hw, W), (1, hh, H)):
                low, high = max(half, bounds[axis + 2] - half), min(limit - half, bounds[axis] + half)
                plow, phigh = max(half, padded[axis + 2] - half), min(limit - half, padded[axis] + half)
                value = cx if axis == 0 else cy
                if plow <= phigh:
                    value = max(plow, min(phigh, value))
                elif low <= high:
                    value = max(low, min(high, value))
                else:
                    # Impossible vertical fits favor heads; diagnostics retain failure.
                    value = (bounds[0] + bounds[2]) / 2 if axis == 0 else padded[1] + half
                if axis == 0:
                    cx = value
                else:
                    cy = value
        cx = max(hw, min(W - hw, cx))
        cy = max(hh, min(H - hh, cy))
        out.append((cx, cy, s))
    return out


def actor_motion(actor, W, H, frames, fps, preset, seed_phase, amount=1.0):
    """Idle acting for one actor: [(rotation_deg, scale_x, scale_y, dx_px)] per frame.

    Weight-shift sway plus breathing. Props do not move. Very large pieces (usually several figures the
    cutout merged) move gently. dx is depth parallax against the camera pan: lower (nearer) actors slide more.
    amount scales all idle motion (1 = normal); fill-aware planning lowers it when motion reveals much fill.
    """
    if preset == 'full':
        return [(0, 1, 1, 0)] * frames
    big = actor['area'] > 0.18 * W * H
    prop = actor.get('prop')
    sway = 0 if prop else (0.3 if big else 1.2 + 0.8 * ((seed_phase * 7.13) % 1))
    breath = 0 if prop else (0.004 if big else 0.012)
    _, _, x0, x1 = PRESETS[preset]
    depth = actor['base'][1] / H
    k = 0 if prop else (0.15 if big else 0.6)   # props stay fixed to the background; only the camera moves
    sway, breath, k = sway * amount, breath * amount, k * amount
    out = []
    for f in range(frames):
        t = f / fps
        b = 1 + breath * math.sin(t * 2 * math.pi / 2.6 + seed_phase)
        u = ease(f / max(1, frames - 1))
        out.append((sway * math.sin(t * 1.1 + seed_phase), 1 / b ** 0.5, b, -(x1 - x0) * W * (u - 0.5) * k * depth))
    return out
