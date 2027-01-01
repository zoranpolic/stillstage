"""Still image -> actor layers + clean background plate, with no manual input.

The cutout models (rembg: isnet-general-use, then u2net) find the figures; the most confident cutout is kept
(see cutout_score), and scene.json records the scores. Each figure's outline is filled so that faces the
model was unsure about are not lost. Connected figures bigger than 0.4% of the image become actors; wide ones
(wider than 1.2x their height) are marked as props and do not sway. The plate is the image with only the kept
actors filled in (OpenCV Telea inpaint), so small rejected fragments stay as original background.

Overrides (optional dict):
  props: [actor index, ...]           force these actors to be props (no idle motion)
  move:  [actor index, ...]           force these actors to move even if wide (animals lying down, etc.)
  exclude_boxes: [[x, y, w, h], ...]  never treat pixels in these boxes as an actor (they stay in the plate)
"""
import json, os
import numpy as np


DEFAULT_MODELS = ('isnet-general-use', 'u2net')   # tried in order; the most confident cutout wins


def _session(model=','.join(DEFAULT_MODELS)):
    """One rembg session, or a list of them for a comma-separated model list (the best cutout is kept per still)."""
    from rembg import new_session
    names = [m.strip() for m in str(model).split(',') if m.strip()]
    # CPU only: same masks on every machine, and no waiting on a busy macOS Neural Engine compiler.
    mk = lambda m: new_session(m, providers=['CPUExecutionProvider'])
    return mk(names[0]) if len(names) == 1 else [mk(m) for m in names]


def cutout_score(a, min_area=0.004):
    """Lower is better. Unsure (semi-transparent) foreground plus foreground lost in fragments too small to
    become actors. An empty or near-full mask scores 9 (the model found nothing, or took the whole picture)."""
    import cv2
    fg = a > 8
    f = float(fg.mean())
    if f < 0.01 or f > 0.85:
        return 9.0
    soft = float(((a > 8) & (a < 230)).sum()) / fg.sum()
    n, _, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), 8)
    big = sum(int(st[i, 4]) for i in range(1, n) if st[i, 4] >= min_area * a.size)
    return round(float(soft + 1.0 - big / float(fg.sum())), 4)


def find_heads(comp, min_prom=0.06):
    """Head boxes [x, y, w, h] for one actor mask: prominent peaks of its top edge.

    A cutout can join several figures (a person holding a cart, a person and a cat). The top edge of the
    mask still rises at each head, so every peak that stands clearly above its surroundings gets a box. It
    errs on the side of reporting a tall prop top (a cloche, a hat) as a head, which only makes caption and
    framing choices more careful."""
    H, W = comp.shape
    cols = comp.any(axis=0)
    if not cols.any():
        return []
    top = np.where(cols, comp.argmax(axis=0), H).astype(float)
    xs = np.flatnonzero(cols)
    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    bh = H - top[x0:x1].min()
    k = max(3, (x1 - x0) // 60) | 1
    sm = np.convolve(np.pad(top[x0:x1], k // 2, mode='edge'), np.ones(k) / k, mode='valid')
    win = max(5, (x1 - x0) // 20)
    heads, used = [], np.zeros(len(sm), bool)
    for i in np.argsort(sm):
        if used[i]:
            continue
        lo, hi = max(0, i - win), min(len(sm), i + win + 1)
        if sm[i] > sm[lo:hi].min():
            continue
        lo3, hi3 = max(0, i - 3 * win), min(len(sm), i + 3 * win + 1)
        rise = min(sm[lo3:i + 1].max(), sm[i:hi3].max()) - sm[i]
        if rise < min_prom * H and heads:
            continue
        band = sm <= sm[i] + 0.12 * bh
        a = i
        while a > 0 and band[a - 1]:
            a -= 1
        b = i
        while b < len(sm) - 1 and band[b + 1]:
            b += 1
        w = b - a + 1
        y = int(sm[i])
        heads.append([int(x0 + a), y, int(w), int(min(H - y, max(0.18 * bh, min(0.9 * w, 0.3 * bh))))])
        used[max(0, a - win):b + win + 1] = True
    return sorted(heads)


def best_alpha(src, sessions, min_area=0.004):
    """Run each cutout session and keep the alpha with the lowest cutout_score. Returns (alpha, index, scores)."""
    from rembg import remove
    best, scores = None, []
    for i, sess in enumerate(sessions):
        a = np.array(remove(src, session=sess))[:, :, 3]
        scores.append(cutout_score(a, min_area))
        if best is None or scores[-1] < scores[best[1]]:
            best = (a, i)
    return best[0], best[1], scores


MASK_KEYS = ('retain_background_mask', 'protect_foreground_mask')


def retained_background(overrides, size, base=None):
    """Explicit binary image-space selections, never inferred depth.

    White retained pixels stay original in the plate and leave moving cutouts.
    White protected pixels veto retention; existing exclude_boxes still win.
    Relative paths in direct prep calls bind to the source image directory.
    """
    from pathlib import Path
    from PIL import Image
    masks = []
    for key in MASK_KEYS:
        value = overrides.get(key)
        if value is None:
            masks.append(np.zeros((size[1], size[0]), dtype=bool))
            continue
        if not isinstance(value, str) or not value:
            raise ValueError(f'{key} must be an image path')
        path = Path(value)
        if not path.is_absolute():
            path = Path(base or '.') / path
        with Image.open(path) as image:
            if image.size != size or image.mode not in ('1', 'L'):
                raise ValueError(f'{key} must be a source-sized binary grayscale image')
            data = np.array(image.convert('L'))
        if not np.isin(data, [0, 255]).all():
            raise ValueError(f'{key} must contain only 0 and 255')
        masks.append(data == 255)
    return masks[0] & ~masks[1]


def prepare(path, out, session=None, overrides=None, min_area=0.004, overwrite=False, ring=21):
    import cv2
    from PIL import Image
    from rembg import remove
    overrides = overrides or {}
    if os.path.isdir(out) and os.listdir(out) and not overwrite:
        raise FileExistsError(f'{out} is not empty; pass overwrite=True (or --overwrite) to replace its contents')
    os.makedirs(out, exist_ok=True)
    src = Image.open(path).convert('RGB')
    W, H = src.size
    retained = retained_background(overrides, (W, H), os.path.dirname(os.path.abspath(path)))
    sessions = session if isinstance(session, (list, tuple)) else [session or _session()]
    a, chosen, scores = best_alpha(src, sessions, min_area)
    boxes = overrides.get('exclude_boxes', [])
    excl = np.zeros((H, W), bool)
    for x, y, w, h in boxes:
        excl[max(0, y):y + h, max(0, x):x + w] = True
    excl |= retained
    m = ((a > 8) & ~excl).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    m = np.zeros_like(m)
    cv2.drawContours(m, cs, -1, 1, -1)
    m[excl] = 0                     # exclusions win over closing and outline filling
    a = np.where(excl, 0, a)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    rgb = np.array(src)
    actors, keep = [], np.zeros_like(m)
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in st[i])
        if area < min_area * W * H:
            continue
        keep[lab == i] = 1
        comp = (lab == i).astype(np.uint8)
        al = np.maximum(np.where(comp > 0, 255, 0).astype(np.uint8),
                        np.where(cv2.dilate(comp, np.ones((9, 9), np.uint8)) > 0, a, 0))
        al = cv2.erode(cv2.GaussianBlur(al, (3, 3), 0), np.ones((3, 3), np.uint8))
        al[excl] = 0
        p = os.path.join(out, f'actor{len(actors)}.png')
        Image.fromarray(np.dstack([rgb, al])).save(p)
        # Wide and short = a prop (cart, table, bench). Wide but tall is usually figures joined together
        # (a person holding a cart, a person and a cat), so it keeps its idle motion.
        actors.append({'png': p, 'bbox': [x, y, w, h], 'base': [x + w // 2, y + h], 'area': area,
                       'prop': w > 1.2 * h and h < 0.45 * H, 'heads': find_heads(comp)})
    for k in overrides.get('props', []):
        if 0 <= k < len(actors):
            actors[k]['prop'] = True
    for k in overrides.get('move', []):
        if 0 <= k < len(actors):
            actors[k]['prop'] = False
    from .risk import alpha_risk
    alpha_stats = alpha_risk(a, keep)
    # Fill only where a kept actor may uncover the background: its own pixels plus a ring for its motion.
    # Foreground the cutout found but did not keep (small fragments of a figure it split) is never filled:
    # those pixels stay original, so a split figure is not smeared away.
    dropped = ((a > 8) & (keep == 0)).astype(np.uint8)
    dropped = cv2.dilate(dropped, np.ones((3, 3), np.uint8)) > 0
    mask = cv2.dilate(keep * 255, np.ones((ring, ring), np.uint8))
    mask[dropped & (keep == 0)] = 0
    mask[excl] = 0
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    plate = cv2.inpaint(bgr, mask, 15, cv2.INPAINT_TELEA)
    plate[excl] = bgr[excl]         # excluded areas keep their original pixels exactly
    cv2.imwrite(os.path.join(out, 'plate.png'), plate)
    fg = float((a > 8).sum()) or 1.0
    risk = {
        'dropped_fraction': round(float(((a > 8) & (keep == 0)).sum()) / fg, 4),   # foreground left in fragments
        'soft_fraction': round(float(((a > 8) & (a < 230)).sum()) / fg, 4),       # unsure (semi-transparent) foreground
        'cutout_scores': scores, 'cutout_choice': chosen,
    }
    scene = {'W': W, 'H': H, 'source': os.path.abspath(path), 'actors': actors, 'risk': risk, 'alpha_stats': alpha_stats}
    with open(os.path.join(out, 'scene.json'), 'w') as f:
        json.dump(scene, f, indent=1)
    return scene
