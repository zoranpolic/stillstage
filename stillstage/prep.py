"""Still image -> actor layers + clean background plate, with no manual input.

The cutout model (rembg, u2net by default) finds the figures. Each figure's outline is filled so that faces the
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


def _session(model='u2net'):
    from rembg import new_session
    return new_session(model)


def prepare(path, out, session=None, overrides=None, min_area=0.004, overwrite=False):
    import cv2
    from PIL import Image
    from rembg import remove
    overrides = overrides or {}
    if os.path.isdir(out) and os.listdir(out) and not overwrite:
        raise FileExistsError(f'{out} is not empty; pass overwrite=True (or --overwrite) to replace its contents')
    os.makedirs(out, exist_ok=True)
    src = Image.open(path).convert('RGB')
    W, H = src.size
    a = np.array(remove(src, session=session or _session()))[:, :, 3]
    boxes = overrides.get('exclude_boxes', [])
    excl = np.zeros((H, W), bool)
    for x, y, w, h in boxes:
        excl[max(0, y):y + h, max(0, x):x + w] = True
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
        p = os.path.join(out, f'actor{len(actors)}.png')
        Image.fromarray(np.dstack([rgb, al])).save(p)
        actors.append({'png': p, 'bbox': [x, y, w, h], 'base': [x + w // 2, y + h], 'area': area, 'prop': w > 1.2 * h})
    for k in overrides.get('props', []):
        if 0 <= k < len(actors):
            actors[k]['prop'] = True
    for k in overrides.get('move', []):
        if 0 <= k < len(actors):
            actors[k]['prop'] = False
    mask = cv2.dilate(keep * 255, np.ones((21, 21), np.uint8))
    mask[excl] = 0
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    plate = cv2.inpaint(bgr, mask, 15, cv2.INPAINT_TELEA)
    plate[excl] = bgr[excl]         # excluded areas keep their original pixels exactly
    cv2.imwrite(os.path.join(out, 'plate.png'), plate)
    scene = {'W': W, 'H': H, 'source': os.path.abspath(path), 'actors': actors}
    with open(os.path.join(out, 'scene.json'), 'w') as f:
        json.dump(scene, f, indent=1)
    return scene
