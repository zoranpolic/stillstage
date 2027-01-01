"""One contact sheet for reviewing a first cut: the riskiest frame of every shot that needs a look."""
import os

import numpy as np

TILE_W, TILE_H, BAR = 640, 360, 34


def _label(img, text):
    import cv2
    bar = np.full((BAR, img.shape[1], 3), 24, np.uint8)
    cv2.putText(bar, text[:80], (8, BAR - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def _selection(report, shots):
    by_name = {s['name']: (i, s) for i, s in enumerate(shots)}
    risks = {r.get('shot'): r for r in report.get('shot_risk', [])}
    items = []
    for row in report.get('review_first', []):
        items.append((row['shot'], 'review'))
    for name in report.get('smear_flagged', []) or []:
        items.append((name, 'smear'))
    for name, r in risks.items():
        # A shot the shot list forced to the original still was a human choice; nothing new to review.
        if r.get('actual_mode') == 'camera_only_original' and set(r.get('reasons') or []) - {'safe_forced'}:
            items.append((name, 'camera_only'))
    return by_name, risks, items


def _build_review_sheet(report, shots, paths, plans, out_path, cols=3, tile_cache=None):
    """Write out_path (JPEG) and return it, or None when no shot needs a look.

    Included, in this order: review_first shots (worst frame, seen fill tinted magenta), shots still flagged
    by the smear check, and shots that fell back to camera-only (middle frame, with the reason)."""
    import cv2
    from . import qa
    by_name, risks, items = _selection(report, shots)
    seen = set()
    status = {'complete': True, 'issues': []}
    def incomplete(reason):
        status['complete'] = False
        status['issues'].append(reason)
    tiles = []
    for name, why in items:
        if name not in by_name:
            incomplete('unknown shot')
            continue
        if name in seen:
            continue
        seen.add(name)
        i, shot = by_name[name]
        clip = paths[i] if i < len(paths) else None
        if not clip or not os.path.isfile(clip):
            incomplete('missing clip')
            continue
        build = lambda: _build_tile(name, why, shot, clip, risks.get(name, {}), plans.get(i))
        if tile_cache is None:
            tile, tile_status = build()
        else:
            tile, tile_status = tile_cache(name, why, i, build)
        if not tile_status['complete']:
            status['complete'] = False
            status['issues'].extend(tile_status['issues'])
        if tile is not None:
            tiles.append(tile)
    if not tiles:
        return None, status
    return _assemble_tiles(tiles, out_path, cols), status


def _build_tile(name, why, shot, clip, r, plan):
    import cv2
    from . import qa
    status = {'complete': True, 'issues': []}
    def incomplete(reason):
        status['complete'] = False
        status['issues'].append(reason)
    frame, mask = shot['frames'] // 2, None
    if why == 'review' and plan:
        st = qa.show_through(plan, plan.get('source') or shot['src'], want_mask=True)
        frame = st['frame'] or 0
        mask = st.get('mask')
    if why == 'review' and (not plan or (plan.get('actors') and plan.get('motion') and mask is None)):
        incomplete('missing review mask or plan')
    img = qa._frames(clip, [frame]).get(frame)
    if img is None:
        incomplete('missing decoded frame')
        return None, status
    if not np.any(img):
        incomplete('black decoded frame')
    if mask is not None and mask.shape != img.shape[:2]:
        incomplete('mask dimensions differ')
    if mask is not None and mask.shape == img.shape[:2]:
        img = img.copy()
        img[mask] = (img[mask] * 0.45 + np.array([255, 0, 255]) * 0.55).astype(np.uint8)
    st_info = r.get('show_through') or {}
    if why == 'review':
        pct = st_info.get('undamped_revealed_pct') or st_info.get('revealed_pct')
        text = f"{name}  revealed fill {pct}%  sway x{r.get('motion_scale')}"
    elif why == 'smear':
        text = f'{name}  smear check still flags'
    else:
        text = f"{name}  camera-only: {', '.join(r.get('reasons') or []) or 'requested'}"
    choice = r.get('preset_choice') if isinstance(r.get('preset_choice'), dict) else {}
    if choice.get('preset'):
        text += f"  move {choice['preset']}{' (auto)' if choice.get('mode') == 'auto' else ''}"
    tile = _label(cv2.resize(img, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA), f'f{frame}  {text}')
    return tile, status

def _assemble_tiles(tiles, out_path, cols):
    import cv2
    rows = [tiles[k:k + cols] for k in range(0, len(tiles), cols)]
    blank = np.zeros_like(tiles[0])
    sheet = np.vstack([np.hstack(r + [blank] * (cols - len(r))) for r in rows])
    if not cv2.imwrite(out_path, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88]):
        raise OSError(f'could not write review sheet: {out_path}')
    return out_path


def review_sheet(report, shots, paths, plans, out_path, cols=3):
    """Write the review JPEG, or return None when no shot needs a look."""
    return _build_review_sheet(report, shots, paths, plans, out_path, cols)[0]


def caption_sheet(final, captions, out_path, res=None, cols=6, tile_w=320):
    """One small labelled tile per caption, from the finished cut at the caption's middle frame, so covers
    (a caption over hands or action) are found in one look. Returns out_path, or None without captions."""
    import cv2
    from . import qa
    caps = [c for c in captions if c.get('end', 0) > c.get('start', 0)]
    if not caps:
        return None
    mids = [(c['start'] + c['end'] - 1) // 2 for c in caps]
    grabbed = qa._frames(final, sorted(set(mids)))
    tile_h = tile_w * 9 // 16
    tiles = []
    for k, (c, f) in enumerate(zip(caps, mids)):
        img = grabbed.get(f)
        if img is None:
            img = np.zeros((tile_h, tile_w, 3), np.uint8)
        img = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        bar = np.full((22, tile_w, 3), 24, np.uint8)
        tag = ' gutter' if c.get('gutter') is True else ''
        cv2.putText(bar, f'#{k} f{f}{tag}', (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, img]))
    cols = min(cols, len(tiles))
    blank = np.zeros_like(tiles[0])
    rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
    sheet = np.vstack([np.hstack(r + [blank] * (cols - len(r))) for r in rows])
    if not cv2.imwrite(out_path, sheet, [cv2.IMWRITE_JPEG_QUALITY, 85]):
        raise OSError(f'could not write caption sheet: {out_path}')
    return out_path
