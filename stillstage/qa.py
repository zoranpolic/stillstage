"""Automatic checks on a finished cut: frame clock, black edges, and cutout smears."""
import glob, json, os, subprocess, time
import numpy as np
from .util import count_frames


def dark_edge_frames(path, res=1080, strip=12, threshold=25):
    """Frames whose top or bottom strip is near black: the camera showed past the picture edge.
    One decode: both strips are averaged to one gray pixel each and read as (top, bottom) pairs."""
    RW = res * 16 // 9
    graph = (f'[0:v]split[a][b];[a]crop={RW}:{strip}:0:0,scale=1:1[t];'
             f'[b]crop={RW}:{strip}:0:{res - strip},scale=1:1[u];[t][u]vstack')
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-filter_complex', graph, '-f', 'rawvideo',
                          '-pix_fmt', 'gray', '-'], capture_output=True).stdout
    return {'dark_top_frames': int(sum(1 for b in raw[0::2] if b < threshold)),
            'dark_bottom_frames': int(sum(1 for b in raw[1::2] if b < threshold))}


def clock(path, expected):
    n = count_frames(path)
    return {'encoded_frames': n, 'expected_frames': expected, 'clock_ok': n == expected}


def _frame(path, n):
    import cv2
    r = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-vf', f'select=eq(n\\,{n})', '-frames:v', '1', '-f', 'image2pipe',
                        '-vcodec', 'png', '-'], capture_output=True).stdout
    return cv2.imdecode(np.frombuffer(r, np.uint8), cv2.IMREAD_COLOR) if r else None


def _frames(path, ns):
    """Decode several frames (BGR) in one ffmpeg pass; returns {n: frame or None}."""
    ns = sorted(set(int(n) for n in ns))
    probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height',
                            '-of', 'csv=p=0', path], capture_output=True, text=True).stdout.strip().split(',')
    try:
        w, h = int(probe[0]), int(probe[1])
    except (ValueError, IndexError):
        return {n: _frame(path, n) for n in ns}
    expr = '+'.join(f'eq(n\\,{n})' for n in ns)
    # -frames:v stops decoding after the last wanted frame instead of reading the clip to its end.
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-vf', f'select={expr}', '-fps_mode', 'passthrough',
                          '-frames:v', str(len(ns)), '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                         capture_output=True).stdout
    size = w * h * 3
    got = [np.frombuffer(raw[k * size:(k + 1) * size], np.uint8).reshape(h, w, 3).copy()
           for k in range(len(raw) // size)]
    if len(got) != len(ns):
        return {n: _frame(path, n) for n in ns}   # fall back to one decode per frame
    return dict(zip(ns, got))


def _blocks(a, B):
    h, w = a.shape[:2]
    return a[:h // B * B, :w // B * B].reshape(h // B, B, w // B, B)


def smear_score(src, frame, B=32, keep=0.35, floor=15.0, min_patch=6):
    """Percent of the frame covered by smear patches: blocks where the frame keeps < `keep` of the aligned
    source's detail. The source is aligned with ORB + a partial affine (camera zoom/pan). Frame-border
    blocks are ignored (framing and parallax) and only patches of >= `min_patch` blocks count."""
    import cv2
    g1, g2 = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY), cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(3000)
    k1, d1 = orb.detectAndCompute(g1, None)
    k2, d2 = orb.detectAndCompute(g2, None)
    if d1 is None or d2 is None:
        return None, None
    m = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2), key=lambda x: x.distance)[:400]
    if len(m) < 20:
        return None, None
    M, _ = cv2.estimateAffinePartial2D(np.float32([k1[x.queryIdx].pt for x in m]), np.float32([k2[x.trainIdx].pt for x in m]),
                                       method=cv2.RANSAC, ransacReprojThreshold=4)
    if M is None:
        return None, None
    size = (frame.shape[1], frame.shape[0])
    warped = cv2.cvtColor(cv2.warpAffine(src, M, size, flags=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    valid = cv2.warpAffine(np.full(g1.shape, 255, np.uint8), M, size) > 0
    energy = lambda g: _blocks(np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3)), B).mean(axis=(1, 3))
    es, ef = energy(warped), energy(g2)
    vb = cv2.erode(_blocks(valid, B).all(axis=(1, 3)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    vb[:2, :] = vb[-2:, :] = False
    vb[:, :2] = vb[:, -2:] = False
    bad = ((es > floor) & (ef < keep * es) & vb).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bad, connectivity=8)
    bad = np.isin(lab, [k for k in range(1, n) if st[k, 4] >= min_patch])
    return float(100 * bad.mean()), bad


def _decoder_identity():
    """The resolved ffmpeg binary and its version line: a different decoder may decode differently."""
    import shutil
    found = shutil.which('ffmpeg')
    if not found:
        raise RuntimeError('ffmpeg not found')
    real = os.path.realpath(found)
    st = os.stat(real)
    stamp = (real, st.st_size, st.st_mtime_ns)
    if stamp not in _DECODER_VERSIONS:
        _DECODER_VERSIONS[stamp] = subprocess.run([real, '-version'], capture_output=True, text=True, timeout=5,
                                                  check=True).stdout.splitlines()[0]
    return [real, _DECODER_VERSIONS[stamp], st.st_size, st.st_mtime_ns]


_DECODER_VERSIONS = {}


def _smear_memo_path(shot, clip, threshold, samples):
    """Where an unflagged smear result for this exact clip is kept, or None when it cannot be keyed."""
    import hashlib
    from .util import sha16, package_code_identity, pixel_library_versions
    try:
        clip = os.fspath(clip)
        key = json.dumps({'smear': 2, 'clip': sha16(clip), 'src': sha16(os.fspath(shot['src'])),
                          'frames': shot['frames'], 'threshold': threshold, 'samples': list(samples),
                          'code': package_code_identity(), 'libraries': pixel_library_versions(),
                          'decoder': _decoder_identity()}, sort_keys=True)
    except Exception:   # noqa: BLE001 - unkeyed: scan as usual, keep nothing
        return None
    return clip + '.smear-' + hashlib.sha256(key.encode()).hexdigest()[:16] + '.json'


def _read_smear_memo(path, name, threshold, samples):
    """Only an unflagged result is reused, and only if it is exactly what the scan can produce."""
    import math
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path) as fh:
            row = json.load(fh)
    except Exception:   # noqa: BLE001 - unreadable: rescan
        return None
    if not isinstance(row, dict) or set(row) != {'shot', 'smear_pct', 'at', 'flag'} or row['shot'] != name:
        return None
    pct = row['smear_pct']
    if not (isinstance(pct, (int, float)) and not isinstance(pct, bool) and math.isfinite(pct) and 0 <= pct <= threshold):
        return None
    if row['flag'] is not False or not (row['at'] is None or row['at'] in samples):
        return None
    if row['at'] is None and pct != 0:   # the worst frame is recorded whenever any sample scored above zero
        return None
    return row


def _write_smear_memo(path, row):
    temporary = path + '.tmp-' + os.urandom(8).hex()
    try:
        with open(temporary, 'w') as fh:
            json.dump({k: row[k] for k in ('shot', 'smear_pct', 'at', 'flag')}, fh, allow_nan=False)
        os.replace(temporary, path)
    except Exception:   # noqa: BLE001 - optional: a missing memo only costs a rescan
        try:
            os.remove(temporary)
        except OSError:
            pass


def smear_row(i, s, c, out_dir, threshold=0.6, samples=(0.25, 0.5, 0.75)):
    """One still shot's smear row (the scan smearscan runs per shot), usable as soon as its clip exists."""
    return _measured_smear_row(i, s, c, out_dir, threshold, samples)[0]


def _measured_smear_row(i, s, c, out_dir, threshold=0.6, samples=(0.25, 0.5, 0.75)):
    """(row, complete): complete only for a validated memo or a scan that measured every requested sample
    with a finite score; never inferred from an unflagged or zero row."""
    import cv2
    os.makedirs(out_dir, exist_ok=True)
    qa_started = time.perf_counter()
    memo_path = _smear_memo_path(s, c, threshold, samples)
    kept = _read_smear_memo(memo_path, s['name'], threshold, samples)
    if kept is not None:
        return dict(kept, qa_s=time.perf_counter() - qa_started, reused=True), True
    src = cv2.imread(s['src'])
    complete = src is not None   # only a scan that measured every requested sample may be kept
    worst = (0.0, None, None, None)
    grabbed = _frames(c, [int(s['frames'] * q) for q in samples])
    for q in samples:
        f = grabbed.get(int(s['frames'] * q))
        if f is None:
            complete = False
            continue
        pct, bad = smear_score(src, f)
        if not (isinstance(pct, (int, float)) and not isinstance(pct, bool) and np.isfinite(pct)):
            complete = False
            continue
        if pct > worst[0]:
            worst = (pct, q, f, bad)
    row = {'shot': s['name'], 'smear_pct': round(worst[0], 2), 'at': worst[1], 'flag': worst[0] > threshold}
    if row['flag']:
        f, bad, B = worst[2].copy(), worst[3], 32
        for y, x in zip(*np.nonzero(bad)):
            cv2.rectangle(f, (int(x) * B, int(y) * B), (int(x) * B + B, int(y) * B + B), (0, 0, 255), 2)
        row['image'] = os.path.join(out_dir, f'{i:03d}-{s["name"]}.jpg')
        cv2.imwrite(row['image'], cv2.resize(f, (960, 540)))
    if not row['flag'] and complete and memo_path and \
            _smear_memo_path(s, c, threshold, samples) == memo_path:   # inputs unchanged during the scan
        _write_smear_memo(memo_path, row)
    row['qa_s'] = time.perf_counter() - qa_started
    return row, complete


def smear_row_bound(i, s, c, out_dir, threshold=0.6, samples=(0.25, 0.5, 0.75)):
    """smear_row plus the content key it was measured against: (key, row), or None when the scan was not
    complete (a missing or non-finite sample), or the clip, its source or anything else in the key could
    not be pinned or changed while it was being scanned."""
    before = _smear_memo_path(s, c, threshold, samples)
    if before is None:
        return None
    row, complete = _measured_smear_row(i, s, c, out_dir, threshold, samples)
    if not complete:   # a missing or non-finite sample: the ordinary scan runs later instead
        return None
    return (before, row) if _smear_memo_path(s, c, threshold, samples) == before else None


def smearscan(shots, clips, out_dir, threshold=0.6, samples=(0.25, 0.5, 0.75), precomputed=None):
    """Score every still shot; write marked JPGs for flagged ones. Returns the report dict.

    precomputed: {index: (key, row)} from smear_row_bound calls made while rendering. A row is used only
    when the content key computed now, with these settings, is the one it was measured against (same clip
    and source bytes, frames, threshold, samples, code and decoder); any other shot is scanned here."""
    precomputed = precomputed or {}
    def one(i, s, c):
        kept = precomputed.get(i)
        if kept is not None:
            now = _smear_memo_path(s, c, threshold, samples)
            if now is not None and now == kept[0]:
                return kept[1]
        return smear_row(i, s, c, out_dir, threshold, samples)
    os.makedirs(out_dir, exist_ok=True)
    from concurrent.futures import ThreadPoolExecutor
    jobs = [(i, s, c) for i, (s, c) in enumerate(zip(shots, clips)) if s.get('kind', 'still') == 'still' and c]
    # Each scan waits on its own ffmpeg frame grab; the renders are done by now, so use every core.
    with ThreadPoolExecutor(max(1, min(os.cpu_count() or 4, len(jobs)))) as ex:
        rows = list(ex.map(lambda job: one(*job), jobs))   # order preserved
    rep = {'threshold_pct': threshold, 'flagged': [r['shot'] for r in rows if r['flag']], 'shots': rows}
    with open(os.path.join(out_dir, 'smear-report.json'), 'w') as fh:
        json.dump(rep, fh, indent=1)
    return rep


SHOW_THROUGH_PCT = 1.0   # policy threshold, set on illustrated stills; not a calibrated probability
REVEALED_PCT = 1.0       # above this, idle motion is damped (MOTION_SCALES) until the revealed fill is smaller
MOTION_SCALES = (0.6, 0.35)


def show_through(plan, source, B=32, diff=20.0, solid=9, block_fill=0.25, min_patch=4, want_mask=False, reveal_policy=None, *, batch_frames=False, per_region=False):
    """Where the filled plate would be seen, checked before any encode. Returns a dict:

    through_pct: percent of the frame where fill shows THROUGH a covering (translucent) figure. Used as an
        automatic camera-only gate.
    revealed_pct: percent where fill is revealed beside a moved figure. Motion always reveals some fill and
        good fill looks fine, so this only ranks shots for review; it never decides a fallback.
    frame: the frame index with the larger through_pct (or revealed_pct when none shows through).
    mask: with want_mask, a boolean output-resolution array of the seen fill at that frame.

    The rest frame and the frame of largest actor displacement are each drawn twice, over the filled plate
    and over the untouched source; patches where the two differ are fill the viewer sees. Thin edge halos
    are removed by a `solid`-pixel erosion and only patches of >= min_patch blocks count.

    Explicit reveal_policy additionally measures every frame using this same
    render/diff/coverage path. trajectory_* retains the existing block metric;
    critical_revealed_pct uses raw revealed pixels inside each visible manual
    rectangle (floor/ceil raster bounds), without erosion or block filtering.
    Raw critical through and visible-fill maxima are also reported independently,
    each with its own frame/region witness. critical_frame/critical_region refer
    only to the revealed maximum; ties retain the earliest frame/region order.
    Any critical through pixels exceed policy (strict zero allowance); revealed
    pixels use the explicit budget. Unknown ownership, partial coverage or no
    visible active region stays unknown.
    Original global metrics retain their two-frame sampling. on_exceeded does not
    execute an action here. Source-byte verification belongs to the caller;
    policy validation/mapping perform no source-file IO.

    Opt-in batch_frames keeps two native frame generators for an exhaustive
    policy trajectory; callers must admit both actor caches in their memory
    budget. Opt-in per_region adds reference-equivalent region result records
    using this same mapping/raw loop, not additional renders. Defaults retain
    the original calls and result dictionary. Both generators close on exit.
    """
    import cv2
    from . import fast2d
    result = {'through_pct': 0.0, 'revealed_pct': 0.0, 'frame': None}
    policy = None
    if reveal_policy is not None:
        import math
        from .caption_protection import mapped_regions
        from .reveal_policy import validate
        policy = validate(reveal_policy, [plan['W'], plan['H']])
        budget = policy['max_critical_revealed_pct']
        result.update(critical_revealed_pct=None, critical_frame=None, reveal_status='unknown',
                      trajectory_through_pct=0.0, trajectory_revealed_pct=0.0,
                      critical_through_pct=None, critical_visible_fill_pct=None,
                      critical_through_frame=None, critical_through_region=None,
                      critical_visible_fill_frame=None, critical_visible_fill_region=None)
    if not plan.get('actors') or not plan.get('motion'):
        if per_region:
            result['per_region'] = ([{'id':r['id'],'metrics':dict(result)} for r in policy['regions']]
                                    if policy is not None else [])
        return result
    n = len(plan['camera'])
    disp = [max(abs(m[f][0]) * 3 + abs(m[f][3]) + (abs(m[f][1] - 1) + abs(m[f][2] - 1)) * 300
                for m in plan['motion']) for f in range(n)]

    def patch_pct(mask):
        mask = cv2.erode(mask.astype(np.uint8), np.ones((solid, solid), np.uint8))
        bad = (_blocks(mask, B).mean(axis=(1, 3)) > block_fill).astype(np.uint8)
        k, lab, st, _ = cv2.connectedComponentsWithStats(bad, connectivity=8)
        return round(float(100 * np.isin(lab, [j for j in range(1, k) if st[j, 4] >= min_patch]).mean()), 2)

    best_key = (-1.0, -1.0)
    sampled = {0, int(np.argmax(disp))}
    critical, critical_frame, critical_region = -1., None, None
    critical_through = critical_visible = 0.
    through_frame = through_region = visible_frame = visible_region = None
    unknown = policy is not None and (policy.get('coverage') != 'complete' or not policy['regions'])
    policy_checked = set()
    region_states = {}
    if per_region and policy is not None:
        for row in policy['regions']:
            region_states[row['id']] = dict(unknown=policy.get('coverage')!='complete',
                critical=-1.,through=0.,visible=0.,frame=None,through_frame=None,
                visible_frame=None,checked=set())
    batch_a = batch_b = None
    batch_mode = batch_frames and policy is not None
    batch_started = False
    try:
        for f in (range(n) if policy is not None else sorted(sampled)):
            one = dict(plan, camera=[plan['camera'][f]], motion=[[m[f]] for m in plan['motion']])
            try:
                if batch_mode and not batch_started:
                    batch_started = True
                    batch_a = fast2d.frames(plan)
                    batch_b = fast2d.frames(dict(plan, plate=source))
                a = next(batch_a if batch_mode else fast2d.frames(one)).astype(np.float32)
                b = next(batch_b if batch_mode else fast2d.frames(dict(one, plate=source))).astype(np.float32)
                coverage = fast2d.coverage(one, 0)
                if policy is not None and (a.ndim != 3 or a.shape[2] != 3 or a.shape != b.shape or
                        coverage.shape != a.shape[:2] or not np.isfinite(a).all() or
                        not np.isfinite(b).all() or not np.isfinite(coverage).all()):
                    raise ValueError('incomplete/nonfinite policy pixels')
            except (StopIteration, ValueError, TypeError, AttributeError, IndexError):
                if policy is None:
                    raise
                unknown = True
                for state in region_states.values():
                    state['unknown'] = True
                continue
            differs = np.abs(a - b).mean(axis=2) > diff
            covered = coverage > 0.02
            through, revealed = patch_pct(differs & covered), patch_pct(differs & ~covered)
            if policy is not None:
                result['trajectory_through_pct'] = max(result['trajectory_through_pct'], through)
                result['trajectory_revealed_pct'] = max(result['trajectory_revealed_pct'], revealed)
            if f in sampled:
                result['through_pct'] = max(result['through_pct'], through)
                result['revealed_pct'] = max(result['revealed_pct'], revealed)
                if (through, revealed) > best_key:
                    best_key, result['frame'] = (through, revealed), f
                    if want_mask:
                        result['mask'] = cv2.erode(differs.astype(np.uint8), np.ones((solid, solid), np.uint8)) > 0
            if policy is not None:
                boxes, missing = mapped_regions(policy, plan, f, a.shape[0])
                unknown = unknown or bool(missing)
                for region_id in missing:
                    if region_id in region_states:
                        region_states[region_id]['unknown'] = True
                raw_revealed = differs & ~covered
                for region_id, rect in boxes:
                    x0,y0,x1,y1 = rect
                    left,top = max(0, math.floor(x0)),max(0, math.floor(y0))
                    right,bottom = min(a.shape[1], math.ceil(x1)),min(a.shape[0], math.ceil(y1))
                    if right <= left or bottom <= top:
                        unknown = True
                        if region_id in region_states:
                            region_states[region_id]['unknown'] = True
                        continue
                    policy_checked.add(region_id)
                    fraction = float(100 * raw_revealed[top:bottom,left:right].mean())
                    through_fraction = float(100 * (differs & covered)[top:bottom,left:right].mean())
                    visible_fraction = float(100 * differs[top:bottom,left:right].mean())
                    if through_fraction > critical_through:
                        critical_through, through_frame, through_region = through_fraction, f, region_id
                    if visible_fraction > critical_visible:
                        critical_visible, visible_frame, visible_region = visible_fraction, f, region_id
                    if fraction > critical:
                        critical,critical_frame,critical_region = fraction,f,region_id
                    if region_id in region_states:
                        state=region_states[region_id]
                        state['checked'].add(region_id)
                        if fraction > state['critical']:
                            state['critical'],state['frame']=fraction,f
                        if through_fraction > state['through']:
                            state['through'],state['through_frame']=through_fraction,f
                        if visible_fraction > state['visible']:
                            state['visible'],state['visible_frame']=visible_fraction,f
    finally:
        for iterator in (batch_a, batch_b):
            close = getattr(iterator, 'close', None)
            if close is not None:
                close()
    if policy is not None:
        # Inactive windows are excluded; no visible active protection proves nothing.
        if not unknown and critical >= 0:
            reasons = ([] if critical <= budget else ['critical_reveal_budget']) + ([] if critical_through == 0 else ['critical_show_through'])
            result.update(critical_revealed_pct=critical, critical_through_pct=critical_through,
                          critical_visible_fill_pct=critical_visible, critical_frame=critical_frame,
                          critical_through_frame=through_frame, critical_through_region=through_region,
                          critical_visible_fill_frame=visible_frame, critical_visible_fill_region=visible_region,
                          critical_region=critical_region,
                          reveal_status='exceeded' if reasons else 'clear', reveal_reasons=reasons)
        result['critical_checked_regions'] = sorted(policy_checked)
    if per_region:
        rows=[]
        for region_id,state in region_states.items():
            metrics={key:value for key,value in result.items()
                     if not key.startswith('critical_') and key not in ('reveal_status','reveal_reasons')}
            metrics.update(critical_revealed_pct=None,critical_frame=None,reveal_status='unknown',
                critical_through_pct=None,critical_visible_fill_pct=None,
                critical_through_frame=None,critical_through_region=None,
                critical_visible_fill_frame=None,critical_visible_fill_region=None,
                critical_checked_regions=sorted(state['checked']))
            if not state['unknown'] and state['critical'] >= 0:
                reasons=([] if state['critical'] <= budget else ['critical_reveal_budget']) + ([] if state['through']==0 else ['critical_show_through'])
                metrics.update(critical_revealed_pct=state['critical'],critical_through_pct=state['through'],
                    critical_visible_fill_pct=state['visible'],critical_frame=state['frame'],
                    critical_region=region_id,critical_through_frame=state['through_frame'],
                    critical_through_region=region_id if state['through_frame'] is not None else None,
                    critical_visible_fill_frame=state['visible_frame'],
                    critical_visible_fill_region=region_id if state['visible_frame'] is not None else None,
                    reveal_status='exceeded' if reasons else 'clear',reveal_reasons=reasons)
            rows.append({'id':region_id,'metrics':metrics})
        result['per_region']=rows
    return result
