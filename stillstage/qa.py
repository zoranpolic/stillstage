"""Automatic checks on a finished cut: frame clock, black edges, and cutout smears."""
import glob, json, os, subprocess, time
import numpy as np
from .util import count_frames


def dark_edge_frames(path, res=1080, strip=12, threshold=25):
    """Frames whose top or bottom strip is near black: the camera showed past the picture edge."""
    RW = res * 16 // 9
    out = {}
    for name, y in (('dark_top_frames', 0), ('dark_bottom_frames', res - strip)):
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-vf', f'crop={RW}:{strip}:0:{y},scale=1:1', '-f', 'rawvideo',
                              '-pix_fmt', 'gray', '-'], capture_output=True).stdout
        out[name] = int(sum(1 for b in raw if b < threshold))
    return out


def clock(path, expected):
    n = count_frames(path)
    return {'encoded_frames': n, 'expected_frames': expected, 'clock_ok': n == expected}


def _frame(path, n):
    import cv2
    r = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-vf', f'select=eq(n\\,{n})', '-frames:v', '1', '-f', 'image2pipe',
                        '-vcodec', 'png', '-'], capture_output=True).stdout
    return cv2.imdecode(np.frombuffer(r, np.uint8), cv2.IMREAD_COLOR) if r else None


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


def smearscan(shots, clips, out_dir, threshold=0.6, samples=(0.25, 0.5, 0.75)):
    """Score every still shot; write marked JPGs for flagged ones. Returns the report dict."""
    import cv2
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for i, (s, c) in enumerate(zip(shots, clips)):
        if s.get('kind', 'still') != 'still' or not c:
            continue
        qa_started = time.perf_counter()
        src = cv2.imread(s['src'])
        worst = (0.0, None, None, None)
        for q in samples:
            f = _frame(c, int(s['frames'] * q))
            if f is None:
                continue
            pct, bad = smear_score(src, f)
            if pct is not None and pct > worst[0]:
                worst = (pct, q, f, bad)
        row = {'shot': s['name'], 'smear_pct': round(worst[0], 2), 'at': worst[1], 'flag': worst[0] > threshold}
        if row['flag']:
            f, bad, B = worst[2].copy(), worst[3], 32
            for y, x in zip(*np.nonzero(bad)):
                cv2.rectangle(f, (int(x) * B, int(y) * B), (int(x) * B + B, int(y) * B + B), (0, 0, 255), 2)
            row['image'] = os.path.join(out_dir, f'{i:03d}-{s["name"]}.jpg')
            cv2.imwrite(row['image'], cv2.resize(f, (960, 540)))
        row['qa_s'] = time.perf_counter() - qa_started
        rows.append(row)
    rep = {'threshold_pct': threshold, 'flagged': [r['shot'] for r in rows if r['flag']], 'shots': rows}
    with open(os.path.join(out_dir, 'smear-report.json'), 'w') as fh:
        json.dump(rep, fh, indent=1)
    return rep
