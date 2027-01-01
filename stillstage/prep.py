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


def _session(model=','.join(DEFAULT_MODELS), accel=None):
    """One rembg session, or a list of them for a comma-separated model list (the best cutout is kept per still).

    accel='coreml' (drafts only, opt-in): run the same weights through onnxruntime's CoreML provider. Mattes
    differ slightly from CPU, so the matte cache keys them apart (providers are part of the model identity).
    Any failure keeps the CPU session.
    """
    names = [m.strip() for m in str(model).split(',') if m.strip()]
    # CPU by default: same masks on every machine, and no waiting on a busy macOS Neural Engine compiler.
    sessions = [_new_session(m, ['CPUExecutionProvider']) for m in names]
    if accel == 'coreml':
        _accelerate_coreml(sessions)
    return sessions[0] if len(sessions) == 1 else sessions


SPIN_KEYS = ('session.intra_op.allow_spinning', 'session.inter_op.allow_spinning')


def _new_session(name, providers):
    """A rembg session with onnxruntime's idle-thread spinning turned off. Spinning changes only how idle
    threads wait, never the results; with several prep workers sharing the cores it burns CPU the other
    workers need. Uses rembg's sess_opts argument where new_session accepts it; an older rembg
    without it keeps onnxruntime's default, and the reason is recorded (spin_settings reports it).
    STILLSTAGE_ORT_SPINNING=1 keeps onnxruntime's default."""
    import inspect
    from rembg import new_session
    if os.environ.get('STILLSTAGE_ORT_SPINNING', '').strip() == '1':
        return new_session(name, providers=providers)
    try:
        import onnxruntime as ort
    except ImportError:   # no onnxruntime to configure; rembg decides
        return new_session(name, providers=providers)
    try:
        accepts = 'sess_opts' in inspect.signature(new_session).parameters
    except (TypeError, ValueError):
        accepts = False
    if accepts:
        options = ort.SessionOptions()
        if 'OMP_NUM_THREADS' in os.environ:   # as rembg.new_session does when it makes the options itself
            options.inter_op_num_threads = int(os.environ['OMP_NUM_THREADS'])
            options.intra_op_num_threads = int(os.environ['OMP_NUM_THREADS'])
        for key in SPIN_KEYS:
            options.add_session_config_entry(key, '0')
        return new_session(name, providers=providers, sess_opts=options)
    session = new_session(name, providers=providers)   # older rembg: its own options, default spinning
    session._stillstage_spin_note = 'default kept: rembg new_session has no sess_opts'
    return session


def spin_settings(sessions):
    """Read back the idle-thread spinning settings from each actual onnxruntime session ('0' = off,
    None = onnxruntime default, which spins)."""
    found = []
    for sess in (sessions if isinstance(sessions, list) else [sessions]):
        inner = getattr(sess, 'inner_session', None)
        try:
            options = inner.get_session_options()
            values = {}
            for key in SPIN_KEYS:
                try:
                    values[key] = options.get_session_config_entry(key)
                except RuntimeError as exc:
                    # onnxruntime's own wording for an entry that was never set: that means its default
                    if str(exc).strip() == f'SessionOptions does not have configuration with key: {key}':
                        values[key] = None
                    else:
                        values[key] = {'error': type(exc).__name__, 'message': str(exc)[:200]}
        except Exception as exc:
            values = {'error': type(exc).__name__}
        note = getattr(sess, '_stillstage_spin_note', None)
        found.append({'model': getattr(sess, 'model_name', None), **values, **({'note': note} if note else {})})
    return found


def _accelerate_coreml(sessions, timeout=None):
    """Swap each session's onnxruntime graph for a CoreML one, loading them in parallel.

    Keeps the CPU graph on any failure, and for any load not finished within `timeout` seconds
    (STILLSTAGE_COREML_TIMEOUT, default 60): a slow or stuck macOS model compiler never stalls a draft,
    and a late load is discarded rather than swapped in mid-run. Returns the number of sessions swapped.
    """
    import threading
    import onnxruntime as ort
    if 'CoreMLExecutionProvider' not in ort.get_available_providers():
        return 0
    if timeout is None:
        timeout = float(os.environ.get('STILLSTAGE_COREML_TIMEOUT', '') or 60)
    built = [None] * len(sessions)

    def load(i, sess):
        path = getattr(getattr(sess, 'inner_session', None), '_model_path', None)
        if not path:
            return
        try:
            built[i] = ort.InferenceSession(path, providers=['CoreMLExecutionProvider', 'CPUExecutionProvider'])
        except Exception:
            pass
    threads = [threading.Thread(target=load, args=(i, s), daemon=True) for i, s in enumerate(sessions)]
    for t in threads:
        t.start()
    deadline = __import__('time').monotonic() + timeout
    for t in threads:
        t.join(max(0.0, deadline - __import__('time').monotonic()))
    swapped = 0
    for sess, t, graph in zip(sessions, threads, built):
        if not t.is_alive() and graph is not None:
            sess.inner_session = graph
            swapped += 1
    return swapped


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


FILL_SCALE = 1.0   # plate fill resolution for normal cuts; drafts use DRAFT_FILL_SCALE
DRAFT_FILL_SCALE = 0.25


def fill_plate(bgr, mask, scale=FILL_SCALE, radius=15):
    """Telea fill of mask > 0. Below scale 1 the fill is computed on a downscaled copy and only the masked
    pixels take the upscaled result: Telea time grows with pixels and radius squared, and the fill is a soft
    smear either way (about 10x faster at 0.5 on illustrated stills, mean difference about 5/255 in the mask).
    Drafts only: a softer fill also lowers smear-check scores without removing the smudge, so normal cuts keep
    the full-size fill that the smear check was tuned on."""
    import cv2
    if scale >= 1:
        return cv2.inpaint(bgr, mask, radius, cv2.INPAINT_TELEA)
    H, W = mask.shape
    w, h = max(1, round(W * scale)), max(1, round(H * scale))
    small = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
    small_mask = cv2.dilate(cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST), np.ones((3, 3), np.uint8))
    fill = cv2.resize(cv2.inpaint(small, small_mask, max(3, round(radius * scale)), cv2.INPAINT_TELEA), (W, H),
                      interpolation=cv2.INTER_CUBIC)
    return np.where(mask[..., None] > 0, fill, bgr)


def cached_fill_plate(bgr, mask, scale, cache_dir):
    """fill_plate through an exact content-keyed cache beside the alpha cache (in its fill/ folder).

    The key binds the source pixels, the mask, the scale and radius, fill_plate's own code and the OpenCV and
    NumPy versions; Telea is deterministic, so a hit returns the bytes a fresh fill would. Without a
    fingerprintable fill_plate, or for anything but a uint8 H x W x 3 image and a same-sized uint8 mask, the cache
    is bypassed and the fill runs as before. Equivalence holds for the pinned native OpenCV build, not for a
    replaced cv2.inpaint."""
    import cv2
    from .alpha_cache import cached_fill, call_identity, digest
    bgr, mask = np.asarray(bgr), np.asarray(mask)
    if (bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3 or mask.dtype != np.uint8
            or mask.shape != bgr.shape[:2]):
        return fill_plate(bgr, mask, scale)   # only the supported uint8 BGR + uint8 mask inputs are cached
    code = call_identity(fill_plate)
    if code is None:
        return fill_plate(bgr, mask, scale)
    bgr, mask = np.ascontiguousarray(bgr), np.ascontiguousarray(mask)
    identity = {'kind': 'plate-fill', 'version': 1, 'shape': list(bgr.shape), 'mask_shape': list(mask.shape),
                'pixels': digest(bgr.tobytes()), 'mask': digest(mask.tobytes()), 'mask_dtype': str(mask.dtype),
                'scale': float(scale).hex(), 'radius': 15, 'code': code,
                'libraries': {'cv2': cv2.__version__, 'numpy': np.__version__}}
    return cached_fill(os.path.join(cache_dir, 'fill'), identity, lambda: fill_plate(bgr, mask, scale), bgr.shape)


def matting_provenance(session):
    """Which cutout models and library versions produced this scene: mattes differ across rembg versions."""
    from importlib import metadata
    def version(pkg):
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return None
    sessions = session if isinstance(session, (list, tuple)) else [session]
    names = [getattr(s, 'model_name', None) or type(s).__name__ for s in sessions if s is not None]
    return {'models': names, 'rembg': version('rembg'), 'onnxruntime': version('onnxruntime')}


def _existing_weight_path(name):
    """The file rembg would load for `name`, found the way rembg finds it, without constructing or downloading.

    rembg 2.0.91+: the session class's resolve_existing (per-model directory first, then the legacy flat
    home). Older rembg: the flat u2net_home(). Returns None when the model or file is unknown.
    """
    try:
        from rembg.sessions import sessions_class
    except Exception:
        return None
    for cls in sessions_class:
        try:
            if cls.name() != name:
                continue
            fname = name + '.onnx'
            if hasattr(cls, 'resolve_existing'):
                return cls.resolve_existing(fname)
            path = os.path.join(cls.u2net_home(), fname)
            return path if os.path.exists(path) else None
        except Exception:
            return None
    return None


def layer_provenance(model):
    """Cheap identity of what would produce new mattes, without loading a model or downloading one.

    Library versions, platform, and each local weight file's digest (memoized by stat). A missing weight
    file records None, so a later run with the file present prepares again rather than trusting old layers.
    """
    import platform
    from importlib import metadata
    from .alpha_cache import _model_digest

    def version(pkg):
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return None
    weights = {}
    for name in [n.strip() for n in str(model).split(',') if n.strip()]:
        path = _existing_weight_path(name)
        try:
            st = os.stat(path) if path else None
        except OSError:
            st = None
        if st is None:
            # Unresolvable (missing, unknown model or custom location): never reuse prepared layers.
            weights[name] = 'unverified-' + os.urandom(8).hex()
        else:
            weights[name] = _model_digest(os.path.realpath(path),
                                          (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    return {'rembg': version('rembg'), 'onnxruntime': version('onnxruntime'), 'numpy': version('numpy'),
            'pillow': version('pillow'), 'opencv': version('opencv-python-headless') or version('opencv-python'),
            'system': platform.system(), 'machine': platform.machine(), 'weights': weights}


def framing_exclusion_mask(boxes, size):
    """Validate optional source-space rectangles for framing metadata only."""
    W, H = size
    if not isinstance(boxes, list):
        raise ValueError('framing_exclude_boxes must be a list')
    mask = np.zeros((H, W), bool)
    for box in boxes:
        if (not isinstance(box, (list, tuple)) or len(box) != 4
                or any(type(v) is not int for v in box)):
            raise ValueError('framing_exclude_boxes require integer [x, y, width, height] rectangles')
        x, y, w, h = box
        if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > W or y + h > H:
            raise ValueError('framing_exclude_boxes must be positive rectangles inside the source')
        mask[y:y+h, x:x+w] = True
    return mask


def framing_extras(alphas, keep, excl, min_area=0.004):
    """Figures any cutout model found outside the kept actors: static framing-only envelopes.

    They stay in the plate and never move, but camera and caption framing keep them in view like moving
    actors (always as figures, never as props). Regions are what remains of the union of every model's
    foreground after removing a margin around the kept actors, opened so thin bridges do not join them."""
    import cv2
    if not alphas:
        return []
    H, W = keep.shape
    peak = np.maximum.reduce([np.asarray(a) for a in alphas])
    near_keep = cv2.dilate(keep.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    def regions(mask):
        r = (mask & ~excl & ~near_keep).astype(np.uint8)
        r = cv2.morphologyEx(r, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        return cv2.morphologyEx(r, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) & ~excl
    # Hysteresis: a figure must be confidently found (alpha > 128), but its extent follows the faint matte
    # (alpha > 32) connected to it. Matting versions differ mostly in how soft edges such as hair come out.
    strong, soft = regions(peak > 128), regions(peak > 32)
    n, lab, st, _ = cv2.connectedComponentsWithStats(soft | strong, 8)
    seeded = np.zeros(n, bool)
    seeded[np.unique(lab[strong > 0])] = True
    rest = (seeded[lab] & (lab > 0)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(rest, 8)
    extras = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in st[i])
        if area < min_area * W * H:
            continue
        comp = (lab == i).astype(np.uint8)
        extras.append({'bbox': [x, y, w, h], 'base': [x + w // 2, y + h], 'area': area, 'static': True,
                       'prop': False, 'heads': find_heads(comp)})
    return extras


def best_alpha(src, sessions, min_area=0.004, all_alphas=None, alpha_cache_dir=None, cache_context=None):
    """Run each cutout session and keep the alpha with the lowest cutout_score. Returns (alpha, index, scores).

    If all_alphas is a list, every session's alpha is appended to it (for framing-only figures)."""
    from rembg import remove
    best, scores = None, []
    for i, sess in enumerate(sessions):
        def produce():
            return np.array(remove(src, session=sess))[:, :, 3]
        identity = None
        if alpha_cache_dir is not None and cache_context is not None:
            from .alpha_cache import model_identity, cached_alpha, call_identity
            model = model_identity(sess)
            adapter = call_identity(best_alpha)
            if model is not None and adapter is not None:
                identity = dict(cache_context, model=model, remove_call=adapter)
        a = (cached_alpha(alpha_cache_dir, identity, produce, src.size)
             if identity is not None else produce())
        if all_alphas is not None:
            all_alphas.append(a)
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


def prepare(path, out, session=None, overrides=None, min_area=0.004, overwrite=False, ring=21, fill_scale=FILL_SCALE, alpha_cache_dir=None,
            png_level=None, paint=True):
    """png_level: zlib level for actor PNGs (None = Pillow's default). Lower is faster and larger; pixels are identical.

    paint=False writes the original pixels as plate.png instead of filling behind the figures, for layers that
    are only ever shown camera-only from the original; the scene records plate_painted: false."""
    import cv2
    from PIL import Image
    from rembg import remove
    overrides = overrides or {}
    if alpha_cache_dir is None:
        alpha_cache_dir = os.environ.get('STILLSTAGE_ALPHA_CACHE_DIR') or None
    if os.path.isdir(out) and os.listdir(out) and not overwrite:
        raise FileExistsError(f'{out} is not empty; pass overwrite=True (or --overwrite) to replace its contents')
    os.makedirs(out, exist_ok=True)
    src = Image.open(path).convert('RGB')
    W, H = src.size
    framing_excl = framing_exclusion_mask(overrides.get('framing_exclude_boxes', []), (W, H))
    retained = retained_background(overrides, (W, H), os.path.dirname(os.path.abspath(path)))
    resolved = _session() if session is None else session
    sessions = list(resolved) if isinstance(resolved, (list, tuple)) else [resolved]
    alphas = []
    cache_context = None
    if alpha_cache_dir is not None:
        from .alpha_cache import context
        cache_context = context(path, src, overrides, matting_provenance(resolved))
    a, chosen, scores = best_alpha(src, sessions, min_area, all_alphas=alphas,
                                   alpha_cache_dir=alpha_cache_dir, cache_context=cache_context)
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
        Image.fromarray(np.dstack([rgb, al])).save(p, **({} if png_level is None else {'compress_level': png_level}))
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
    if paint:
        plate = (fill_plate(bgr, mask, fill_scale) if alpha_cache_dir is None else
                 cached_fill_plate(bgr, mask, fill_scale, alpha_cache_dir))
        plate[excl] = bgr[excl]     # excluded areas keep their original pixels exactly
    else:
        plate = bgr.copy()
    cv2.imwrite(os.path.join(out, 'plate.png'), plate)
    fg = float((a > 8).sum()) or 1.0
    risk = {
        'dropped_fraction': round(float(((a > 8) & (keep == 0)).sum()) / fg, 4),   # foreground left in fragments
        'soft_fraction': round(float(((a > 8) & (a < 230)).sum()) / fg, 4),       # unsure (semi-transparent) foreground
        'cutout_scores': scores, 'cutout_choice': chosen,
    }
    scene = {'W': W, 'H': H, 'source': os.path.abspath(path), 'actors': actors, 'risk': risk, 'alpha_stats': alpha_stats}
    scene['framing_extra'] = framing_extras(alphas, keep, excl | framing_excl, min_area)
    scene['matting'] = matting_provenance(sessions)
    if not paint:
        scene['plate_painted'] = False
    with open(os.path.join(out, 'scene.json'), 'w') as f:
        json.dump(scene, f, indent=1)
    return scene
