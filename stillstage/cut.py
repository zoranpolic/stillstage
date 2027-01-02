"""Shot list -> first cut. See README for the shot-list format."""
import json, os, time
from . import assemble, backends, clips, progress, qa, alpha_cache
from .captions import layout_captions
from .risk import risk_decision


def load_spec(path, *, provenance=None):
    import io
    with open(path, 'rb') as f:
        payload = f.read()
    # Same text-mode JSON semantics, using a single captured byte sequence.
    with io.TextIOWrapper(io.BytesIO(payload)) as f:
        spec = json.load(f)
    if provenance is not None:
        provenance['spec_bytes'] = payload
    base = os.path.dirname(os.path.abspath(path))
    def fix(p):
        return p if p is None or os.path.isabs(p) else os.path.normpath(os.path.join(base, p))
    for s in spec['shots']:
        s.setdefault('kind', 'still')
        for key in ('retain_background_mask', 'protect_foreground_mask'):
            if key in s.get('overrides', {}):
                s['overrides'][key] = fix(s['overrides'][key])
        for k in ('src', 'after_still', 'poses', 'manifest'):
            if k in s:
                s[k] = fix(s[k])
        if isinstance(s.get('clean_patch'), str):
            s['clean_patch'] = fix(s['clean_patch'])   # drawn-mouth patch, relative to the shot list
        if isinstance(s.get('placement'), str):
            s['placement'] = fix(s['placement'])          # a placement JSON file, relative to the shot list
        elif isinstance(s.get('placement'), dict) and 'plate' in s['placement']:
            s['placement']['plate'] = fix(s['placement']['plate'])
        elif 'placement' in s:
            raise ValueError(f'shot {s.get("name")}: placement must be an object or a path to a JSON file')
        preview = s.get('storyboard_preview')
        if isinstance(preview, dict) and isinstance(preview.get('src'), str):
            preview['src'] = fix(preview['src'])
    if spec.get('audio'):
        spec['audio'] = fix(spec['audio'])
    return spec


def _caption_protection_records(spec, field='caption_protection'):
    """Pin opted-in still annotations before output; no model or source writes."""
    import hashlib
    import io
    import stat
    from PIL import Image
    from .caption_protection import validate as validate_protection
    records = {}
    for i, shot in enumerate(spec['shots']):
        if field not in shot:
            continue
        if shot.get('kind', 'still') != 'still':
            raise ValueError(f'{field} supports still shots only')
        fd = os.open(shot['src'], os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0))
        with os.fdopen(fd, 'rb') as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise ValueError('caption protection source must be a regular file')
            payload = stream.read()
            after = os.fstat(stream.fileno())
        current = os.stat(shot['src'])
        stamp = lambda x: (x.st_dev, x.st_ino, x.st_size, x.st_mtime_ns, x.st_ctime_ns)
        if stamp(before) != stamp(after) or stamp(after) != stamp(current):
            raise ValueError('caption protection source changed during validation')
        with Image.open(io.BytesIO(payload)) as image:
            size = list(image.size)
        record = validate_protection(shot[field], size, hashlib.sha256(payload).hexdigest())
        for region in record['regions']:
            if region['frames'] != 'all' and region['frames'][1] > shot['frames']:
                raise ValueError('caption protection window exceeds shot frames')
        records[i] = record
    return records


def film_starts(spec):
    """Each shot's first frame in the finished film: title frames plus every earlier shot's frames.

    Transitions blend over the incoming shot's own first frames and do not shorten budgets, so they
    do not move these positions.
    """
    at = (spec.get('title') or {}).get('frames', 0) or 0
    starts = []
    for s in spec['shots']:
        starts.append(at)
        frames = s.get('frames')
        at += frames if isinstance(frames, int) and not isinstance(frames, bool) else 0
    return starts


def _talking_poses(shots, starts, track_sha):
    """Which poses each talking shot used: track file, the SHA-256 of the bytes validated (and, in a
    normal cut, checked again when rendered), and the window within it. The file is not re-read here."""
    from .talking import pose_window
    rows = []
    for i, s in enumerate(shots):
        if s.get('kind') != 'talking':
            continue
        window = pose_window(s, starts[i])
        rows.append({'shot': s['name'], 'track': os.path.basename(str(s.get('poses', ''))), 'track_sha256': track_sha.get(i),
                     'alignment': 'film' if 'poses_align' in s else 'start' if 'poses_start' in s else 'exact',
                     'film_start': starts[i], 'window': list(window) if window else [0, s['frames']]})
    return rows


def validate(spec):
    errs = []
    starts = film_starts(spec)
    track_sha = {}   # talking shot index -> SHA-256 of the poses bytes validated
    if spec.get('caption_layout', 'overlay') not in ('overlay', 'gutter'):
        errs.append('caption_layout must be overlay or gutter')
    for i, s in enumerate(spec['shots']):
        if s['kind'] not in ('still', 'clip', 'rig', 'talking'):
            errs.append(f'shot {i}: unknown kind {s["kind"]!r}')
        if not isinstance(s.get('frames'), int) or s['frames'] < 1:
            errs.append(f'shot {i}: frames must be a positive integer')
        if s['kind'] == 'still':
            risk_decision(None, safe=s.get('safe', 'auto'))
        if s['kind'] in ('still', 'clip', 'talking') and not os.path.isfile(s.get('src', '')):
            errs.append(f'shot {i}: missing src {s.get("src")}')
        if s['kind'] == 'talking':
            from .talking import validate_shot
            try:
                track_sha[i] = validate_shot(s, spec.get('fps', 24), starts[i])[0]['sha256']
            except (ValueError, OSError, TypeError, KeyError) as e:
                errs.append(f'shot {i}: {e}')
    try:
        prefix = [None] if (spec.get('title') or {}).get('frames', 0) else []
        budgets = ([spec['title']['frames']] if prefix else []) + [s.get('frames', 0) for s in spec['shots']]
        assemble.validate_transitions(prefix + [s.get('transition') for s in spec['shots']], budgets)
    except (ValueError, TypeError) as e:
        errs.append(str(e))
    if errs:
        raise ValueError('; '.join(errs))
    return track_sha


def _loadavg():
    """1-minute load average (None where unavailable), so timings on a busy machine are not mistaken for tool speed."""
    try:
        return round(os.getloadavg()[0], 2)
    except (AttributeError, OSError):
        return None


def _report_mode(out):
    """The mode a folder's report.json records, or None without a readable one."""
    try:
        with open(os.path.join(out, 'report.json')) as f:
            mode = json.load(f).get('mode')
    except (OSError, ValueError, AttributeError):
        return None
    return mode if isinstance(mode, str) else None


def _font_coverage_unknown(error):
    return {'schema': 1, 'index_base': 0, 'advisory': True, 'status': 'unknown',
            'method': 'util-cmap-formats4-12-v1', 'fonts': [], 'units': [],
            'warnings': [{'code': 'font_coverage_check_failed', 'error_type': type(error).__name__}],
            'scope': 'Cmap mappings only; not shaping, glyph appearance or release-quality proof.'}


def cut(spec_path, out, backend='local', workers=None, res=None, limit=0, font_path=None, smear=True, renderer=None,
        changed=False, draft=False, storyboard=False, camera_hints=False):
    """Cut a film from a shot list and return its report. On a terminal, stderr shows a live progress line."""
    progress.start(prepared=0, rendered=0)
    try:
        return _cut(spec_path, out, backend=backend, workers=workers, res=res, limit=limit, font_path=font_path,
                    smear=smear, renderer=renderer, changed=changed, draft=draft, storyboard=storyboard,
                    camera_hints=camera_hints)
    finally:
        progress.done()


def _settle(future):
    """Cancel owned work, or wait until it is done. Its own error is advisory; an interruption while it is
    still running does not count as finished: keep waiting (the work is bounded) so the caller's primary
    error propagates only once nothing owned is left running."""
    if future.cancel():
        return
    while True:
        try:
            future.result()
            return
        except BaseException:   # noqa: BLE001 - never replace the primary error
            if future.done():
                return


def _review_first(shot_risk):
    """Shots where motion reveals the most fill: look at these first (ranking only, not a verdict).
    Damped shots stay listed by their undamped score: damping shrinks a bad fill, it does not repair it."""
    revealed = [max((r.get('show_through') or {}).get('revealed_pct') or 0.0,
                    (r.get('show_through') or {}).get('undamped_revealed_pct') or 0.0) for r in shot_risk]
    return [{'shot': r.get('shot'), 'revealed_pct': v, 'motion_scale': r.get('motion_scale')}
            for v, r in sorted(zip(revealed, shot_risk), key=lambda t: -t[0])
            if v > 1.0 and r.get('actual_mode') == 'cutout_motion']


def _cut(spec_path, out, backend='local', workers=None, res=None, limit=0, font_path=None, smear=True, renderer=None, changed=False, draft=False,
         storyboard=False, camera_hints=False):
    # None means normal1080/fast2d, or fixed540/fast2d with draft. Explicit conflicts reject.
    if camera_hints and not storyboard:
        raise ValueError('camera hints are a storyboard label only: use them with --storyboard')
    if storyboard and (draft or changed or backend != 'local' or renderer is not None or res not in (None, 540)):
        raise ValueError('storyboard is its own mode: no --draft, --changed, backend, renderer or resolution options')
    if draft and (res not in (None, 540) or renderer not in (None, 'fast2d') or backend != 'local'):
        raise ValueError('draft requires local fast2d at540p')
    from .util import validate_resolution
    res = validate_resolution((540 if draft or storyboard else 1080) if res is None else res)
    renderer = 'storyboard' if storyboard else (renderer or 'fast2d')
    light = draft or storyboard   # lighter encode settings
    if light:
        smear = False
    t0 = time.perf_counter()
    load_start = _loadavg()
    stages = {}
    shot_timings = {}
    out = os.path.abspath(out)
    if storyboard:
        from . import storyboard as storyboard_mod
        storyboard_mod.check_output_folder(out)   # a preview never overwrites another mode's final or report
    elif _report_mode(out) == 'storyboard':
        raise ValueError(f'{out} holds a storyboard; choose another folder for a draft or normal cut')
    parsed_provenance = {}
    spec = load_spec(spec_path, provenance=parsed_provenance)
    protection_records = _caption_protection_records(spec)
    reveal_records = _caption_protection_records(spec, 'reveal_policy')
    if reveal_records:
        from .reveal_policy import validate as validate_reveal
        if storyboard or backend != 'local' or renderer != 'fast2d':
            raise ValueError('reveal_policy requires the local fast2d backend')
        for index, record in reveal_records.items():
            if spec['shots'][index].get('safe', 'auto') is False:
                raise ValueError('reveal_policy conflicts with safe=False')
            spec['shots'][index]['reveal_policy'] = validate_reveal(record, record['source_size'], record['source_sha256'])
    parts_dir = os.path.join(out, 'storyboard-clips' if storyboard else 'clips')
    if not storyboard:
        os.makedirs(parts_dir, exist_ok=True)   # opted-in annotation checks precede output writes
    report_provenance = None
    try:
        from . import provenance as report_provenance
        provenance_state = report_provenance.begin(parsed_provenance.pop('spec_bytes'), out)
    except Exception as error:
        report_provenance = None
        provenance_state = {'schema': 1, 'status': 'unknown', 'error_type': type(error).__name__}
    fps = spec.get('fps', 24)
    shots = spec['shots'][:limit] if limit else spec['shots']
    spec['shots'] = shots
    track_sha = validate(spec) or {}
    starts = film_starts(spec)

    rig_previews = {}
    rig_parts_real = None
    if storyboard:
        bad = storyboard_mod.unsupported(shots)
        if bad:   # before any output, and before any model path could be reached
            raise ValueError('storyboard supports stills, clips and static talking/rig previews; unsupported: ' +
                             ', '.join(f'{n} ({k})' for n, k in bad))
        if any(s.get('kind') == 'rig' for s in shots):
            rig_parts_real = os.path.join(os.path.realpath(out), storyboard_mod.CLIP_DIR)
            if os.path.realpath(parts_dir) != rig_parts_real:
                raise ValueError('rig storyboard parts directory must not redirect outside its output path')
        from . import storyboard_rigs
        rig_previews = storyboard_rigs.prepare(shots, fps, res, output_dir=out,
            extra_sources=(spec_path, spec.get('audio'), font_path, os.environ.get('STILLSTAGE_FONT')))
        spec['caption_layout'] = 'gutter'   # captions beside the picture, never over it
        if camera_hints:
            from .presets import PRESETS
            unknown = [f'{x["name"]} ({x["preset"]!r})' for x in shots
                       if x.get('kind', 'still') == 'still' and x.get('preset') is not None and x['preset'] not in PRESETS]
            if unknown:
                raise ValueError('unknown camera preset: ' + ', '.join(unknown))
            # snapshot the label fonts first, before they are measured for layout or drawn; the final
            # report re-checks them, so a font that changes after this point is reported as changed
            try:
                from . import font_report
                hint_rows = font_report.FontCoverage(
                    None, [], font_path,
                    extra_units=[({'kind': 'camera_hint', 'index': i}, storyboard_mod.camera_hint(x))
                                 for i, x in enumerate(shots) if storyboard_mod.camera_hint(x)]).units
            except Exception as error:   # advisory only: never stops the storyboard
                hint_rows, hint_error = None, error
            labels = [storyboard_mod.camera_hint(x) for x in shots if storyboard_mod.camera_hint(x)]
            hint_layout = storyboard_mod.hint_layout(labels, res, font_path) if labels else None   # before output
        os.makedirs(parts_dir, exist_ok=True)
        be = storyboard_mod.StoryboardBackend(workers=workers, camera_hints=camera_hints, font_path=font_path,
                                               hint_layout=hint_layout if camera_hints else None)
    else:
        be = backends.load(backend, workers=workers, renderer=renderer)
    if draft:
        be.draft = True
    progress.total('rendered', sum(1 for s in shots if s.get('kind', 'still') == 'still'))
    progress.stage('preparing and rendering stills')
    stage_start = time.perf_counter()
    if changed:
        if not isinstance(be, backends.LocalBackend):
            raise ValueError('--changed currently requires the local backend')
        be.changed = True
    imported_cache = None
    if changed and any(s.get('kind') == 'clip' for s in shots):
        from .clip_cache import ImportedClipCache
        imported_cache = ImportedClipCache()
    def render_other(i, s):
        o = os.path.join(parts_dir, f'{i:03d}-{s["name"]}.mp4')
        item_start = time.perf_counter()
        cache_hit = None
        if s['kind'] == 'clip' and storyboard:
            path = storyboard_mod.render_clip(s, o, fps, res)   # whole source, never cropped
        elif s['kind'] == 'talking' and storyboard:
            path = be.render_one(s, o, fps, res)   # its still, whole, for its frames: no mouth motion
        elif s['kind'] == 'clip':
            if imported_cache is None:
                path = clips.render_clip(s, o, fps, res)
            else:
                path, cache_hit = imported_cache.render(s, o, fps, res)
        elif s['kind'] == 'talking':
            from .talking import render_shot
            # render_shot never overwrites, so a rebuild renders inside a private directory of this
            # cut's own parts folder and then replaces its earlier part there, and nowhere else.
            import tempfile
            parts_real = os.path.realpath(parts_dir)
            if os.path.dirname(os.path.realpath(o)) != parts_real or os.path.basename(o) in ('', '.', '..'):
                raise ValueError(f'talking shot name {s["name"]!r} would write outside {parts_dir}')
            private = tempfile.mkdtemp(prefix=f'.{i:03d}-talking-', dir=parts_dir)   # mode 0700, ours alone
            staged = os.path.join(private, 'talking.mp4')                           # absent until rendered
            try:
                render_shot(s, staged, fps=fps, res=res, film_start=starts[i], expect_sha256=track_sha.get(i))
                os.replace(staged, o)
            except FileExistsError:
                raise   # render_shot refused a file it did not make: leave it, and its folder, alone
            except BaseException:
                if os.path.lexists(staged):
                    os.unlink(staged)   # a partial file render_shot itself created
                os.rmdir(private)
                raise
            else:
                os.rmdir(private)
            path = o
        elif s['kind'] == 'rig' and storyboard:
            if os.path.realpath(parts_dir) != rig_parts_real:
                raise ValueError('rig storyboard parts directory changed')
            import tempfile
            with tempfile.TemporaryDirectory(prefix='.rig-', dir=parts_dir) as work:
                stage = os.path.join(work, 'stage.png')
                with open(stage, 'xb') as image:
                    image.write(rig_previews[i]['png'])
                staged = os.path.join(work, 'preview.mp4')
                be.render_one(dict(s, src=stage), staged, fps, res)
                if os.path.realpath(parts_dir) != rig_parts_real:
                    raise ValueError('rig storyboard parts directory changed')
                os.replace(staged, o)
            path = o
        elif s['kind'] == 'rig':
            try:
                from . import rig
            except ImportError as e:
                raise RuntimeError('rig shots need the stillstage.rig module') from e
            path = rig.render_shot(s, o, fps=fps, res=res)
        else:
            raise RuntimeError(f'unknown shot kind {s["kind"]!r}')
        return path, time.perf_counter() - item_start, cache_hit

    # Imported clips, talking and rig shots render alongside the still backend instead of after it.
    from concurrent.futures import ThreadPoolExecutor
    # Only the local backend is known to leave non-still shots to us; others render them after, as before.
    overlap = type(be) is backends.LocalBackend or getattr(be, 'renderer', None) == 'storyboard'
    others = [(i, s) for i, s in enumerate(shots) if s.get('kind', 'still') != 'still']
    # The post-render smear scan of each still starts as soon as its clip is rendered (same scan, same rows);
    # smearscan below reuses those rows for the same clip and scans only the rest.
    prescans, prescan_pool = {}, (ThreadPoolExecutor(max_workers=2) if smear else None)
    def prescan(i, clip):
        try:
            if clip and shots[i].get('kind', 'still') == 'still':
                prescans[i] = prescan_pool.submit(qa.smear_row_bound, i, shots[i], clip,
                                                  os.path.join(out, 'smear-before-safe'))
        except Exception:   # noqa: BLE001 - optional: the shot is scanned after rendering instead
            pass
    if smear:
        be.rendered_callback = prescan
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {i: pool.submit(render_other, i, s) for i, s in others} if overlap else {}
        try:
            paths = be.render_stills(shots, out, fps, res)
        except BaseException:
            for future in pending.values():
                future.cancel()
            if prescan_pool is not None:
                prescan_pool.shutdown(cancel_futures=True)
            raise
        finally:
            if smear:
                del be.rendered_callback
        if not overlap:
            pending = {i: pool.submit(render_other, i, s) for i, s in others if not paths[i]}
        stages['still_backend_wall_s'] = time.perf_counter() - stage_start
        stages['prep_wall_s'] = getattr(be, 'prep_wall_s', None)
        stage_start = time.perf_counter()
        for i, future in pending.items():
            if paths[i]:
                future.cancel()
                continue
            paths[i], took, cache_hit = future.result()
            shot_timings[i] = {'clip_or_rig_s': took}
            if cache_hit is not None:
                shot_timings[i]['clip_cache_hit'] = cache_hit
    if imported_cache is not None:
        imported_cache.finish()
    for i, s in enumerate(shots):
        if not paths[i]:
            raise RuntimeError(f'backend returned no clip for still shot {s["name"]}')
    stages['clips_wall_s'] = time.perf_counter() - stage_start   # waiting after the stills; renders overlap them
    stage_start = time.perf_counter()
    initial_scan, final_scan, fallback_attempts = None, None, []
    if smear:
        prescan_pool.shutdown(wait=True)
        ready = {}
        for i, future in prescans.items():
            try:
                bound = future.result()
            except Exception:   # noqa: BLE001 - a failed early scan is simply run again below
                bound = None
            if bound is not None:
                ready[i] = bound
        import inspect
        early = {'precomputed': ready} if ready and 'precomputed' in inspect.signature(qa.smearscan).parameters else {}
        initial_scan = qa.smearscan(shots, paths, os.path.join(out, 'smear-before-safe'), **early)
        flagged = set(initial_scan['flagged'])
        for i, shot in enumerate(shots):
            risk = getattr(be, 'risks', {}).get(i, {})
            if (shot.get('kind', 'still') == 'still' and shot['name'] in flagged
                    and shot.get('safe', 'auto') is not False and not risk.get('fallback')):
                if hasattr(be, 'rerender_safe'):
                    paths[i] = be.rerender_safe(i, shots, out, fps, res)
                    fallback_attempts.append(i)
        if fallback_attempts:
            selected = [p if i in fallback_attempts else None for i, p in enumerate(paths)]
            changed_scan = qa.smearscan(shots, selected, os.path.join(out, 'smear-after-safe'))
            by_name = {r['shot']: r for r in changed_scan['shots']}
            if hasattr(be, 'confirm_safe'):
                for i in fallback_attempts:
                    row = by_name.get(shots[i]['name'])
                    be.confirm_safe(i, shots, out, fps, res, bool(row and row.get('flag') is False))
            rows = [by_name.get(r['shot'], r) for r in initial_scan['shots']]
            final_scan = {'threshold_pct': initial_scan['threshold_pct'], 'shots': rows,
                          'flagged': [r['shot'] for r in rows if r['flag']]}
        else:
            final_scan = initial_scan
    stages['smear_qa_and_safe_retry_s'] = time.perf_counter() - stage_start
    t_render = time.perf_counter() - t0
    stage_start = time.perf_counter()
    if protection_records:
        protection_records = _caption_protection_records(spec)  # reject source drift before placement
    if reveal_records:
        _caption_protection_records(spec, 'reveal_policy')  # reject policy-source drift after rendering
    contexts, cursor = [], (spec.get('title') or {}).get('frames', 0)
    for i, shot in enumerate(shots):
        contexts.append({'name': shot['name'], 'out_start': cursor,
                         'out_end': cursor + shot['frames'],
                         'plan': getattr(be, 'contexts', {}).get(i)})
        if i in protection_records:
            contexts[-1]['caption_protection'] = protection_records[i]
            contexts[-1]['transition'] = shot.get('transition')
            mode = (getattr(be, 'risks', {}).get(i) or {}).get('actual_mode', 'unknown')
            contexts[-1]['actual_mode'] = mode
            if isinstance(contexts[-1]['plan'], dict):
                contexts[-1]['plan'] = dict(contexts[-1]['plan'], _caption_actual_mode=mode)
            if any(isinstance(r['owner'], dict) for r in protection_records[i]['regions']):
                from .caption_bindings import prepared_identity
                plan = contexts[-1]['plan']
                if isinstance(plan, dict):
                    contexts[-1]['plan'] = dict(plan, _caption_prepared_identity=prepared_identity(protection_records[i], plan))
                    contexts[-1]['_caption_bound_prepared'] = True
        cursor += shot['frames']
    visible_caption_indices = [i for i, c in enumerate(spec.get('captions', []))
                               if c['start'] < cursor and c['end'] > c['start']]
    visible_captions = [dict(c, end=min(c['end'], cursor)) for c in spec.get('captions', [])
                        if c['start'] < cursor and c['end'] > c['start']]
    # Per-cue gutters shrink whole shots. Action geometry for that final viewport
    # is deliberately unknown rather than qualified against the pre-gutter plan.
    for ctx in contexts:
        if ctx.get('caption_protection') is not None and any(
                c.get('gutter') is True and max(c['start'], ctx['out_start']) < min(c['end'], ctx['out_end'])
                for c in visible_captions):
            ctx['viewport'] = 'per_cue_gutter_unverified'
    coverage_started = time.perf_counter()
    try:
        from . import font_report
        if camera_hints and hint_rows is None:
            raise hint_error
        font_check = font_report.FontCoverage(spec.get('title'), visible_captions, font_path,
                                              caption_indices=visible_caption_indices,
                                              **({'snapshot_rows': hint_rows} if camera_hints and hint_rows else {}))
        font_coverage = None
    except Exception as error:
        font_check, font_coverage = None, _font_coverage_unknown(error)
    coverage_prepare_s = time.perf_counter() - coverage_started
    caption_mode = spec.get('caption_layout', 'overlay')
    if caption_mode == 'gutter':
        captions = [dict(c, caption_pos='bottom') for c in visible_captions]
        caption_report = assemble.gutter_geometry(captions, res, font_path)
    else:
        captions, caption_report = layout_captions(visible_captions, contexts, res, font_path)
    # Recheck the exact prepared evidence used for placement, without mutating
    # backend plans or injecting annotation metadata into render cache identities.
    for ctx in contexts:
        plan = ctx.get('plan')
        if ctx.get('_caption_bound_prepared') is True:
            from .caption_bindings import prepared_identity
            if prepared_identity(ctx['caption_protection'], plan) != plan['_caption_prepared_identity']:
                raise RuntimeError('prepared caption inputs changed during layout')
    gutter_windows = []
    if caption_mode == 'overlay':
        for k, c in enumerate(captions):
            if c.get('gutter') is True:   # a reviewer's per-cue choice: the gutter over the whole shots it spans
                spans = [i for i, ctx in enumerate(contexts)
                         if max(c['start'], ctx['out_start']) < min(c['end'], ctx['out_end'])]
                if spans:
                    captions[k] = dict(c, caption_pos='bottom')
                    gutter_windows.append((min(contexts[i]['out_start'] for i in spans),
                                           max(contexts[i]['out_end'] for i in spans)))
                    caption_report[k].update(gutter=True, position='bottom', status='gutter')
                else:   # over the title only: no shot to shrink, so draw it as a normal overlay caption
                    captions[k] = {key: v for key, v in c.items() if key != 'gutter'}
                    caption_report[k]['gutter'] = False
    stages['caption_layout_s'] = time.perf_counter() - stage_start - coverage_prepare_s
    progress.stage('joining and encoding')
    parts = []
    tf = spec['title']['frames'] if spec.get('title') else 0
    stage_start = time.perf_counter()
    if tf:
        parts.append(assemble.title_card(spec['title']['text'], tf,
                                         os.path.join(parts_dir if storyboard else out, 'title.png'),
                                         os.path.join(parts_dir, 'title.mp4'), fps, res, font_path))
    stages['title_s'] = time.perf_counter() - stage_start
    parts += paths
    total = tf + sum(s['frames'] for s in shots)
    # The review sheet reads only shot risk, the review-first ranking and the smear flags, all final by now:
    # build it while the join encodes instead of after it.
    # One risk snapshot serves both the sheet and the report; the sheet thread works on its own copies.
    import copy
    risk_snapshot = be.risk_report() if hasattr(be, 'risk_report') else []
    sheet_inputs = copy.deepcopy({'shot_risk': risk_snapshot, 'review_first': _review_first(risk_snapshot),
                                  **({'smear_flagged': final_scan['flagged']} if smear else {})})
    sheet_shots, sheet_paths = copy.deepcopy(shots), list(paths)
    sheet_contexts = dict(getattr(be, 'contexts', {}) or {})
    def build_sheet():
        started = time.perf_counter()
        try:
            sheet_path = os.path.join(out, 'review-first.jpg')
            if changed:
                from .review_cache import cached_review_sheet
                return cached_review_sheet(sheet_inputs, sheet_shots, sheet_paths, sheet_contexts, sheet_path)
            from .review import review_sheet
            return review_sheet(sheet_inputs, sheet_shots, sheet_paths, sheet_contexts, sheet_path), None
        finally:
            stages['review_sheet_build_s'] = time.perf_counter() - started   # its own time, overlapping the join
    sheet_pool = ThreadPoolExecutor(max_workers=1)
    sheet_future = sheet_pool.submit(build_sheet)
    try:
        sheet_pool.shutdown(wait=False)   # inside the guard: if even this fails, the sheet is settled first
        stage_start = time.perf_counter()
        transitions = ([None] if tf else []) + [s.get('transition') for s in shots]
        join_options = {'transitions': transitions} if any(transitions) else {}
        if light:
            join_options['encode_preset'] = 'ultrafast'
        finish_options = dict(({'encode_preset': 'ultrafast', 'crf': assemble.DRAFT_FINISH_CRF} if light else {}),
                              **({'caption_layout': 'gutter'} if caption_mode == 'gutter' else {}),
                              **({'gutter_windows': gutter_windows} if gutter_windows else {}))
        # No intermediate raw.mp4: joined frames go straight into the finishing encoder (one encode).
        final = os.path.join(out, 'first-cut.mp4')
        cmd = assemble.finish_command(['-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{res * 16 // 9}x{res}',
                                       '-r', str(fps), '-i', '-'], final, total, captions,
                                      os.path.join(out, 'captions'), fps, res, spec.get('audio'), font_path,
                                      **finish_options)
        # With audio, finish trims to the film length (-t); never write frames past it into the pipe.
        assemble.join_exact(parts, None, fps, res, encoder_cmd=cmd,
                            **dict(join_options, **({'max_frames': total} if spec.get('audio') else {})))
        stages['join_s'] = time.perf_counter() - stage_start
        stages['finish_s'] = 0.0   # fused into join_s
        progress.stage('checking')
        stage_start = time.perf_counter()
        elapsed = time.perf_counter() - t0
        expected = spec.get('expected_frames') if (spec.get('expected_frames') and not limit) else total
        from . import shared_review
        checked = shared_review.check_final(final, captions, total, expected, res=res)
        clock_result, edge_result = checked['clock'], checked['edges']
        final_decode, shared_samples = checked['diagnostics'], checked['samples']
        if checked['shared_decode_s'] is not None:
            stages['shared_final_decode_s'] = checked['shared_decode_s']
        report = {
            'workers': getattr(be, 'workers', None), 'infer_concurrency': backends.INFER_CONCURRENCY if type(be) is backends.LocalBackend else None,
            'single_encode': True, 'draft_accel': (os.environ.get('STILLSTAGE_DRAFT_ACCEL', '').strip().lower() or None) if draft else None,
            'inference_provider_priority': getattr(be, 'inference_provider_priority', None),
            'inference_spinning': getattr(be, 'inference_spinning', None),
            'mode': 'storyboard' if storyboard else ('draft' if draft else 'normal'),
            **({'storyboard': {'models': 'none', 'framing': 'whole source over its own blur', 'captions': 'gutter',
                               'shows': 'order, timing and captions only', 'release_ready': False}} if storyboard else {}),
            'draft_profile': {'enabled': draft, 'resolution': res, 'renderer': renderer, 'encode_preset': 'ultrafast' if draft else None, 'warp_interpolation': ('linear' if draft else 'cubic') if renderer == 'fast2d' else None, 'post_render_smear': 'skipped' if not smear else 'enabled', 'release_ready': False},
            'out': final, 'shots': len(shots), 'frames': total, 'film_seconds': round(total / fps, 3),
            'render_s': round(t_render, 1), 'total_s': round(elapsed, 1),
            'machine': {'cpus': os.cpu_count(), 'load_avg_1m_start': load_start, 'load_avg_1m_end': _loadavg()},
            'minutes_per_film_minute': round(elapsed / max(1e-9, total / fps), 2),
            **clock_result, **edge_result, 'final_decode': final_decode,
        }
        stages['final_qa_s'] = time.perf_counter() - stage_start
        report['stage_timings'] = stages
        backend_timings = {r['index']: r for r in be.timing_report()} if hasattr(be, 'timing_report') else {}
        if changed:
            report['changed'] = {'reused': [i for i in range(len(shots)) if backend_timings.get(i, {}).get('render_cache_hit') or shot_timings.get(i, {}).get('clip_cache_hit') is True],
                                 'rendered': [i for i in range(len(shots)) if backend_timings.get(i, {}).get('render_cache_hit') is False or shot_timings.get(i, {}).get('clip_cache_hit') is False]}
        report['shot_timings'] = [{'index': i, 'shot': shot['name'], **backend_timings.get(i, {}),
                                  **shot_timings.get(i, {})} for i, shot in enumerate(shots)]
        if smear:
            for row in report['shot_timings']:
                row['smear_qa_s'] = sum(r.get('qa_s', 0.0) for r in initial_scan['shots'] if r['shot'] == row['shot'])
                if row['index'] in fallback_attempts:
                    row['smear_qa_s'] += sum(r.get('qa_s', 0.0) for r in changed_scan['shots'] if r['shot'] == row['shot'])
        if smear:
            report['smear_flagged'] = final_scan['flagged']
            report['smear_before_safe'] = initial_scan
            report['safe_smear_retries'] = [shots[i]['name'] for i in fallback_attempts]
        report['caption_layout'] = caption_report
        report['talking_poses'] = _talking_poses(shots, starts, track_sha)
        if storyboard:
            report['camera_hints'] = None if not camera_hints else {
                'framing_evaluated': False,
                'shots': [{'shot': x['name'], 'kind': x.get('kind', 'still'), 'label': storyboard_mod.camera_hint(x),
                           'requested_preset': x.get('preset'), 'source': 'explicit' if x.get('preset') is not None else 'auto'}
                          for x in shots if storyboard_mod.camera_hint(x)]}
        if rig_previews:
            report['storyboard_rigs'] = storyboard_rigs.report(rig_previews, shots)
        report['shot_risk'] = risk_snapshot
        report['review_first'] = _review_first(report['shot_risk'])
        report['safe_backend_supported'] = hasattr(be, 'rerender_safe')
        stage_start = time.perf_counter()
        try:
            if shared_samples is not None:
                report['caption_sheet'] = shared_review._write_caption_sheet(
                    shared_samples['caption_cues'], shared_samples['caption_mids'],
                    shared_samples['caption_tiles'], os.path.join(out, 'captions.jpg'))
            else:
                from .review import caption_sheet
                report['caption_sheet'] = caption_sheet(final, captions, os.path.join(out, 'captions.jpg'))
        except Exception as exc:   # noqa: BLE001 - a missing sheet must never fail a finished cut
            report['caption_sheet'] = None
            report['caption_sheet_error'] = f'{type(exc).__name__}: {exc}'
        shared_samples = None  # release small sample tiles after advisory sheet assembly
        stages['caption_sheet_s'] = time.perf_counter() - stage_start
        stage_start = time.perf_counter()
        mattings = set()
        for d in getattr(be, 'layer_dirs', None) or []:
            try:
                with open(os.path.join(d, 'scene.json')) as f:
                    m = json.load(f).get('matting')
            except (OSError, TypeError, ValueError):
                continue
            if m:
                mattings.add(json.dumps(m, sort_keys=True))
        report['matting_cache'] = alpha_cache.summary(os.environ.get('STILLSTAGE_ALPHA_CACHE_DIR') or os.path.join(out, 'matting'))
        report['matting'] = [json.loads(m) for m in sorted(mattings)]
        try:
            report['provenance'] = report_provenance.finish(provenance_state) if report_provenance is not None else provenance_state
        except Exception as error:
            report['provenance'] = {'schema': 1, 'status': 'unknown', 'error_type': type(error).__name__}
        stages['matting_metadata_s'] = time.perf_counter() - stage_start
    except BaseException:
        # The cut failed after the sheet started: cancel it, or wait until it has really finished, so
        # nothing is still writing into the output folder once the primary error propagates.
        _settle(sheet_future)
        raise
    stage_start = time.perf_counter()
    try:
        sheet, sheet_cache = sheet_future.result()
        report['review_sheet'] = sheet
        if changed:
            report['review_sheet_cache'] = sheet_cache
    except Exception as exc:   # noqa: BLE001 - a missing sheet must never fail a finished cut
        report['review_sheet'] = None
        report['review_sheet_error'] = f'{type(exc).__name__}: {exc}'
    stages['review_sheet_s'] = time.perf_counter() - stage_start
    coverage_started = time.perf_counter()
    try:
        report['font_coverage'] = font_check.finish() if font_check is not None else font_coverage
    except Exception as error:
        report['font_coverage'] = _font_coverage_unknown(error)
    stages['font_coverage_s'] = coverage_prepare_s + time.perf_counter() - coverage_started
    report['total_s'] = round(time.perf_counter() - t0, 3)
    report['minutes_per_film_minute'] = round(report['total_s'] / max(1e-9, total / fps), 2)
    report['machine']['load_avg_1m_end'] = _loadavg()
    report['timing_scope'] = {
        'total_s': 'cut processing through caption/review sheets and matting metadata; excludes final report JSON serialization/write',
        'external': 'CLI/import/setup and interpreter shutdown are outside this timer',
        'stages': 'review_sheet_build_s overlaps join_s (the sheet is built while the join encodes); review_sheet_s is only the wait for it after the final checks; shared_final_decode_s is nested within final_qa_s and includes caption sampling or qualified recovery/fresh clock; late caption_sheet_s is JPEG assembly/write only in shared mode',
    }
    with open(os.path.join(out, 'report.json'), 'w') as f:
        json.dump(report, f, indent=1)
    return report
