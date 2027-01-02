"""Local still rendering and the optional render-farm interface."""
import hashlib
import importlib
import json
import math
import os
import threading
import types
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from . import motion, prep, progress, risk, presets, qa
from .risk import risk_decision, stage_original_scene
from .util import sha16


def _finite(value, low, high):
    return (isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
            and low <= value <= high)


def _read_gate_memo(path, frames):
    """A kept gate outcome, or None unless it is exactly something the live gate can produce.

    Only the final measurement and motion scale are kept. Whether it forced camera-only is derived from the
    measurement, and the decision is always rebuilt by the live code."""
    try:
        with open(path) as fh:
            memo = json.load(fh)
    except Exception:   # noqa: BLE001 - unreadable: recompute
        return None
    if not isinstance(memo, dict) or set(memo) != {'through', 'motion_scale'}:
        return None
    scale, through = memo['motion_scale'], memo['through']
    if not (_finite(scale, 0, 1) and (scale == 1.0 or scale in qa.MOTION_SCALES)):
        return None
    if not isinstance(through, dict):   # a successful measurement is always a dict
        return None
    damped = scale != 1.0
    required = {'through_pct', 'revealed_pct', 'frame'} | ({'undamped_revealed_pct'} if damped else set())
    if set(through) != required:
        return None
    if not all(_finite(through[k], 0, 100) for k in required - {'frame'}):
        return None
    frame = through['frame']
    if not (isinstance(frame, int) and not isinstance(frame, bool) and 0 <= frame < frames):
        return None
    gated = through['through_pct'] > qa.SHOW_THROUGH_PCT
    if damped:
        # Damping only starts when the undamped move revealed too much, and stops at the first scale that
        # gates, reveals little enough, or is the last one.
        if through['undamped_revealed_pct'] <= qa.REVEALED_PCT:
            return None
        if not gated and through['revealed_pct'] > qa.REVEALED_PCT and scale != qa.MOTION_SCALES[-1]:
            return None
    elif not gated and through['revealed_pct'] > qa.REVEALED_PCT:
        return None   # an undamped, ungated result this revealing would have been damped
    return {'through': through, 'motion_scale': scale, 'gated': gated}


def _write_gate_memo(path, memo):
    """Best effort: a memo that cannot be written only costs a recomputation next time."""
    temporary = path + '.tmp-' + uuid.uuid4().hex
    try:
        with open(temporary, 'w') as fh:
            json.dump(memo, fh, allow_nan=False)
        os.replace(temporary, path)
        return None
    except Exception as exc:   # noqa: BLE001 - optional cache write
        try:
            os.remove(temporary)
        except OSError:
            pass
        return f'{type(exc).__name__}: {exc}'


from .util import package_code_identity as _package_code_identity, pixel_library_versions as _pixel_library_versions


def sha16_str(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def _apply_reveal_policy(decision, policy, scale, measure):
    """Opt-in orchestration only. Every candidate is measured, never extrapolated."""
    result = dict(decision)
    report = {'status':'not_evaluated_original_fallback', 'original_scale':scale, 'attempts':[],
              'threshold':policy['max_critical_revealed_pct'], 'on_exceeded':policy['on_exceeded'],
              'critical_through_limit_pct':0.0,
              'motion_reduced':False, 'action_equivalent':False, 'selected_scale':None if decision['fallback'] else scale,
              'action_not_performed_as_requested':False}
    if decision['fallback']:
        return result, scale, report
    candidates = [scale] + ([x for x in qa.MOTION_SCALES if x < scale] if policy['on_exceeded']=='safe_original' else [])
    for candidate in candidates:
        try:
            observation = measure(candidate)
            if not isinstance(observation,dict):raise ValueError('measurement must be a record')
            json.dumps(observation,allow_nan=False)
        except Exception as error:
            observation = {'reveal_status':'unknown','error_type':type(error).__name__}
        report['attempts'].append({'scale':candidate,'measurement':observation})
        through = observation.get('trajectory_through_pct')
        if _finite(through,0,100) and through > qa.SHOW_THROUGH_PCT:
            result['fallback']=True;result['reasons']=list(result.get('reasons',[]))+['show_through']
            report['status']='original_through_gate';break
        metric = observation.get('critical_revealed_pct')
        critical_through = observation.get('critical_through_pct')
        known = (_finite(through,0,100) and _finite(metric,0,100) and
                 _finite(critical_through,0,100) and observation.get('reveal_status') in ('clear','exceeded'))
        if known and observation['reveal_status']=='clear' and critical_through == 0 and metric <= policy['max_critical_revealed_pct']:
            scale=candidate;report['status']='satisfied';break
        report['status']='exceeded' if known else 'unknown'
        if policy['on_exceeded']=='report':break
    if report['status'] in ('exceeded','unknown') and policy['on_exceeded']=='safe_original':
        result['fallback']=True;result['reasons']=list(result.get('reasons',[]))+['protected_reveal_'+report['status']]
    report['selected_scale']=None if result['fallback'] else scale
    report['motion_reduced']=bool(result['fallback'] or scale != report['original_scale'])
    report['action_not_performed_as_requested']=report['motion_reduced']
    return result, scale, report


DEFAULT_WORKERS = min(6, os.cpu_count() or 1)   # prep threads share one model set, so 6 fit in ~6 GB


# Model runs allowed at once across prep threads; fill, framing and PNG work still use every worker.
# Each concurrent onnxruntime run holds its own working buffers, so this bounds peak memory.
# Default 2: a full 81-shot test film at 6 workers kept the same output with about 2 GB lower peak memory. 0 = no limit.
_infer_env = os.environ.get('STILLSTAGE_INFER_CONCURRENCY', '').strip()
INFER_CONCURRENCY = (int(_infer_env) if _infer_env else 2) or None


def _providers(sessions):
    """Highest-priority onnxruntime provider registered for each cutout session (nodes a provider cannot take
    still run on CPU), for the report. Not proof of where every node executed."""
    out = []
    for sess in (sessions if isinstance(sessions, list) else [sessions]):
        try:
            out.append(sess.inner_session.get_providers()[0])
        except Exception:
            out.append(None)
    return out


def _limit_inference(sessions, limit):
    """Guard each session's predict with one shared semaphore (same objects and identity; None = no limit)."""
    if not limit:
        return sessions
    gate = threading.Semaphore(limit)
    for sess in (sessions if isinstance(sessions, list) else [sessions]):
        predict = getattr(sess, 'predict', None)
        if callable(predict):
            def guarded(*a, _predict=predict, **kw):
                with gate:
                    return _predict(*a, **kw)
            sess.predict = guarded
    return sessions


class LocalBackend:
    def __init__(self, workers=DEFAULT_WORKERS, cutout_model='isnet-general-use,u2net', blender=None, renderer='fast2d'):
        self.workers, self.model, self.blender, self.renderer = workers, cutout_model, blender, renderer
        self.contexts, self.risks, self.layer_dirs = {}, {}, []
        self.changed = False
        self._stage_lock = threading.Lock()
        self.timings = {}
        self._timing_lock = threading.Lock()

    def prepare_all(self, shots, out_dir):
        """Prepare each unique group once, retaining shot-indexed layer paths.

        During render_stills, the same bounded workers render each ready group's
        shots. prep_wall_s measures start through final group readiness, including
        earlier rendering that delayed a worker. It overlaps backend wall and
        must not be added to it. Per-shot prep_s excludes rendering.
        """
        started = time.perf_counter()
        dirs = [None] * len(shots)
        groups = {}
        provenance = prep.layer_provenance(self.model)   # once per run; library/weight changes re-prepare
        accel = (os.environ.get('STILLSTAGE_DRAFT_ACCEL', '').strip().lower() or None) if getattr(self, 'draft', False) else None
        if accel:
            # Accelerated layers are never reused, and never share a key with CPU layers: which provider really
            # ran is only known after the sessions load, and a CPU fallback can precede a later CoreML success.
            provenance = dict(provenance, accel_request=accel, accel_run=os.urandom(8).hex())
        for i, shot in enumerate(shots):
            if shot.get('kind', 'still') != 'still':
                continue
            risk_decision(None, safe=shot.get('safe', 'auto'))
            fill = prep.DRAFT_FILL_SCALE if getattr(self, 'draft', False) else prep.FILL_SCALE
            key = sha16_str({'overrides': shot.get('overrides'), 'model': self.model, 'fill_scale': fill,
                             'prep': sha16(prep.__file__), 'risk_api': 1, 'inference': provenance,
                             'mask_content': {k: sha16(os.path.join(os.path.dirname(os.path.abspath(shot['src'])), v))
                                              for k, v in (shot.get('overrides') or {}).items()
                                              if k in prep.MASK_KEYS and v is not None}})
            directory = os.path.join(out_dir, 'layers', sha16(shot['src']) + '-' + key)
            dirs[i] = directory
            groups.setdefault(directory, []).append(i)
        # A group whose every shot is explicitly safe is only ever shown camera-only from the original pixels, so
        # its plate is not painted. It gets its own directory, so it never shares layers with a painted group;
        # a group with any auto or unsafe shot keeps the normal fill.
        unpainted = set()
        for directory in list(groups):
            if all(shots[i].get('safe') is True for i in groups[directory]):
                original = directory + '-original'
                groups[original] = groups.pop(directory)
                for i in groups[original]:
                    dirs[i] = original
                unpainted.add(original)
        # One model set shared by every prep thread: onnxruntime run() is thread-safe, and one copy of the
        # graphs instead of one per worker saves the loads and the memory.
        sessions = types.SimpleNamespace()
        sessions_lock = threading.Lock()
        ready = getattr(self, '_prepared_callback', None)
        stopped = threading.Event()
        prepared_at = []
        self.layer_dirs = dirs
        progress.total('prepared', len(groups))
        def prepare_group_inner(item):
            directory, indexes = item
            t0 = time.perf_counter()
            cached = os.path.isfile(os.path.join(directory, 'scene.json'))
            if not cached:
                with sessions_lock:
                    if not hasattr(sessions, 'value'):
                        sessions.value = _limit_inference(prep._session(self.model, accel=accel) if accel else
                                                          prep._session(self.model), INFER_CONCURRENCY)
                        self.inference_provider_priority = _providers(sessions.value)
                        self.inference_spinning = prep.spin_settings(sessions.value)
                shot = shots[indexes[0]]
                fill = prep.DRAFT_FILL_SCALE if getattr(self, 'draft', False) else prep.FILL_SCALE
                prep.prepare(shot['src'], directory, sessions.value, shot.get('overrides'), overwrite=True,
                             alpha_cache_dir=(os.environ.get('STILLSTAGE_ALPHA_CACHE_DIR') or
                                              os.path.join(out_dir, 'matting')),
                             png_level=1, **({} if fill == prep.FILL_SCALE else {'fill_scale': fill}),
                             **({'paint': False} if directory in unpainted else {}))
            elapsed = time.perf_counter() - t0
            with self._timing_lock:
                for index in indexes:
                    self.timings.setdefault(index, {}).update({
                        'prep_s': elapsed if index == indexes[0] else 0.0,
                        'prep_cache_hit': cached, 'prep_shared_with': indexes[0] if index != indexes[0] else None})
                prepared_at.append(time.perf_counter())
            progress.tick('prepared')
            if ready is not None:
                for index in indexes:
                    if stopped.is_set():
                        break
                    ready(index, directory)
        def prepare_group(item):
            if stopped.is_set():
                return
            try:
                prepare_group_inner(item)
            except BaseException:
                stopped.set()
                raise
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            futures = [executor.submit(prepare_group, item) for item in groups.items()]
            try:
                for future in as_completed(futures):
                    future.result()
            except BaseException:
                stopped.set()
                for future in futures:
                    future.cancel()
                raise
        # Readiness span can overlap rendering; never add it to backend wall.
        self.prep_wall_s = max(prepared_at, default=time.perf_counter()) - started
        self.layer_dirs = dirs
        return dirs

    def _gate_key(self, probe, scene, directory, shot, smear):
        source = scene.get('source') or shot['src']
        return sha16_str({'gate': 3, 'plan': probe, 'scene': sha16(os.path.join(directory, 'scene.json')),
                          'plate': sha16(probe['plate']), 'source': sha16(source),
                          'actors': {a['png']: sha16(a['png']) for a in scene.get('actors', [])},
                          'safe': shot.get('safe', 'auto'), 'smear': bool(smear),
                          'code': _package_code_identity(), 'libraries': _pixel_library_versions()})

    def _shared_gate_key(self, probe, scene, shot, smear):
        """The gate key with every input file named by its content instead of its path, so the same shot
        prepared into another output folder finds the memo kept beside the alpha cache."""
        read = {}   # within this one key, a file named in both plan and scene is read once
        def view(item):
            if isinstance(item, str) and os.path.isabs(item) and os.path.isfile(item):
                if item not in read:
                    read[item] = sha16(item)
                return ['file', read[item]]
            if isinstance(item, dict):
                return {key: view(value) for key, value in item.items()}
            if isinstance(item, (list, tuple)):
                return [view(value) for value in item]
            return item
        return sha16_str({'gate': 'shared-1', 'plan': view(probe), 'scene': view(scene),
                          'source': view(os.path.abspath(scene.get('source') or shot['src'])),
                          'safe': shot.get('safe', 'auto'), 'smear': bool(smear),
                          'code': _package_code_identity(), 'libraries': _pixel_library_versions()})

    def _render_one(self, i, shot, directory, out_dir, fps, res, force=False, smear=False):
        render_started = time.perf_counter()
        policy = shot.get('reveal_policy')
        if policy is not None:
            if shot.get('safe','auto') is False:
                raise ValueError('reveal_policy conflicts with safe=False')
            if not isinstance(policy,dict) or not _finite(policy.get('max_critical_revealed_pct'),0,100) or policy.get('on_exceeded') not in ('safe_original','report'):
                raise ValueError('invalid reveal_policy threshold/action')
        with open(os.path.join(directory, 'scene.json')) as fh:
            scene = json.load(fh)
        stats = scene.get('alpha_stats', scene.get('risk'))
        decision = risk_decision(stats, safe=shot.get('safe', 'auto'), smear=smear)
        through, motion_scale = None, 1.0
        gate_file, gate_failed, gate_reused, gate_memo_error = None, False, False, None
        shared_file = None
        if policy is None and not decision['fallback'] and shot.get('safe', 'auto') == 'auto' and scene.get('actors'):
            # The gate is a pure function of its inputs, so its result is kept beside the layers under a
            # key of every input it reads; unchanged shots then skip about a second of pixel comparison.
            try:
                probe0 = motion.build_plan(scene, directory, shot['frames'], os.devnull, shot.get('preset'), fps, res)
                gate_file = os.path.join(directory, 'gate-' + self._gate_key(probe0, scene, directory, shot, smear) + '.json')
                shared_dir = os.path.join(os.environ.get('STILLSTAGE_ALPHA_CACHE_DIR') or os.path.join(out_dir, 'matting'),
                                          'gate')
                shared_file = os.path.join(shared_dir, self._shared_gate_key(probe0, scene, shot, smear) + '.json')
            except Exception:   # noqa: BLE001 - no key means no reuse; the gate below decides as before
                gate_file = shared_file = None
            memo = None
            if gate_file and os.path.isfile(gate_file):
                memo = _read_gate_memo(gate_file, shot['frames'])
            if memo is None and shared_file and os.path.isfile(shared_file):
                memo = _read_gate_memo(shared_file, shot['frames'])   # the same shot measured in another folder
            if memo is not None:
                through, motion_scale = memo['through'], memo['motion_scale']
                if memo['gated']:
                    decision = risk_decision(stats, safe='auto', smear=True)
                    decision['reasons'] = list(decision.get('reasons', [])) + ['show_through']
                gate_file, shared_file, gate_reused = None, None, True   # reused: nothing to write
        if (not decision['fallback'] and shot.get('safe', 'auto') == 'auto' and scene.get('actors')
                and not gate_reused):
            # Pre-render gate: if the filled plate would visibly show, go straight to camera-only.
            # Skipped (None) when it cannot run, e.g. missing images; the post-render smear check still applies.
            try:
                probe = motion.build_plan(scene, directory, shot['frames'], os.devnull, shot.get('preset'), fps, res)
                through = qa.show_through(probe, scene.get('source') or shot['src'])
            except Exception:   # noqa: BLE001 - advisory pre-check only
                through, gate_failed = None, True
            if through is not None and through['through_pct'] > qa.SHOW_THROUGH_PCT:
                decision = risk_decision(stats, safe='auto', smear=True)
                decision['reasons'] = list(decision.get('reasons', [])) + ['show_through']
            elif through is not None and through['revealed_pct'] > qa.REVEALED_PCT:
                # Fill-aware motion: sway less rather than reveal a lot of fill.
                undamped = through['revealed_pct']
                for scale in qa.MOTION_SCALES:
                    try:
                        probe = motion.build_plan(scene, directory, shot['frames'], os.devnull, shot.get('preset'),
                                                  fps, res, scale)
                        damped = qa.show_through(probe, scene.get('source') or shot['src'])
                    except Exception as exc:  # advisory: retain last successful scale/result
                        through = dict(through, damping_error=f'{type(exc).__name__}: {exc}')
                        gate_failed = True
                        break
                    motion_scale, through = scale, dict(damped, undamped_revealed_pct=undamped)
                    if damped['through_pct'] > qa.SHOW_THROUGH_PCT:
                        decision = risk_decision(stats, safe='auto', smear=True)
                        decision['reasons'] = list(decision.get('reasons', [])) + ['show_through']
                        break
                    if damped['revealed_pct'] <= qa.REVEALED_PCT:
                        break
            if gate_file and not gate_failed:
                gate_memo_error = _write_gate_memo(gate_file, {'through': through, 'motion_scale': motion_scale})
                if shared_file:
                    try:
                        os.makedirs(os.path.dirname(shared_file), exist_ok=True)
                        gate_memo_error = (_write_gate_memo(shared_file, {'through': through, 'motion_scale': motion_scale})
                                           or gate_memo_error)
                    except OSError as exc:
                        gate_memo_error = f'{type(exc).__name__}: {exc}'
        measured_evidence = {}
        def reveal_body(value):
            return hashlib.sha256(json.dumps({key:value.get(key, 'cubic' if key=='interp' else None)
                    for key in ('W','H','res','fps','frames','camera','motion','actors','plate','interp')},
                    sort_keys=True,allow_nan=False).encode()).hexdigest()
        if policy is not None:
            from .caption_bindings import read_regular
            def reveal_files(value):
                paths = [os.path.join(directory,'scene.json'), scene.get('source') or shot['src'],
                         shot['src'], value['plate']] + [a['png'] for a in value['actors']]
                return {str(path):read_regular(path)[1] for path in paths}
            def measure(candidate):
                probe = motion.build_plan(scene,directory,shot['frames'],os.devnull,shot.get('preset'),fps,res,candidate)
                if getattr(self,'draft',False) and self.renderer=='fast2d':probe['interp']='linear'
                before_files=reveal_files(probe)
                before_body=json.loads(json.dumps(reveal_body(probe),allow_nan=False))
                actual_source=scene.get('source') or shot['src']
                from .caption_bindings import read_regular
                def full_source(path):
                    return read_regular(path)[1]
                before_source=full_source(actual_source)
                if before_source != policy.get('source_sha256','').lower():
                    raise ValueError('reveal source binding changed')
                prepared = None
                if any(isinstance(row.get('owner'),dict) for row in policy.get('regions',[])):
                    from .caption_bindings import prepared_identity
                    prepared=prepared_identity(policy,probe)
                    if prepared is None:raise ValueError('prepared reveal ownership unknown')
                    probe['_caption_prepared_identity']=prepared
                observation=qa.show_through(probe,scene.get('source') or shot['src'],reveal_policy=policy)
                if full_source(actual_source)!=before_source or full_source(shot['src'])!=before_source:raise ValueError('reveal source changed during measurement')
                if prepared is not None and prepared_identity(policy,probe)!=prepared:
                    raise ValueError('prepared reveal input changed during measurement')
                if reveal_files(probe)!=before_files or reveal_body(probe)!=before_body:
                    raise RuntimeError('reveal inputs changed during measurement')
                measured_evidence[candidate]={'files':before_files,'body':before_body}
                return observation
            decision,motion_scale,policy_report=_apply_reveal_policy(decision,policy,motion_scale,measure)
            decision['reveal_policy']=policy_report
            if policy_report['attempts']:
                measured=policy_report['attempts'][-1]['measurement']
                if _finite(measured.get('through_pct'),0,100):
                    legacy_undamped=(through or {}).get('undamped_revealed_pct')
                    through=dict(measured)
                    if _finite(measured.get('trajectory_through_pct'),0,100):
                        through['through_pct']=max(through['through_pct'],measured['trajectory_through_pct'])
                    if legacy_undamped is not None:through['undamped_revealed_pct']=legacy_undamped
        decision['show_through'] = through
        decision['motion_scale'] = motion_scale if not decision['fallback'] else None
        used = directory
        if decision['fallback']:
            safe_key = sha16_str({'source': sha16(shot['src']), 'scene': sha16(os.path.join(directory, 'scene.json')),
                                    'staging': sha16(risk.__file__)})
            used = os.path.join(out_dir, 'safe_layers', safe_key)
            with self._stage_lock:
                complete = all(os.path.isfile(os.path.join(used, n)) for n in ('scene.json', 'plate.png'))
                if not complete:
                    staged = used + '.stage-' + uuid.uuid4().hex
                    stage_original_scene(shot['src'], scene, staged)
                    if not os.path.exists(used):
                        os.rename(staged, used)
                    else:
                        used = staged  # preserve incomplete prior evidence, do not overwrite it
        with open(os.path.join(used, 'scene.json')) as fh:
            selected_scene = json.load(fh)
        output = os.path.join(out_dir, 'clips', f'{i:03d}-{shot["name"]}.mp4')
        scale = motion_scale if not decision['fallback'] else 1.0
        plan = motion.build_plan(selected_scene, used, shot['frames'], output,
                                 shot.get('preset'), fps, res, scale)
        if getattr(self, 'draft', False):
            plan['encode_profile'] = 'draft-ultrafast'
            if self.renderer == 'fast2d':
                plan['interp'] = 'linear'   # ~40% faster warps; ~40 dB from cubic, not visible at draft size
        if policy is not None:
            plan['reveal_policy']={'record':policy,'selected_scale':None if decision['fallback'] else scale}
        def verify_reveal_evidence():
            if policy is None or decision['fallback']:return
            evidence=measured_evidence.get(scale)
            if evidence is None:
                if policy_report['status']=='satisfied':raise RuntimeError('reveal pass lacks render evidence')
                return
            if reveal_body(plan)!=evidence['body'] or reveal_files(plan)!=evidence['files']:
                raise RuntimeError('measured reveal render inputs changed; no cache proof published')
        verify_reveal_evidence()
        def cache_identity(strong=False, h=sha16):
            base = sha16_str({'plan': plan, 'scene': h(os.path.join(used, 'scene.json')),
                'plate': h(plan['plate']),
                'renderer': [self.renderer, h(motion.renderer_file(self.renderer))],
                'planner': h(motion.__file__)})
            if not strong:
                return base
            return sha16_str({'base': base, 'runtime': {name: h(path) for name,path in
                [('prep',prep.__file__),('risk',risk.__file__),('qa',qa.__file__),
                 ('motion',motion.__file__),('presets',presets.__file__),
                 ('backend',__file__),('renderer',motion.renderer_file(self.renderer))]},
                'actors': {a['png']:h(a['png']) for a in selected_scene.get('actors',[])},
                'source':h(shot['src']), 'safe':shot.get('safe','auto'),
                'overrides':shot.get('overrides'),
                'mask_content': {key:h(os.path.join(os.path.dirname(os.path.abspath(shot['src'])), value))
                    for key,value in (shot.get('overrides') or {}).items()
                    if key in prep.MASK_KEYS and value is not None}})
        # One fresh read of each input, taken after the gate and immediately before the cache decision, serves
        # both stamps; the strong stamp is computed first so a hit is never accepted on older reads than before.
        read_now = {}
        def read_once(path):
            if path not in read_now:
                read_now[path] = sha16(path)
            return read_now[path]
        strong_stamp = cache_identity(strong=True, h=read_once)
        stamp = cache_identity(h=read_once)
        receipt = output + '.cache.json'
        cached = None
        if os.path.isfile(receipt):
            with open(receipt) as fh:
                cached = json.load(fh)
        # Legacy weak normal hits remain usable only in normal mode; never promote them.
        accepted = [strong_stamp] if self.changed else [stamp, strong_stamp]
        cache_hit = (not force and os.path.isfile(output) and
                     any(cached == {'stamp': value, 'video': sha16(output)} for value in accepted))
        if not cache_hit:
            extra = {} if self.renderer == 'fast2d' else {'renderer': self.renderer}   # defaults stay implicit
            if getattr(self, 'draft', False):
                extra['encode_preset'] = 'ultrafast'
            if plan.get('interp'):
                extra['interp'] = plan['interp']
            if scale != 1.0:
                extra['motion_scale'] = scale
            motion.render_shot(used, shot['frames'], output, shot.get('preset'), fps, res, self.blender, **extra)
            if cache_identity(strong=True) != strong_stamp:
                raise RuntimeError('render inputs changed during rendering; no cache proof published')
            verify_reveal_evidence()
            temporary = receipt + '.tmp-' + uuid.uuid4().hex
            with open(temporary, 'w') as fh:
                json.dump({'stamp': strong_stamp, 'video': sha16(output)}, fh)
            os.replace(temporary, receipt)
        if cache_hit:
            verify_reveal_evidence()
        with self._timing_lock:
            timing = self.timings.setdefault(i, {})
            timing['render_s'] = timing.get('render_s', 0.0) + time.perf_counter() - render_started
            timing['render_cache_hit'] = cache_hit
            timing['gate_reused'] = gate_reused
            if gate_memo_error:
                timing['gate_memo_error'] = gate_memo_error
        self.contexts[i] = plan
        self.risks[i] = {'shot': shot['name'], **decision,
                         'actual_mode': 'camera_only_original' if decision['fallback'] else 'cutout_motion',
                         'alpha_stats': stats, 'framing': plan.get('framing', {}),
                         'preset_choice': plan['preset_choice']}
        return output

    def _safe_identity(self, shot, directory, fps, res):
        with open(os.path.join(directory, 'scene.json')) as stream:
            scene = json.load(stream)
        identity = {'source': sha16(shot['src']), 'overrides': shot.get('overrides'),
            'frames': shot['frames'], 'preset': shot.get('preset'), 'safe': shot.get('safe','auto'),
            'fps': fps, 'res': res, 'renderer': self.renderer,
            'encode_profile': 'draft-ultrafast' if getattr(self, 'draft', False) else 'normal',
            'runtime': {name:sha16(path) for name,path in [('backend',__file__),('prep',prep.__file__),
                ('risk',risk.__file__),('qa',qa.__file__),('cut',os.path.join(os.path.dirname(__file__),'cut.py')),
                ('motion',motion.__file__),('presets',presets.__file__),
                ('renderer',motion.renderer_file(self.renderer))]},
            'scene':sha16(os.path.join(directory,'scene.json')),
            'plate':sha16(os.path.join(directory,'plate.png')),
            'actors':{a['png']:sha16(a['png']) for a in scene.get('actors',[])}}
        if shot.get('reveal_policy') is not None:
            identity['reveal_policy'] = shot['reveal_policy']
        return sha16_str(identity)

    def _safe_receipt(self, i, shot, out_dir):
        return os.path.join(out_dir,'clips',f'{i:03d}-{shot["name"]}.safe-outcome.json')

    def confirm_safe(self, i, shots, out_dir, fps, res, passed):
        """Persist only a post-retry smear QA PASS, bound to output and render receipt."""
        if not passed or not self.risks.get(i,{}).get('fallback'):
            return
        shot=shots[i];output=os.path.join(out_dir,'clips',f'{i:03d}-{shot["name"]}.mp4')
        path=self._safe_receipt(i,shot,out_dir)
        payload={'identity':self._safe_identity(shot,self.layer_dirs[i],fps,res),
                 'video':sha16(output),'cache':sha16(output+'.cache.json'),'passed':True}
        temporary=path+'.tmp'
        with open(temporary,'w') as stream:json.dump(payload,stream)
        os.replace(temporary,path)

    def _proven_safe(self,i,shot,directory,out_dir,fps,res):
        if not self.changed or shot.get('safe','auto') is False:return False
        try:
            with open(self._safe_receipt(i,shot,out_dir)) as stream:receipt=json.load(stream)
            output=os.path.join(out_dir,'clips',f'{i:03d}-{shot["name"]}.mp4')
            return receipt=={'identity':self._safe_identity(shot,directory,fps,res),
                'video':sha16(output),'cache':sha16(output+'.cache.json'),'passed':True}
        except (OSError,ValueError,TypeError):return False

    def render_stills(self, shots, out_dir, fps=24, res=1080):
        self.contexts, self.risks, self.timings = {}, {}, {}
        os.makedirs(os.path.join(out_dir, 'clips'), exist_ok=True)
        results, completed = [None] * len(shots), set()
        def one(i, directory):
            if self._proven_safe(i,shots[i],directory,out_dir,fps,res):
                result = self._render_one(i, shots[i], directory, out_dir, fps, res, smear=True)
            else:
                result = self._render_one(i, shots[i], directory, out_dir, fps, res)
            with self._timing_lock:
                results[i] = result
                completed.add(i)
            progress.tick('rendered')
            rendered = getattr(self, 'rendered_callback', None)
            if rendered is not None:
                rendered(i, result)   # a finished clip, e.g. for its smear scan while other shots render
        # Group workers render their dependants immediately. Sharing the same
        # pool bounds total prep/render tasks to workers, including model use.
        self._prepared_callback = one
        try:
            dirs = self.prepare_all(shots, out_dir)
        finally:
            del self._prepared_callback
        # Legacy subclasses overriding prepare_all may not emit readiness hooks.
        remaining = [i for i,directory in enumerate(dirs) if directory is not None and i not in completed]
        with ThreadPoolExecutor(self.workers) as ex:
            futures = [ex.submit(one, i, dirs[i]) for i in remaining]
            try:
                for future in as_completed(futures):
                    future.result()
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
        return results

    def rerender_safe(self, i, shots, out_dir, fps, res):
        """One bounded post-smear fallback; the caller must not loop on this result."""
        return self._render_one(i, shots[i], self.layer_dirs[i], out_dir, fps, res, force=True, smear=True)

    def timing_report(self):
        return [{'index': i, **self.timings[i]} for i in sorted(self.timings)]

    def risk_report(self):
        return [self.risks[i] for i in sorted(self.risks)]


def load(name, **options):
    if options.get('workers') is None:
        options.pop('workers', None)   # each backend's own default (local: DEFAULT_WORKERS)
    if name in (None, '', 'local'):
        return LocalBackend(**{k: v for k, v in options.items() if k in ('workers', 'cutout_model', 'blender', 'renderer')})
    mod, _, attr = name.partition(':')
    factory = getattr(importlib.import_module(mod), attr or 'backend')
    import inspect
    try:
        params = inspect.signature(factory).parameters
    except (TypeError, ValueError):
        params = None
    if params is not None and not any(p.kind == p.VAR_KEYWORD for p in params.values()):
        options = {k: v for k, v in options.items() if k in params}   # older factories: drop options they lack
    return factory(**options)
