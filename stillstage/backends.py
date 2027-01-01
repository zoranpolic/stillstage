"""Local still rendering and the optional render-farm interface."""
import hashlib
import importlib
import json
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from . import motion, prep, risk
from .risk import risk_decision, stage_original_scene
from .util import sha16


def sha16_str(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


class LocalBackend:
    def __init__(self, workers=3, cutout_model='isnet-general-use,u2net', blender=None):
        self.workers, self.model, self.blender = workers, cutout_model, blender
        self.contexts, self.risks, self.layer_dirs = {}, {}, []
        self._stage_lock = threading.Lock()
        self.timings = {}
        self._timing_lock = threading.Lock()

    def prepare_all(self, shots, out_dir):
        started = time.perf_counter()
        dirs = [None] * len(shots)
        groups = {}
        for i, shot in enumerate(shots):
            if shot.get('kind', 'still') != 'still':
                continue
            risk_decision(None, safe=shot.get('safe', 'auto'))
            key = sha16_str({'overrides': shot.get('overrides'), 'model': self.model,
                             'prep': sha16(prep.__file__), 'risk_api': 1,
                             'mask_content': {k: sha16(os.path.join(os.path.dirname(os.path.abspath(shot['src'])), v))
                                              for k, v in (shot.get('overrides') or {}).items()
                                              if k in prep.MASK_KEYS and v is not None}})
            directory = os.path.join(out_dir, 'layers', sha16(shot['src']) + '-' + key)
            dirs[i] = directory
            groups.setdefault(directory, []).append(i)
        sessions = threading.local()
        def prepare_group(item):
            directory, indexes = item
            t0 = time.perf_counter()
            cached = os.path.isfile(os.path.join(directory, 'scene.json'))
            if not cached:
                if not hasattr(sessions, 'value'):
                    sessions.value = prep._session(self.model)
                shot = shots[indexes[0]]
                prep.prepare(shot['src'], directory, sessions.value, shot.get('overrides'), overwrite=True)
            elapsed = time.perf_counter() - t0
            with self._timing_lock:
                for index in indexes:
                    self.timings.setdefault(index, {}).update({
                        'prep_s': elapsed if index == indexes[0] else 0.0,
                        'prep_cache_hit': cached, 'prep_shared_with': indexes[0] if index != indexes[0] else None})
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            list(executor.map(prepare_group, groups.items()))
        self.prep_wall_s = time.perf_counter() - started
        self.layer_dirs = dirs
        return dirs

    def _render_one(self, i, shot, directory, out_dir, fps, res, force=False, smear=False):
        render_started = time.perf_counter()
        with open(os.path.join(directory, 'scene.json')) as fh:
            scene = json.load(fh)
        stats = scene.get('alpha_stats', scene.get('risk'))
        decision = risk_decision(stats, safe=shot.get('safe', 'auto'), smear=smear)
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
        plan = motion.build_plan(selected_scene, used, shot['frames'], output,
                                 shot.get('preset'), fps, res)
        stamp = sha16_str({'plan': plan, 'scene': sha16(os.path.join(used, 'scene.json')),
                           'plate': sha16(plan['plate']), 'renderer': sha16(motion.SCRIPT), 'planner': sha16(motion.__file__)})
        receipt = output + '.cache.json'
        cached = None
        if os.path.isfile(receipt):
            with open(receipt) as fh:
                cached = json.load(fh)
        cache_hit = not force and os.path.isfile(output) and cached == {'stamp': stamp, 'video': sha16(output)}
        if not cache_hit:
            motion.render_shot(used, shot['frames'], output, shot.get('preset'), fps, res, self.blender)
            with open(receipt, 'w') as fh:
                json.dump({'stamp': stamp, 'video': sha16(output)}, fh)
        with self._timing_lock:
            timing = self.timings.setdefault(i, {})
            timing['render_s'] = timing.get('render_s', 0.0) + time.perf_counter() - render_started
            timing['render_cache_hit'] = cache_hit
        self.contexts[i] = plan
        self.risks[i] = {'shot': shot['name'], **decision,
                         'actual_mode': 'camera_only_original' if decision['fallback'] else 'cutout_motion',
                         'alpha_stats': stats, 'framing': plan.get('framing', {}),
                         'preset_choice': plan['preset_choice']}
        return output

    def render_stills(self, shots, out_dir, fps=24, res=1080):
        self.contexts, self.risks, self.timings = {}, {}, {}
        dirs = self.prepare_all(shots, out_dir)
        os.makedirs(os.path.join(out_dir, 'clips'), exist_ok=True)
        def one(i):
            if dirs[i] is None:
                return None
            return self._render_one(i, shots[i], dirs[i], out_dir, fps, res)
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(one, range(len(shots))))

    def rerender_safe(self, i, shots, out_dir, fps, res):
        """One bounded post-smear fallback; the caller must not loop on this result."""
        return self._render_one(i, shots[i], self.layer_dirs[i], out_dir, fps, res, force=True, smear=True)

    def timing_report(self):
        return [{'index': i, **self.timings[i]} for i in sorted(self.timings)]

    def risk_report(self):
        return [self.risks[i] for i in sorted(self.risks)]


def load(name, **options):
    if name in (None, '', 'local'):
        return LocalBackend(**{k: v for k, v in options.items() if k in ('workers', 'cutout_model', 'blender')})
    mod, _, attr = name.partition(':')
    return getattr(importlib.import_module(mod), attr or 'backend')(**options)
