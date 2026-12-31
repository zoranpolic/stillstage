"""Where moving shots get rendered.

A backend renders the still shots of a shot list and returns one path per shot, in order, or None for
shots it did not handle (clips and rig shots are then rendered locally).

  LocalBackend   prepares layers and runs Blender on this machine, `workers` shots at a time.
  custom         `--backend package.module:factory`; factory(**options) returns an object with
                 render_stills(shots, out_dir, fps, res) -> list[str | None]. Use it for a render farm or queue.
"""
import importlib, os
from concurrent.futures import ThreadPoolExecutor
from . import motion, prep
from .util import sha16


class LocalBackend:
    def __init__(self, workers=3, cutout_model='u2net', blender=None):
        self.workers, self.model, self.blender = workers, cutout_model, blender

    def prepare_all(self, shots, out_dir):
        session = None
        dirs = []
        for s in shots:
            if s.get('kind', 'still') != 'still':
                dirs.append(None)
                continue
            d = os.path.join(out_dir, 'layers', sha16(s['src']) + ('-' + sha16_str(s['overrides']) if s.get('overrides') else ''))
            if not os.path.exists(os.path.join(d, 'scene.json')):
                if session is None:
                    session = prep._session(self.model)
                prep.prepare(s['src'], d, session, s.get('overrides'), overwrite=True)
            dirs.append(d)
        return dirs

    def render_stills(self, shots, out_dir, fps=24, res=1080):
        dirs = self.prepare_all(shots, out_dir)

        def one(i):
            s, d = shots[i], dirs[i]
            if d is None:
                return None
            o = os.path.join(out_dir, 'clips', f'{i:03d}-{s["name"]}.mp4')
            if not (os.path.exists(o) and os.path.getsize(o) > 1000):
                motion.render_shot(d, s['frames'], o, s.get('preset', 'push'), fps, res, self.blender)
            return o
        os.makedirs(os.path.join(out_dir, 'clips'), exist_ok=True)
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(one, range(len(shots))))


def sha16_str(obj):
    import hashlib, json
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:8]


def load(name, **options):
    if name in (None, '', 'local'):
        return LocalBackend(**{k: v for k, v in options.items() if k in ('workers', 'cutout_model', 'blender')})
    mod, _, attr = name.partition(':')
    return getattr(importlib.import_module(mod), attr or 'backend')(**options)
