"""Shot list -> first cut. See README for the shot-list format."""
import json, os, time
from . import assemble, backends, clips, qa


def load_spec(path):
    with open(path) as f:
        spec = json.load(f)
    base = os.path.dirname(os.path.abspath(path))
    def fix(p):
        return p if p is None or os.path.isabs(p) else os.path.normpath(os.path.join(base, p))
    for s in spec['shots']:
        s.setdefault('kind', 'still')
        for k in ('src', 'after_still', 'poses', 'manifest'):
            if k in s:
                s[k] = fix(s[k])
        if isinstance(s.get('placement'), str):
            s['placement'] = fix(s['placement'])          # a placement JSON file, relative to the shot list
        elif isinstance(s.get('placement'), dict) and 'plate' in s['placement']:
            s['placement']['plate'] = fix(s['placement']['plate'])
        elif 'placement' in s:
            raise ValueError(f'shot {s.get("name")}: placement must be an object or a path to a JSON file')
    if spec.get('audio'):
        spec['audio'] = fix(spec['audio'])
    return spec


def validate(spec):
    errs = []
    for i, s in enumerate(spec['shots']):
        if s['kind'] not in ('still', 'clip', 'rig'):
            errs.append(f'shot {i}: unknown kind {s["kind"]!r}')
        if not isinstance(s.get('frames'), int) or s['frames'] < 1:
            errs.append(f'shot {i}: frames must be a positive integer')
        if s['kind'] in ('still', 'clip') and not os.path.isfile(s.get('src', '')):
            errs.append(f'shot {i}: missing src {s.get("src")}')
    if errs:
        raise ValueError('; '.join(errs))


def cut(spec_path, out, backend='local', workers=3, res=1080, limit=0, font_path=None, smear=True):
    t0 = time.time()
    out = os.path.abspath(out)
    os.makedirs(os.path.join(out, 'clips'), exist_ok=True)
    spec = load_spec(spec_path)
    fps = spec.get('fps', 24)
    shots = spec['shots'][:limit] if limit else spec['shots']
    spec['shots'] = shots
    validate(spec)

    be = backends.load(backend, workers=workers)
    paths = be.render_stills(shots, out, fps, res)
    for i, s in enumerate(shots):
        if paths[i]:
            continue
        o = os.path.join(out, 'clips', f'{i:03d}-{s["name"]}.mp4')
        if s['kind'] == 'clip':
            paths[i] = clips.render_clip(s, o, fps, res)
        elif s['kind'] == 'rig':
            try:
                from . import rig
            except ImportError as e:
                raise RuntimeError('rig shots need the stillstage.rig module') from e
            paths[i] = rig.render_shot(s, o, fps=fps, res=res)
        else:
            raise RuntimeError(f'backend returned no clip for still shot {s["name"]}')

    t_render = time.time() - t0
    parts = []
    tf = spec['title']['frames'] if spec.get('title') else 0
    if tf:
        parts.append(assemble.title_card(spec['title']['text'], tf, os.path.join(out, 'title.png'),
                                         os.path.join(out, 'clips', 'title.mp4'), fps, res, font_path))
    parts += paths
    total = tf + sum(s['frames'] for s in shots)
    raw = assemble.join_exact(parts, os.path.join(out, 'raw.mp4'), fps, res)
    final = assemble.finish(raw, os.path.join(out, 'first-cut.mp4'), total, spec.get('captions', []),
                            os.path.join(out, 'captions'), fps, res, spec.get('audio'), font_path)
    elapsed = time.time() - t0
    expected = spec.get('expected_frames') if (spec.get('expected_frames') and not limit) else total
    report = {
        'out': final, 'shots': len(shots), 'frames': total, 'film_seconds': round(total / fps, 3),
        'render_s': round(t_render, 1), 'total_s': round(elapsed, 1),
        'minutes_per_film_minute': round(elapsed / max(1e-9, total / fps), 2),
        **qa.clock(final, expected), **qa.dark_edge_frames(final, res),
    }
    if smear:
        report['smear_flagged'] = qa.smearscan(shots, paths, os.path.join(out, 'smear'))['flagged']
    with open(os.path.join(out, 'report.json'), 'w') as f:
        json.dump(report, f, indent=1)
    return report
