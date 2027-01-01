"""Shot list -> first cut. See README for the shot-list format."""
import json, os, time
from . import assemble, backends, clips, qa
from .captions import layout_captions
from .risk import risk_decision


def load_spec(path):
    with open(path) as f:
        spec = json.load(f)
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
                validate_shot(s, spec.get('fps', 24))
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


def cut(spec_path, out, backend='local', workers=3, res=1080, limit=0, font_path=None, smear=True):
    t0 = time.perf_counter()
    stages = {}
    shot_timings = {}
    out = os.path.abspath(out)
    os.makedirs(os.path.join(out, 'clips'), exist_ok=True)
    spec = load_spec(spec_path)
    fps = spec.get('fps', 24)
    shots = spec['shots'][:limit] if limit else spec['shots']
    spec['shots'] = shots
    validate(spec)

    be = backends.load(backend, workers=workers)
    stage_start = time.perf_counter()
    paths = be.render_stills(shots, out, fps, res)
    stages['still_backend_wall_s'] = time.perf_counter() - stage_start
    stages['prep_wall_s'] = getattr(be, 'prep_wall_s', None)
    stage_start = time.perf_counter()
    for i, s in enumerate(shots):
        if paths[i]:
            continue
        o = os.path.join(out, 'clips', f'{i:03d}-{s["name"]}.mp4')
        item_start = time.perf_counter()
        if s['kind'] == 'clip':
            paths[i] = clips.render_clip(s, o, fps, res)
        elif s['kind'] == 'talking':
            from .talking import render_shot
            paths[i] = render_shot(s, o, fps=fps, res=res)
        elif s['kind'] == 'rig':
            try:
                from . import rig
            except ImportError as e:
                raise RuntimeError('rig shots need the stillstage.rig module') from e
            paths[i] = rig.render_shot(s, o, fps=fps, res=res)
        else:
            raise RuntimeError(f'backend returned no clip for still shot {s["name"]}')
        shot_timings[i] = {'clip_or_rig_s': time.perf_counter() - item_start}

    stages['clips_wall_s'] = time.perf_counter() - stage_start
    stage_start = time.perf_counter()
    initial_scan, final_scan, fallback_attempts = None, None, []
    if smear:
        initial_scan = qa.smearscan(shots, paths, os.path.join(out, 'smear-before-safe'))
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
            rows = [by_name.get(r['shot'], r) for r in initial_scan['shots']]
            final_scan = {'threshold_pct': initial_scan['threshold_pct'], 'shots': rows,
                          'flagged': [r['shot'] for r in rows if r['flag']]}
        else:
            final_scan = initial_scan
    stages['smear_qa_and_safe_retry_s'] = time.perf_counter() - stage_start
    t_render = time.perf_counter() - t0
    stage_start = time.perf_counter()
    contexts, cursor = [], (spec.get('title') or {}).get('frames', 0)
    for i, shot in enumerate(shots):
        contexts.append({'name': shot['name'], 'out_start': cursor,
                         'out_end': cursor + shot['frames'],
                         'plan': getattr(be, 'contexts', {}).get(i)})
        cursor += shot['frames']
    visible_captions = [dict(c, end=min(c['end'], cursor)) for c in spec.get('captions', [])
                        if c['start'] < cursor and c['end'] > c['start']]
    captions, caption_report = layout_captions(visible_captions, contexts, res, font_path)
    stages['caption_layout_s'] = time.perf_counter() - stage_start
    parts = []
    tf = spec['title']['frames'] if spec.get('title') else 0
    stage_start = time.perf_counter()
    if tf:
        parts.append(assemble.title_card(spec['title']['text'], tf, os.path.join(out, 'title.png'),
                                         os.path.join(out, 'clips', 'title.mp4'), fps, res, font_path))
    stages['title_s'] = time.perf_counter() - stage_start
    parts += paths
    total = tf + sum(s['frames'] for s in shots)
    stage_start = time.perf_counter()
    transitions = ([None] if tf else []) + [s.get('transition') for s in shots]
    join_options = {'transitions': transitions} if any(transitions) else {}
    raw = assemble.join_exact(parts, os.path.join(out, 'raw.mp4'), fps, res, **join_options)
    stages['join_s'] = time.perf_counter() - stage_start
    stage_start = time.perf_counter()
    final = assemble.finish(raw, os.path.join(out, 'first-cut.mp4'), total, captions,
                            os.path.join(out, 'captions'), fps, res, spec.get('audio'), font_path)
    stages['finish_s'] = time.perf_counter() - stage_start
    stage_start = time.perf_counter()
    elapsed = time.perf_counter() - t0
    expected = spec.get('expected_frames') if (spec.get('expected_frames') and not limit) else total
    report = {
        'out': final, 'shots': len(shots), 'frames': total, 'film_seconds': round(total / fps, 3),
        'render_s': round(t_render, 1), 'total_s': round(elapsed, 1),
        'minutes_per_film_minute': round(elapsed / max(1e-9, total / fps), 2),
        **qa.clock(final, expected), **qa.dark_edge_frames(final, res),
    }
    stages['final_qa_s'] = time.perf_counter() - stage_start
    report['stage_timings'] = stages
    backend_timings = {r['index']: r for r in be.timing_report()} if hasattr(be, 'timing_report') else {}
    report['shot_timings'] = [{'index': i, 'shot': shot['name'], **backend_timings.get(i, {}),
                              **shot_timings.get(i, {})} for i, shot in enumerate(shots)]
    report['total_s'] = round(time.perf_counter() - t0, 3)
    report['minutes_per_film_minute'] = round(report['total_s'] / max(1e-9, total / fps), 2)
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
    report['shot_risk'] = be.risk_report() if hasattr(be, 'risk_report') else []
    report['safe_backend_supported'] = hasattr(be, 'rerender_safe')
    with open(os.path.join(out, 'report.json'), 'w') as f:
        json.dump(report, f, indent=1)
    return report
