"""Frame-exhaustive caption placement against transformed actor head bounds.

Bounds check only detected actor heads; other plate figures remain unverified.
They are conservative geometry checks, not a semantic face detector. Contexts
without explicit head bounds remain unknown and never receive a collision-free verdict.
"""
import math
from numbers import Real

from .assemble import caption_geometry
from .presets import actor_rect


def _overlap(a, b):
    return max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))


def _head_layout(captions, contexts, res=1080, font_path=None):
    """Return copied captions with resolved caption_pos, and JSON-safe diagnostics.

    Windows use half-open output frame indices. Each position's score is summed
    overlap area over every relevant actor and frame; known ties choose bottom.
    Every non-prop actor needs explicit source-coordinate heads [x, y, w, h].
    Missing, empty or malformed heads leave frames unknown; bbox tops are not faces.
    Unknown auto placement defaults bottom as a heuristic, never a clearance. Explicit
    top/bottom overrides are honored while still reporting their collisions.
    """
    result, diagnostics = [], []
    RW, RH = res * 16 // 9, res
    for index, caption in enumerate(captions):
        requested = caption.get('caption_pos', 'auto')
        if requested not in ('auto', 'top', 'bottom'):
            raise ValueError('caption_pos must be auto, top or bottom')
        start, end = caption['start'], caption['end']
        if start < 0 or end <= start:
            raise ValueError('caption needs a nonnegative, nonempty frame window')
        panels = {}
        for pos in ('top', 'bottom'):
            x0, y0, x1, y1 = caption_geometry(caption['text'], res, font_path, pos)['panel']
            panels[pos] = (x0, y0, x1 + 1, y1 + 1)
        scores = {'top': 0., 'bottom': 0.}
        checked, covered, unknown, names = set(), set(), set(), []
        for ctx in contexts:
            lo, hi = max(start, ctx['out_start']), min(end, ctx['out_end'])
            if hi <= lo:
                continue
            names.append(ctx.get('name', ''))
            covered.update(range(lo, hi))
            plan = ctx.get('plan')
            if not plan or not all(k in plan for k in ('W', 'H', 'camera', 'framing_actors', 'framing_motion')):
                unknown.update(range(lo, hi))
                continue
            actors, motion, camera = plan['framing_actors'], plan['framing_motion'], plan['camera']
            if not any(not actor.get('prop') for actor in actors):
                unknown.update(range(lo, hi))
                continue
            for frame in range(lo, hi):
                local = frame - ctx['out_start']
                if local >= len(camera) or len(motion) != len(actors) or any(local >= len(m) for m in motion):
                    unknown.add(frame)
                    continue
                cx, cy, scale = camera[local]
                vw = scale * plan['W']
                vh = vw / (16 / 9)
                if vw <= 0:
                    raise ValueError('camera scale must be positive')
                heads_known = True
                for ai, actor in enumerate(actors):
                    if actor.get('prop'):
                        continue
                    heads = actor.get('heads')
                    if not isinstance(heads, (list, tuple)) or not heads:
                        heads_known = False
                        continue
                    for bounds in heads:
                        if (not isinstance(bounds, (list, tuple)) or len(bounds) != 4
                                or not all(isinstance(v, Real) and not isinstance(v, bool)
                                           and math.isfinite(v) for v in bounds)
                                or bounds[2] <= 0 or bounds[3] <= 0):
                            heads_known = False
                            continue
                        # Bounds are source coordinates, transformed about the actor's
                        # original pivot, not about an independently inferred head pivot.
                        left, top, right, bottom = actor_rect(
                            dict(actor, bbox=bounds), motion[ai][local])
                        head = ((left - cx + vw / 2) * RW / vw,
                                (top - cy + vh / 2) * RH / vh,
                                (right - cx + vw / 2) * RW / vw,
                                (bottom - cy + vh / 2) * RH / vh)
                        head = (max(0., head[0]), max(0., head[1]), min(RW, head[2]), min(RH, head[3]))
                        for pos in scores:
                            scores[pos] += _overlap(panels[pos], head)
                if heads_known:
                    checked.add(frame)
                else:
                    unknown.add(frame)
        unknown.update(set(range(start, end)) - covered)
        if requested == 'auto':
            pos = 'bottom' if unknown else min(scores, key=lambda p: (scores[p], p != 'bottom'))
        else:
            pos = requested
        unresolved = bool(unknown) or (scores['top'] > 0 and scores['bottom'] > 0)
        status = 'unknown' if unknown else ('collision' if scores[pos] > 0 else 'clear')
        result.append(dict(caption, caption_pos=pos))
        diagnostics.append({'caption': index, 'position': pos, 'requested': requested,
                            'status': status, 'unresolved': unresolved,
                            'coverage': 'detected_actor_heads_only',
                            'plate_figures_unverified': True,
                            'overlap': scores, 'checked_frames': len(checked),
                            'unknown_frames': len(unknown), 'shots': names})
    return result, diagnostics


def layout_captions(captions, contexts, res=1080, font_path=None):
    """Existing head policy, optionally extended by explicit manual action zones."""
    from .caption_protection import mapped_regions
    result, diagnostics = _head_layout(captions, contexts, res, font_path)
    for index, caption in enumerate(captions):
        relevant = [c for c in contexts if c['out_start'] < caption['end'] and c['out_end'] > caption['start']]
        if not any(c.get('caption_protection') is not None for c in relevant):
            continue
        diagnostics[index]['head_status'] = diagnostics[index]['status']
        original = result[index]['caption_pos']
        existing_side = result[index].get('caption_side')
        if existing_side not in (None, 'left', 'right'):
            raise ValueError('caption_side must be left or right')
        candidates = [(original, existing_side), ('top' if original == 'bottom' else 'bottom', None),
                      ('top','left'), ('top','right'), ('bottom','left'), ('bottom','right')]
        observations = []
        selected = None
        for position, side in candidates:
            try:
                g = caption_geometry(caption['text'], res, font_path, position, **({'side':side} if side else {}))
                if side and (g.get('font_size',0) < res//15 or g.get('lines',999) > 2):
                    raise ValueError('side panel unreadable')
            except ValueError as error:
                if side is not None and (position, side) == (original, existing_side):
                    raise ValueError('requested caption inset cannot fit readable layout') from error
                observations.append({'position':position,'side':side,'rejected':'readability'})
                continue
            x0,y0,x1,y1 = g['panel'];panel = (x0,y0,x1+1,y1+1)
            overlap = 0.;unknown = set();checked = set();offenders = set(); head_unknown=set(); action_overlap=head_overlap=0.; action_offenders=set(); head_offenders=set()
            for ctx in relevant:
                lo,hi = max(caption['start'],ctx['out_start']),min(caption['end'],ctx['out_end'])
                record,plan = ctx.get('caption_protection'),ctx.get('plan')
                if not plan:
                    unknown.update(range(lo,hi));head_unknown.update(range(lo,hi));continue
                # No transition/viewport guess: the caller must supply a supported final camera plan.
                if ctx.get('transition') not in (None,'cut') or ctx.get('viewport') is not None:
                    unknown.update(range(lo,hi));head_unknown.update(range(lo,hi));continue
                for f in range(lo,hi):
                    local=f-ctx['out_start']
                    boxes,missing = mapped_regions(record,plan,local,res) if record else ([], ['missing'])
                    if missing or not record or record.get('coverage') != 'complete' or not record.get('regions'):unknown.add(f)
                    action_boxes=list(boxes); head_boxes=[]
                    # Heads remain required independently of manual action coverage.
                    try:
                        actors=plan['framing_actors'];motion=plan['framing_motion']
                        if not any(not a.get('prop') for a in actors):raise ValueError('unknown heads')
                        for ai,a in enumerate(actors):
                            if a.get('prop'):continue
                            if not a.get('heads'):raise ValueError('unknown heads')
                            for j,b in enumerate(a['heads']):
                                if len(b)!=4 or not all(isinstance(v,Real) and not isinstance(v,bool) and math.isfinite(v) for v in b) or b[2]<=0 or b[3]<=0:
                                    raise ValueError('invalid head')
                                head_record={'source_size':[plan['W'],plan['H']], 'regions':[{'id':'head','owner':'plate','frames':'all','rect':actor_rect(dict(a,bbox=b),motion[ai][local])}]}
                                heads, bad = mapped_regions(head_record,plan,local,res)
                                if bad:head_unknown.add(f)
                                head_boxes.extend(heads)
                    except (KeyError,IndexError,TypeError,ValueError):head_unknown.add(f)
                    for kind,items in (('action',action_boxes),('head',head_boxes)):
                      for name,box in items:
                        margin = max(1., res / 540.)
                        amount=_overlap(panel,(box[0]-margin,box[1]-margin,box[2]+margin,box[3]+margin))
                        overlap=max(overlap,amount)
                        if kind=='action':action_overlap=max(action_overlap,amount)
                        else:head_overlap=max(head_overlap,amount)
                        if amount:
                            offenders.add(name)
                            (action_offenders if kind=='action' else head_offenders).add(name)
                    checked.add(f)
            unknown.update(set(range(caption['start'],caption['end']))-checked)
            head_unknown.update(set(range(caption['start'],caption['end']))-checked)
            row={'position':position,'side':side,'panel':list(panel),'max_overlap':overlap,
                 'unknown_frames':len(unknown|head_unknown),'action_unknown_frames':len(unknown),
                 'head_unknown_frames':len(head_unknown),'action_max_overlap':action_overlap,
                 'head_max_overlap':head_overlap,'regions':sorted(offenders),
                 'action_regions':sorted(action_offenders),'head_regions':sorted(head_offenders)}
            observations.append(row)
            if unknown or head_unknown:
                break   # no candidate can establish clearance with unproven coverage
            if not unknown and overlap == 0:
                selected=(position,side);break
        explicit=caption.get('caption_pos','auto') != 'auto' or existing_side is not None
        if selected is not None and not explicit:
            result[index]['caption_pos']=selected[0]
            if selected[1]:result[index]['caption_side']=selected[1]
            else:result[index].pop('caption_side',None)
            diagnostics[index]['position'] = selected[0]
            diagnostics[index]['side'] = selected[1]
            diagnostics[index]['status'] = 'clear'
        actual = next(r for r in observations if r.get('position') == result[index]['caption_pos'] and r.get('side') == result[index].get('caption_side') and 'panel' in r)
        action_status = 'unknown' if actual['action_unknown_frames'] else ('unresolved' if actual['action_max_overlap'] else 'clear')
        head_status = 'unknown' if actual['head_unknown_frames'] else ('collision' if actual['head_max_overlap'] else 'clear')
        combined = 'unknown' if 'unknown' in (action_status,head_status) else ('clear' if action_status==head_status=='clear' else 'collision')
        diagnostics[index].update(status=combined, head_status=head_status, unresolved=combined!='clear',
                                  position=result[index]['caption_pos'], side=result[index].get('caption_side'),
                                  action_status=action_status, action_unresolved=action_status!='clear',
                                  action_coverage='manual_regions_only', action_candidates=observations,
                                  action_sources=[{'shot': c.get('name'), 'source_sha256': c['caption_protection'].get('source_sha256'),
                                                   'actual_mode': c.get('actual_mode', 'unknown'),
                                                   'prepared_binding': (c.get('plan') or {}).get('_caption_prepared_identity'),
                                                   'source_size': c['caption_protection'].get('source_size'),
                                                   **({'prepared_scene_sha256': c['caption_protection']['prepared_scene_sha256']} if 'prepared_scene_sha256' in c['caption_protection'] else {}),
                                                   'coverage': c['caption_protection'].get('coverage', 'unknown'),
                                                   'regions': [{'id': r['id'], 'owner': r['owner'], 'frames': r['frames']}
                                                               for r in c['caption_protection']['regions']]}
                                                  for c in relevant if c.get('caption_protection') is not None])
    return result, diagnostics
