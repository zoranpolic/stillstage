"""Manual source-pixel regions, not hand or object detection."""
import math
from numbers import Real
from .presets import actor_rect


def _finite(x):
    return isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x)


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdefABCDEF' for c in value)


def validate(record, source_size, source_sha256=None):
    """Validate a source-bound record without file reads or writes."""
    if not isinstance(record, dict) or record.get('source_size') != list(source_size):
        raise ValueError('caption protection needs matching source_size')
    digest = record.get('source_sha256')
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdefABCDEF' for c in digest):
        raise ValueError('caption protection needs source_sha256')
    if source_sha256 is not None and digest.lower() != source_sha256.lower():
        raise ValueError('caption protection source changed')
    if 'prepared_scene_sha256' in record and not _sha(record['prepared_scene_sha256']):
        raise ValueError('prepared_scene_sha256 must be a full SHA256')
    coverage = record.get('coverage', 'unknown')
    if coverage not in ('complete', 'partial', 'unknown'):
        raise ValueError('invalid caption protection coverage')
    if not isinstance(record.get('regions'), list):
        raise ValueError('caption protection regions must be a list')
    names, regions = set(), []
    for row in record['regions']:
        if not isinstance(row, dict):
            raise ValueError('caption protection region must be an object')
        name, owner, rect = row.get('id'), row.get('owner'), row.get('rect')
        if not isinstance(name, str) or not name or name in names:
            raise ValueError('region IDs must be unique nonempty strings')
        names.add(name)
        if isinstance(owner, dict):
            if set(owner) != {'actor_index', 'layer_sha256', 'bbox', 'base'} or type(owner['actor_index']) is not int or owner['actor_index'] < 0:
                raise ValueError('bound actor owner needs a nonnegative actor_index')
            if not _sha(record.get('prepared_scene_sha256')) or not _sha(owner['layer_sha256']):
                raise ValueError('bound actor owner needs scene and layer SHA256')
            bbox, base = owner['bbox'], owner['base']
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4 or not all(_finite(v) for v in bbox):
                raise ValueError('bound actor bbox needs four finite values')
            if not isinstance(base, (list, tuple)) or len(base) != 2 or not all(_finite(v) for v in base):
                raise ValueError('bound actor base needs two finite values')
            x,y,w,h = bbox
            if not 0 <= x < x+w <= source_size[0] or not 0 <= y < y+h <= source_size[1]:
                raise ValueError('bound actor bbox must fit source')
            owner = dict(owner, layer_sha256=owner['layer_sha256'].lower(), bbox=list(bbox), base=list(base))
        elif not isinstance(owner, str) or not (owner == 'plate' or owner.startswith('actor:') and len(owner) > 6):
            raise ValueError('owner must be plate, actor:name or an explicitly bound actor')
        if not isinstance(rect, (list, tuple)) or len(rect) != 4 or not all(_finite(v) for v in rect):
            raise ValueError('rect needs four finite source coordinates')
        x0,y0,x1,y1 = rect
        if not 0 <= x0 < x1 <= source_size[0] or not 0 <= y0 < y1 <= source_size[1]:
            raise ValueError('rect must fit source')
        window = row.get('frames', 'all')
        if window != 'all' and (not isinstance(window, (list, tuple)) or len(window) != 2 or
                any(type(v) is not int for v in window) or not 0 <= window[0] < window[1]):
            raise ValueError('frames must be all or local half-open interval')
        regions.append(dict(row, owner=owner, rect=list(rect), frames=window))
    result = dict(record, source_sha256=digest.lower(), coverage=coverage, regions=regions)
    if 'prepared_scene_sha256' in result:
        result['prepared_scene_sha256'] = result['prepared_scene_sha256'].lower()
    return result


def mapped_regions(record, plan, frame, res):
    """Map one final-plan frame; unresolved actor owners remain unknown."""
    boxes, unknown = [], []
    for row in record['regions']:
        window = row['frames']
        if window != 'all' and not window[0] <= frame < window[1]:
            continue
        try:
            if record['source_size'] != [plan['W'], plan['H']]:
                raise ValueError('source dimensions')
            rect = row['rect']
            if row['owner'] != 'plate':
                if plan.get('_caption_actual_mode') == 'camera_only_original':
                    raise ValueError('moving owner was safe-replaced; bind the plate explicitly')
                actors = plan['framing_actors']
                owner = row['owner']
                if isinstance(owner, dict):
                    proof = plan['_caption_prepared_identity']
                    if proof.get('status') != 'verified':
                        raise ValueError('prepared identity is unverified')
                    if proof['scene_sha256'].lower() != record['prepared_scene_sha256'].lower():
                        raise ValueError('prepared scene changed')
                    i = owner['actor_index']
                    snapshots = [a for a in proof['actors'] if type(a.get('index')) is int and a['index'] == i]
                    if len(snapshots) != 1:
                        raise ValueError('actor snapshot unavailable')
                    snapshot = snapshots[0]
                    if (snapshot['layer_sha256'].lower() != owner['layer_sha256'].lower() or
                            snapshot['bbox'] != owner['bbox'] or snapshot['base'] != owner['base'] or
                            actors[i]['bbox'] != owner['bbox'] or actors[i]['base'] != owner['base']):
                        raise ValueError('actor binding changed')
                else:
                    matches = [i for i,a in enumerate(actors) if owner[6:] in (a.get('name'), a.get('label'))]
                    if len(matches) != 1:
                        raise ValueError('actor owner unavailable')
                    i = matches[0]
                x0,y0,x1,y1 = rect
                rect = actor_rect(dict(actors[i], bbox=[x0,y0,x1-x0,y1-y0]), plan['framing_motion'][i][frame])
            cx,cy,scale = plan['camera'][frame]
            if not all(_finite(v) for v in (cx,cy,scale)) or scale <= 0:
                raise ValueError('invalid camera')
            vw = plan['W']*scale;vh = vw*9/16;ow,oh = res*16//9,res
            mapped = [(rect[0]-cx+vw/2)*ow/vw,(rect[1]-cy+vh/2)*oh/vh,
                      (rect[2]-cx+vw/2)*ow/vw,(rect[3]-cy+vh/2)*oh/vh]
            if not all(_finite(v) for v in mapped):
                raise ValueError('invalid mapped region')
            boxes.append((row['id'], mapped))
        except (KeyError,IndexError,TypeError,ValueError,OverflowError,AttributeError):
            unknown.append(row['id'])
    return boxes, unknown
