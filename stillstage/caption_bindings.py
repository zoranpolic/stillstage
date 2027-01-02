"""Read-only evidence for explicitly selected prepared caption layers."""
import hashlib
import json
import os
import stat


def read_regular(path):
    """Read one stable regular file, refusing a changed descriptor or pathname."""
    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0))
    with os.fdopen(fd, 'rb') as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ValueError('caption binding input must be a regular file')
        payload = stream.read()
        after = os.fstat(stream.fileno())
    current = os.stat(path)
    def stamp(value):
        return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)
    if stamp(before) != stamp(after) or stamp(after) != stamp(current):
        raise ValueError('caption binding input changed while reading')
    return payload, hashlib.sha256(payload).hexdigest()


def prepared_identity(record, plan, *, reader=None):
    """Observe final scene and rendered layers. No alpha analysis or image decoding.

    Indices refer to scene.actors, not framing extras. Paths follow the renderer's
    current-working-directory semantics instead of introducing another path base.
    Optional reader(path)->(bytes,sha256) bounds explicit diagnostic capture;
    default callers retain read_regular behavior.
    """
    reader = read_regular if reader is None else reader
    unknown = {'status': 'unknown', 'scene_sha256': None, 'actors': []}
    if not isinstance(plan, dict):
        return dict(unknown, reason='prepared_binding_unavailable')
    if isinstance(plan, dict) and '_caption_actual_mode' in plan:
        unknown['actual_mode'] = plan['_caption_actual_mode']
    try:
        wanted = sorted({row['owner']['actor_index'] for row in record['regions']
                         if isinstance(row['owner'], dict)})
        if not wanted:
            return dict(unknown, reason='no_explicit_layers')
        if plan.get('_caption_actual_mode') == 'camera_only_original':
            return dict(unknown, reason='safe_replaced')
        scene_path = os.path.join(os.path.dirname(os.path.abspath(plan['plate'])), 'scene.json')
        payload, scene_sha = reader(scene_path)
        if scene_sha != record.get('prepared_scene_sha256'):
            return dict(unknown, scene_sha256=scene_sha, reason='scene_mismatch')
        scene = json.loads(payload)
        if [scene['W'], scene['H']] != record['source_size'] or [plan['W'], plan['H']] != record['source_size']:
            return dict(unknown, scene_sha256=scene_sha, reason='dimensions_mismatch')
        source_path = scene['source']
        _, source_sha = reader(source_path)
        if source_sha != record['source_sha256']:
            return dict(unknown, scene_sha256=scene_sha, reason='source_mismatch')
        actors, rendered, framing = scene['actors'], plan['actors'], plan['framing_actors']
        if len(actors) != len(rendered):
            return dict(unknown, scene_sha256=scene_sha, reason='rendered_actor_count_mismatch')
        observations, assets = [], {scene_path: scene_sha, source_path: source_sha}
        for index in wanted:
            if type(index) is not int or not 0 <= index < len(actors):
                return dict(unknown, scene_sha256=scene_sha, reason='actor_index_unavailable')
            actor = actors[index]
            if (actor['bbox'] != framing[index]['bbox'] or actor['base'] != framing[index]['base']
                    or actor['base'] != rendered[index]['base']):
                return dict(unknown, scene_sha256=scene_sha, reason='final_actor_mismatch')
            _, layer_sha = reader(actor['png'])
            _, render_sha = reader(rendered[index]['png'])
            _, framing_sha = reader(framing[index]['png'])
            if render_sha != layer_sha:
                return dict(unknown, scene_sha256=scene_sha, reason='rendered_layer_mismatch')
            if framing_sha != layer_sha:
                return dict(unknown, scene_sha256=scene_sha, reason='framing_layer_mismatch')
            expected = [row['owner'] for row in record['regions']
                        if isinstance(row['owner'], dict) and row['owner']['actor_index'] == index]
            if any(owner['layer_sha256'] != layer_sha or owner['bbox'] != actor['bbox']
                   or owner['base'] != actor['base'] for owner in expected):
                return dict(unknown, scene_sha256=scene_sha, reason='layer_binding_mismatch')
            assets[actor['png']], assets[rendered[index]['png']] = layer_sha, render_sha
            assets[framing[index]['png']] = framing_sha
            observations.append({'index': index, 'layer_sha256': layer_sha,
                                 'bbox': list(actor['bbox']), 'base': list(actor['base'])})
        for path, expected in assets.items():
            if reader(path)[1] != expected:
                return dict(unknown, scene_sha256=scene_sha, reason='inputs_changed')
        return dict(unknown, status='verified', scene_sha256=scene_sha, actors=observations)
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError):
        return dict(unknown, reason='prepared_binding_unavailable')
