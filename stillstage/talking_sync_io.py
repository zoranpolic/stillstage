"""Pure reconstruction of authenticated captured pose bytes; no file/audio IO.

Bounds are diagnostic policy: 8 MiB/spec or track, 1024 shots, 100000
poses/track and film frames, 32 MiB aggregate supplied track bytes.
Local report consistency is not a signed historical attestation.
"""
import hashlib
import json
import math
import posixpath
from collections.abc import Mapping

_MAX_BYTES = 8 * 1024 * 1024
_MAX_FRAMES = 100000


def _integer(value, minimum=0, maximum=_MAX_FRAMES):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError('invalid bounded frame/count value')
    return value


def _fps(value):
    if type(value) not in (int, float):
        raise ValueError('invalid fps')
    try:
        valid = math.isfinite(value) and 0 < value <= 120
    except (OverflowError, TypeError):
        valid = False
    if not valid:
        raise ValueError('invalid fps')
    return value


def _object(payload):
    if not isinstance(payload, bytes) or not 0 < len(payload) <= _MAX_BYTES:
        raise ValueError('invalid captured bytes size')
    try:
        def pairs(items):
            result = {}
            for key, value in items:
                if key in result:
                    raise ValueError('duplicate JSON key')
                result[key] = value
            return result
        obj = json.loads(payload, object_pairs_hook=pairs,
                         parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite JSON')))
    except (UnicodeError, RecursionError, ValueError) as exc:
        raise ValueError('invalid captured JSON') from exc
    if not isinstance(obj, dict):
        raise ValueError('captured JSON must be an object')
    return obj


def reconstruct_used_windows(spec_bytes, report, tracks, *, spec_directory):
    """Return copied used poses and global film windows from caller-captured data.

    ``tracks`` maps normalized absolute POSIX paths to exact captured bytes.
    Directory normalization is lexical, never a filesystem/symlink lookup.
    No vocal identity or historical audio relationship is established here.
    """
    if not isinstance(report, dict) or not isinstance(tracks, Mapping):
        raise ValueError('report/tracks must be mappings')
    if (not isinstance(spec_directory, str) or not spec_directory.startswith('/')
            or '\x00' in spec_directory):
        raise ValueError('explicit absolute spec directory required')
    if len(tracks) > 1024:
        raise ValueError('too many captured tracks')
    total = 0
    for path, payload in tracks.items():
        if (not isinstance(path, str) or not path.startswith('/') or '\x00' in path
                or posixpath.normpath(path) != path or not isinstance(payload, bytes)
                or not 0 < len(payload) <= _MAX_BYTES):
            raise ValueError('invalid captured track mapping')
        total += len(payload)
        if total > 32 * 1024 * 1024:
            raise ValueError('captured tracks exceed byte budget')
    spec = _object(spec_bytes)
    digest = hashlib.sha256(spec_bytes).hexdigest()
    provenance = report.get('provenance')
    if not isinstance(provenance, dict) or not isinstance(provenance.get('spec'), dict) or provenance['spec'].get('sha256') != digest:
        raise ValueError('spec provenance mismatch')
    if report.get('mode') not in ('normal', 'draft') or report.get('clock_ok') is not True:
        raise ValueError('completed normal/draft clock required')
    fps = _fps(spec.get('fps', 24))
    shots = spec.get('shots')
    if not isinstance(shots, list) or not 0 < len(shots) <= 1024:
        raise ValueError('invalid bounded shots')
    count = _integer(report.get('shots'), 1, len(shots))
    title = spec.get('title')
    if title is not None and not isinstance(title, dict):
        raise ValueError('invalid title')
    at = _integer((title or {}).get('frames', 0))
    rows = report.get('talking_poses')
    if not isinstance(rows, list) or len(rows) > count:
        raise ValueError('invalid talking rows')
    result, names, row_index = [], set(), 0
    for index, shot in enumerate(shots[:count]):
        if not isinstance(shot, dict):
            raise ValueError('invalid shot')
        frames = _integer(shot.get('frames'), 1)
        name = shot.get('name')
        if not isinstance(name, str) or not name or name in names:
            raise ValueError('missing/ambiguous shot name')
        names.add(name)
        end_film = _integer(at + frames)
        if shot.get('kind', 'still') not in ('still', 'clip', 'rig', 'talking'):
            raise ValueError('unknown shot kind')
        if shot.get('kind', 'still') == 'talking':
            path = shot.get('poses')
            if not isinstance(path, str) or not path or '\x00' in path:
                raise ValueError('missing poses path')
            path = posixpath.normpath(posixpath.join(spec_directory, path))
            if path not in tracks:
                raise ValueError('missing captured track')
            payload = tracks[path]
            track = _object(payload)
            track_sha = hashlib.sha256(payload).hexdigest()
            if _fps(track.get('fps')) != fps:
                raise ValueError('track fps mismatch')
            poses = track.get('poses')
            if (not isinstance(poses, list) or not 0 < len(poses) <= _MAX_FRAMES
                    or any(type(p) is not str or p not in ('REST', 'MBP', 'E', 'AI', 'O') for p in poses)):
                raise ValueError('invalid bounded poses')
            if 'poses_start' in shot and 'poses_align' in shot:
                raise ValueError('conflicting alignment')
            alignment = 'exact'
            start = 0
            if 'poses_align' in shot:
                if shot['poses_align'] != 'film':
                    raise ValueError('unknown alignment')
                alignment, start = 'film', at
            elif 'poses_start' in shot:
                alignment, start = 'start', _integer(shot['poses_start'])
            elif len(poses) != frames:
                raise ValueError('exact track length mismatch')
            stop = start + frames
            if stop > len(poses):
                raise ValueError('track window unavailable')
            expected = {'shot': name, 'track': posixpath.basename(path), 'track_sha256': track_sha,
                        'alignment': alignment, 'film_start': at, 'window': [start, stop]}
            if row_index >= len(rows) or rows[row_index] != expected:
                raise ValueError('talking report row mismatch')
            # Equality alone accepts bool==int; require exact recorded numeric types.
            row = rows[row_index]
            _integer(row.get('film_start'))
            if not isinstance(row.get('window'), list) or len(row['window']) != 2:
                raise ValueError('invalid recorded window')
            for value in row['window']:
                _integer(value)
            selected = poses[start:stop]
            result.append(dict(expected, shot_index=index, track_path=path,
                               film_window=[at, end_film], poses=list(selected),
                               activity=[0 if p in ('REST', 'MBP') else 1 for p in selected]))
            row_index += 1
        at = end_film
    if row_index != len(rows):
        raise ValueError('extra talking rows')
    for key in ('frames', 'expected_frames', 'encoded_frames'):
        if _integer(report.get(key)) != at:
            raise ValueError('report frame clock mismatch')
    return {'schema': 1, 'spec_sha256': digest, 'fps': fps, 'frames': at,
            'rendered_shot_count': count, 'shots': result,
            'activity_policy': 'binary-v1:REST/MBP=0,E/AI/O=1',
            'binding_scope': 'current captured bytes and local report consistency',
            'picture_scoring': 'unavailable',
            'vocal_binding': 'not established by reconstruction'}
