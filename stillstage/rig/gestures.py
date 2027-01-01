# SPDX-License-Identifier: GPL-3.0-or-later
"""Bounded data-only 2D gesture tracks. No assets or anatomical inference."""
import math
import re

PRESETS = {'head_nod': 8, 'head_tilt': 10, 'arm_wave': 25}


def compile_gestures(events, nodes, owned_nodes, frames):
    """Return local node tracks; None samples retain the existing idle motion.

    Windows are zero-based [start_frame, end_frame), relative to this shot.
    A nod is a single screen-plane inclination pulse, never true 3D pitch.
    Ownership is declared by existing rig parts, not inferred from pixels.
    """
    if type(frames) is not int or not 0 < frames <= 14400:
        raise ValueError('gestures require exact positive frame count <=14400')
    if not isinstance(events, list):
        raise ValueError('gestures must be a list')
    if not isinstance(nodes, list) or any(not isinstance(n, dict) or not isinstance(n.get('id'), str) for n in nodes):
        raise ValueError('gesture nodes must be a list of named nodes')
    parents = {n['id']: n.get('parent') for n in nodes}
    if len(parents) != len(nodes):
        raise ValueError('duplicate gesture node')
    for node, parent in parents.items():
        if parent is not None and (not isinstance(parent, str) or parent not in parents):
            raise ValueError('missing gesture parent')
        visited = {node}
        while parent is not None:
            if parent in visited:
                raise ValueError('cyclic gesture parent graph')
            visited.add(parent)
            parent = parents[parent]
    tracks = {}
    allowed = {'preset', 'node', 'start_frame', 'end_frame', 'amplitude_degrees'}
    for event in events:
        if not isinstance(event, dict) or set(event) != allowed:
            raise ValueError('gesture requires exactly preset/node/start_frame/end_frame/amplitude_degrees')
        preset, node = event['preset'], event['node']
        if not isinstance(preset, str) or preset not in PRESETS:
            raise ValueError('unsupported gesture preset')
        if not isinstance(node, str) or node not in parents:
            raise ValueError('gesture node must exist in this rig')
        if node not in owned_nodes:
            raise ValueError('gesture node must directly own existing part art')
        if preset.startswith('head_') and node.lower() != 'head':
            raise ValueError('head gesture requires existing head node')
        if preset == 'arm_wave':
            if not re.fullmatch(r'(?:arm(?:_(?:left|right|l|r))?|(?:left|right|l|r)_arm)', node.lower()):
                raise ValueError('arm_wave requires a named existing arm node; no torso fallback')
            # Refuse a misleading arm label which also parents the torso/head.
            for child in parents:
                ancestor = parents[child]
                while ancestor:
                    if ancestor == node and child.lower() in {'root', 'body', 'torso', 'head'}:
                        raise ValueError('arm node must not control body/head')
                    ancestor = parents.get(ancestor)
        start, end = event['start_frame'], event['end_frame']
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= frames or end - start < 3:
            raise ValueError('gesture window requires exact integers 0<=start<end<=frames, at least3frames')
        amp = event['amplitude_degrees']
        if isinstance(amp, bool) or not isinstance(amp, (int, float)) or not math.isfinite(amp) or not 0 < abs(amp) <= PRESETS[preset]:
            raise ValueError('gesture amplitude must be finite, nonzero and within preset bounds')
        track = tracks.setdefault(node, [None] * frames)
        if any(v is not None for v in track[start:end]):
            raise ValueError('overlapping gestures on same node are unsupported')
        for frame in range(start, end):
            u = (frame - start) / (end - start - 1)
            # Endpoints are exactly rest, avoiding floating-point endpoint drift.
            value = 0.0 if frame in (start, end - 1) else (
                (math.sin(math.pi * min(u / 0.25, 1.0) / 2) ** 2
                 if u < 0.25 else
                 math.sin(math.pi * min((1 - u) / 0.25, 1.0) / 2) ** 2
                 if u > 0.75 else 1.0) if preset == 'head_tilt'
                else math.sin(math.pi * u) ** 2 if preset == 'head_nod'
                else math.sin(math.tau * u) * math.sin(math.pi * u)
            )
            track[frame] = float(amp) * value
    return tracks


def validate_compiled(tracks, bone_names, frames):
    """Validate serialized exact-frame channels again at the renderer boundary."""
    if not isinstance(tracks, dict):
        raise ValueError('gesture tracks must be an object')
    for name, values in tracks.items():
        if name not in bone_names or not isinstance(values, list) or len(values) != frames:
            raise ValueError('gesture track requires existing bone and exact frame count')
        if any(v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or abs(v) > 25) for v in values):
            raise ValueError('gesture track must contain null or finite bounded degrees')
    return tracks
