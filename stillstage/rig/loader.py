# SPDX-License-Identifier: GPL-3.0-or-later
(
    'Versioned character assets -> renderer-neutral pose state or Blender fragments.\n'
    'Standard library only. No bpy, image generation, rendering or silent file changes.\n'
)
from __future__ import annotations
import argparse, copy, hashlib, json, math, re, shutil, struct
from dataclasses import dataclass
from pathlib import Path

SCHEMA = 'stillstage-rig/v1'
POSES = ('REST', 'MBP', 'AI', 'E', 'O')


class RigError(ValueError):
    pass


def _number(v, label):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise RigError(f'{label}: finite number required')
    return float(v)


def _vec(v, n, label):
    if not isinstance(v, list) or len(v) != n:
        raise RigError(f'{label}: {n} values required')
    return [_number(x, label) for x in v]


def _identity(s, label):
    if not isinstance(s, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*', s):
        raise RigError(f'{label}: simple identifier required')
    return s


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _png(p):
    with p.open('rb') as f:
        h = f.read(33)
    if len(h) < 33 or h[:8] != b'\x89PNG\r\n\x1a\n' or h[12:16] != b'IHDR':
        raise RigError(f'Not a PNG: {p}')
    w, hgt, depth, color = struct.unpack('>IIBB', h[16:26])
    return w, hgt, depth, color


@dataclass(frozen=True)
class RigAsset:
    manifest_path: Path
    data: dict
    assets: dict[str, Path]

    @property
    def character_id(self):
        return self.data['character_id']


def load_rig(path, *, verify_hashes=True) -> RigAsset:
    path = Path(path).resolve()
    d = json.loads(path.read_text())
    if d.get('schema') != SCHEMA:
        raise RigError('Unsupported rig schema')
    _identity(d.get('character_id'), 'character_id')
    canvas = _vec(d.get('source_canvas'), 2, 'source_canvas')
    if min(canvas) <= 0:
        raise RigError('Positive source canvas required')
    if not isinstance(d.get('limitations'), list) or not d['limitations']:
        raise RigError('Explicit limitations required')
    assets = {}
    for a in d.get('assets', []):
        aid = _identity(a.get('id'), 'asset id')
        if aid in assets:
            raise RigError('Duplicate asset id')
        p = (path.parent / a['path']).resolve()
        if not p.is_file():
            raise RigError(f'Missing asset: {p}')
        if not re.fullmatch('[a-f0-9]{64}', a.get('sha256', '')):
            raise RigError('Invalid asset hash')
        if verify_hashes and _sha(p) != a['sha256']:
            raise RigError(f'Asset hash mismatch: {aid}')
        w, h, depth, color = _png(p)
        if [w, h] != a.get('image_size') or depth != 8 or color != 6:
            raise RigError(f'Expected8-bit RGBA PNG dimensions: {aid}')
        assets[aid] = p
    if not assets:
        raise RigError('No assets')
    nodes = set()
    for n in d.get('nodes', []):
        nid = _identity(n.get('id'), 'node id')
        if nid in nodes:
            raise RigError('Duplicate node')
        if n.get('parent') and n['parent'] not in nodes:
            raise RigError('Parents must precede children')
        _vec(n.get('pivot'), 2, 'pivot')
        nodes.add(nid)
    if not nodes:
        raise RigError('No nodes')
    parts = {}
    for s in d.get('parts', []):
        sid = _identity(s.get('id'), 'part id')
        if sid in parts:
            raise RigError('Duplicate part')
        if s.get('asset') not in assets:
            raise RigError('Unknown part asset')
        if s.get('node') not in nodes:
            raise RigError('Unknown part node')
        rect = _vec(s.get('rect'), 4, 'part rect')
        if min(rect[2:]) <= 0:
            raise RigError('Positive part size required')
        _number(s.get('z', 0), 'partz')
        if s.get('ear_weight'):
            e = s['ear_weight']
            _vec(e.get('center'), 2, 'ear center')
            rs = _vec(e.get('radii'), 2, 'ear radii')
            if not 0 < rs[0] < rs[1] or e.get('node') not in nodes:
                raise RigError('Invalid ear weights')
            g = _vec(s.get('grid'), 2, 'ear grid')
            if any(x < 1 or int(x) != x for x in g):
                raise RigError('Integer positive grid required')
        parts[sid] = s
    if not parts:
        raise RigError('No parts')
    for f in d.get('procedural_features', []):
        _identity(f.get('id'), 'feature id')
        _vec(f.get('center'), 2, 'feature center')
        r = _vec(f.get('radius'), 2, 'feature radius')
        _vec(f.get('color'), 4, 'featurecolor')
        if min(r) <= 0 or f.get('node') not in nodes:
            raise RigError('Invalid feature')
        if f.get('pose') not in POSES:
            raise RigError('Invalid feature pose')
        if d.get('existing_pixel_likeness_only') and f['pose'] in ('REST', 'MBP'):
            raise RigError('Existing smile must not get permanent REST/MBP feature')
    mouths = d.get('mouth_states', {})
    if set(mouths) != set(POSES):
        raise RigError('All canonical mouth states required')
    for pose, pids in mouths.items():
        if not isinstance(pids, list) or any(pid not in parts for pid in pids):
            raise RigError('Unknown mouth-state part')
    blink = d.get('blink')
    if blink and blink.get('part') not in parts:
        raise RigError('Unknown blink part')
    if d.get('existing_pixel_likeness_only') and (mouths['REST'] or mouths['MBP']):
        raise RigError('Existing smile REST/MBP must have no overlays')
    return RigAsset(path, d, assets)


def resolve_pose(rig: RigAsset, pose='REST', *, blink=False) -> dict:
    (
        'Semantic selection only. Caller supplies timing; no phoneme/acting claim.\n'
        ' ``blink`` is the legacy request flag. ``blink_requested`` and\n'
        ' ``blink_applied`` distinguish requests from selected blink assets; this is\n'
        ' not a pixel-visible or temporal performance certificate.'
    )
    if pose not in POSES:
        raise RigError(f'Unsupported pose: {pose}')
    mouth_only = {pid for ids in rig.data['mouth_states'].values() for pid in ids}
    bp = (rig.data.get('blink') or {}).get('part')
    conditional = mouth_only | ({bp} if bp else set())
    visible = [p['id'] for p in rig.data['parts'] if p['id'] not in conditional]
    visible += rig.data['mouth_states'][pose]
    if blink and bp:
        visible.append(bp)
    features = [
        f['id'] for f in rig.data.get('procedural_features', []) if f['pose'] == pose
    ]
    return {
        'character_id': rig.character_id,
        'pose': pose,
        'blink': bool(blink),
        'blink_requested': bool(blink),
        'blink_applied': bool(blink and bp),
        'visible_parts': visible,
        'visible_features': features,
        'limitations': rig.data['limitations'],
    }


def instantiate(
    rig: RigAsset,
    *,
    actor_id=None,
    origin=(0, 0),
    scale=1,
    z_offset=0,
    motion_overrides=None,
) -> dict:
    (
        'Compile one local-canvas rig to renderer config fragments; no rendering.\n'
        ' Sprite pixels are NOT mirrored here. Use separately qualified whole-source facing asset.\n'
        ' All parts share the single origin/scale; no individual bbox-resizing.\n'
        ' Motion labels are renderer-neutral metadata. The bundled renderer uses its\n'
        ' validated idle configuration rather than interpreting these labels.\n'
        ' '
    )
    actor = _identity(actor_id or rig.character_id, 'actor_id')
    ox, oy = _vec(list(origin), 2, 'origin')
    scale = _number(scale, 'scale')
    z_offset = _number(z_offset, 'zoffset')
    if scale <= 0:
        raise RigError('Scale must be positive')
    motions = motion_overrides or {}
    nodeids = {n['id'] for n in rig.data['nodes']}
    if set(motions) - nodeids:
        raise RigError('Unknown motion node override')
    allowed = {
        'static',
        'body_sway',
        'head_tilt',
        'arm_gesture',
        'head_idle',
        'ear_flick',
        'tail_sway',
        'breath',
    }
    if any(v not in allowed for v in motions.values()):
        raise RigError('Unknown renderer motion preset')
    name = lambda n: actor + '__' + n
    point = lambda v: [ox + scale * v[0], oy + scale * v[1]]
    result = {
        'actor_id': actor,
        'preserve_source_rest': bool(
            rig.data.get('existing_pixel_likeness_only', False)
        ),
        'source_rig': str(rig.manifest_path),
        'bones': [],
        'sprites': [],
        'faces': [],
        'sprite_states': [],
        'sprite_visibility': [],
        'sprite_blinks': [],
        'limitations': list(rig.data['limitations']),
    }
    for n in rig.data['nodes']:
        b = {
            'name': name(n['id']),
            'pivot': point(n['pivot']),
            'motion': motions.get(n['id'], 'static'),
        }
        if n.get('parent'):
            b['parent'] = name(n['parent'])
        result['bones'].append(b)
    for s in rig.data['parts']:
        a = next(a for a in rig.data['assets'] if a['id'] == s['asset'])
        x, y, w, h = s['rect']
        v = {
            'name': name(s['id']),
            'path': str(rig.assets[s['asset']]),
            'sha256': a['sha256'],
            'rect': [ox + scale * x, oy + scale * y, scale * w, scale * h],
            'z': z_offset + s.get('z', 0),
            'bone': name(s['node']),
        }
        if s.get('ear_weight'):
            e = s['ear_weight']
            v['ear_weight'] = {
                'bone': name(e['node']),
                'center': point(e['center']),
                'radii': [scale * x for x in e['radii']],
            }
            v['grid'] = s['grid']
        result['sprites'].append(v)
    # Samepart may represent multiple poses; serialize one state selector perpart.
    for pid in sorted({x for ids in rig.data['mouth_states'].values() for x in ids}):
        states = [pose for pose, ids in rig.data['mouth_states'].items() if pid in ids]
        result['sprite_states'].append(
            {'actor': actor, 'sprite': name(pid), 'states': states}
        )
    bynode = {}
    for f in rig.data.get('procedural_features', []):
        v = {
            'name': f['pose'],
            'kind': 'mouth',
            'center': point(f['center']),
            'radius': [scale * x for x in f['radius']],
            'color': f['color'],
            'z': z_offset + f['z'],
        }
        bynode.setdefault(f['node'], []).append(v)
    for node, features in bynode.items():
        result['faces'].append(
            {'actor': actor, 'bone': name(node), 'features': features}
        )
    # Blink times deliberately empty: Caller owns timing, not character identity.
    if rig.data.get('blink'):
        result['sprite_blinks'].append(
            {
                'sprite': name(rig.data['blink']['part']),
                'seconds': [],
                'half_width': rig.data['blink'].get('half_width', 0.2),
            }
        )
    return result


def merge_instances(instances) -> dict:
    """Merge fragments without a stage/camera/text/timeline. Caller owns these."""
    out = {
        k: []
        for k in [
            'bones',
            'sprites',
            'faces',
            'sprite_states',
            'sprite_visibility',
            'sprite_blinks',
            'limitations',
        ]
    }
    seen = set()
    for i in instances:
        if i['actor_id'] in seen:
            raise RigError('Duplicate actor id')
        seen.add(i['actor_id'])
        for k in out:
            out[k].extend(i.get(k, []))
    return out


def pack_rig(rig: RigAsset, destination) -> Path:
    """Copy verified assets into a new portable bundle. No original mutation."""
    dest = Path(destination)
    if dest.exists() and any(dest.iterdir()):
        raise RigError('New empty bundle directory required')
    dest.mkdir(parents=True, exist_ok=True)
    aout = dest / 'assets'
    aout.mkdir(exist_ok=True)
    d = copy.deepcopy(rig.data)
    for a in d['assets']:
        target = aout / (a['id'] + '.png')
        shutil.copyfile(rig.assets[a['id']], target)
        a['path'] = str(target.relative_to(dest))
    mf = dest / (rig.character_id + '-rig.json')
    mf.write_text(json.dumps(d, indent=2) + '\n')
    load_rig(mf)
    return mf.resolve()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('manifest')
    ap.add_argument('--pose', choices=POSES, default='REST')
    ap.add_argument('--pack')
    ap.add_argument('--emit-config')
    ap.add_argument('--origin', type=float, nargs=2, default=[0, 0])
    ap.add_argument('--scale', type=float, default=1)
    ns = ap.parse_args()
    r = load_rig(ns.manifest)
    if ns.pack:
        print(pack_rig(r, ns.pack))
    elif ns.emit_config:
        target = Path(ns.emit_config)
        with target.open('x') as stream:
            stream.write(
                json.dumps(instantiate(r, origin=ns.origin, scale=ns.scale), indent=2)
                + '\n'
            )
        print(ns.emit_config)
    else:
        print(json.dumps(resolve_pose(r, ns.pose), indent=2))


if __name__ == '__main__':
    main()
