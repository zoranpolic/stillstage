# SPDX-License-Identifier: GPL-3.0-or-later
"""Validate and stage portable exact-frame character rendering."""

import hashlib, json, math, shutil, subprocess
from pathlib import Path
from .loader import load_rig, pack_rig, instantiate, resolve_pose, POSES
from .gestures import compile_gestures

ROOT = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def finite(v, label):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(label + ' must be finite number')
    return float(v)


def validate_camera(data):
    """Optional linear orthographic crop zoom; not actor tracking or acting."""
    if not isinstance(data, dict) or set(data) - {'zoom_start', 'zoom_end', 'anchor'}:
        raise ValueError('camera must contain only zoom_start, zoom_end, anchor')
    z0 = finite(data.get('zoom_start', 1), 'camera.zoom_start')
    z1 = finite(data.get('zoom_end', z0), 'camera.zoom_end')
    if not 1 <= z0 <= 1.25 or not 1 <= z1 <= 1.25:
        raise ValueError('camera zoom must be1..1.25')
    a = data.get('anchor', [0.5, 0.5])
    if not isinstance(a, list) or len(a) != 2:
        raise ValueError('camera.anchor must be two normalized values')
    a = [finite(v, 'camera.anchor') for v in a]
    if any(not 0 <= v <= 1 for v in a):
        raise ValueError('camera.anchor must be0..1')
    return dict(zoom_start=z0, zoom_end=z1, anchor=a)


def validate_track(data, seconds):
    if not isinstance(data, dict):
        raise ValueError('track must be object')
    fps = finite(data.get('fps'), 'fps')
    if fps != 24:
        raise ValueError('Renderer requires exact24fps (24.0 accepted)')
    seconds = finite(seconds, 'seconds')
    if not 0 < seconds <= 600:
        raise ValueError('seconds must be >0 and <=600')
    frames = round(seconds * fps)
    if frames < 1 or abs(frames - seconds * fps) > 1e-7:
        raise ValueError('seconds must contain exact whole frames')
    poses = data.get('poses')
    blink = data.get('blink')
    if (
        not isinstance(poses, list)
        or len(poses) != frames
        or any(not isinstance(p, str) or p not in POSES for p in poses)
    ):
        raise ValueError('poses must be exact-frame list of REST/MBP/AI/E/O')
    if (
        not isinstance(blink, list)
        or len(blink) != frames
        or any(type(b) is not bool for b in blink)
    ):
        raise ValueError('blink must be exact-frame boolean list')
    return dict(fps=24, frames=frames, poses=list(poses), blink=list(blink))


def validate_placement(data, base):
    if not isinstance(data, dict):
        raise ValueError('placement must be object')
    origin = data.get('origin')
    if not isinstance(origin, list) or len(origin) != 2:
        raise ValueError('origin must be [x,y]')
    origin = [finite(x, 'origin') for x in origin]
    scale = finite(data.get('scale'), 'scale')
    if not 0 < scale <= 20:
        raise ValueError('scale must be >0 and <=20')
    canvas = data.get('canvas', [1920, 1080])
    if canvas != [1920, 1080]:
        raise ValueError('Renderer currently outputs1920x1080')
    fit = data.get('plate_fit', 'contain')
    if fit not in ['contain', 'cover']:
        raise ValueError('plate_fit must be contain or cover')
    plate = data.get('plate')
    if not isinstance(plate, str) or not plate.strip():
        raise ValueError('plate path required')
    plate = (Path(base) / Path(plate).expanduser()).resolve()
    if not plate.is_file():
        raise ValueError('plate missing')
    result = dict(
        origin=origin,
        scale=scale,
        canvas=canvas,
        seconds=finite(data.get('seconds'), 'seconds'),
        plate=plate,
        plate_fit=fit,
    )
    if 'camera' in data:
        result['camera'] = validate_camera(data['camera'])
    return result


def _scene_inputs(rig, raw, place, track, *, gesture_tracks=None):
    """Read-only scene checks shared by staging and full shot preflight."""
    gestures = gesture_tracks
    if 'gestures' in raw and gestures is None:
        gestures = compile_gestures(raw['gestures'], rig.data['nodes'],
                                    {p['node'] for p in rig.data['parts']}, track['frames'])
    for pose, blink in set(zip(track['poses'], track['blink'])):
        resolve_pose(rig, pose, blink=blink)
    from PIL import Image, ImageStat

    with Image.open(place['plate']) as image:
        W, H = image.size
        if min(W, H) < 1:
            raise ValueError('Invalid plate size')
        color = [
            v / 255 for v in ImageStat.Stat(image.convert('RGB').resize((1, 1))).mean
        ]
    scale = (min if place['plate_fit'] == 'contain' else max)(1920 / W, 1080 / H)
    rect = [(1920 - W * scale) / 2, (1080 - H * scale) / 2, W * scale, H * scale]
    idle = raw.get('idle', {'head_degrees': 2, 'tail_degrees': 5, 'period_s': 3})
    if not isinstance(idle, dict) or set(idle) - {
        'head_degrees',
        'tail_degrees',
        'period_s',
    }:
        raise ValueError('Invalid idle options')
    idle = {
        k: finite(idle.get(k, v), k)
        for k, v in [('head_degrees', 2), ('tail_degrees', 5), ('period_s', 3)]
    }
    if (
        not 0 <= idle['head_degrees'] <= 5
        or not 0 <= idle['tail_degrees'] <= 10
        or not 1 <= idle['period_s'] <= 20
    ):
        raise ValueError('Idle amplitude/period outside supported bounds')
    if 'background_color' in raw:
        c = raw['background_color']
        if not isinstance(c, list) or len(c) != 3:
            raise ValueError('background_color must be RGB')
        color = [finite(v, 'background_color') for v in c]
        if any(not 0 <= v <= 1 for v in color):
            raise ValueError('background_color must be0..1')
    return {'rig': rig, 'placement': place, 'track': track,
            'gesture_tracks': gestures, 'background_color': color,
            'plate_size': [W, H], 'plate_rect': rect, 'idle': idle}


def stage_job(manifest, poses, placement, jobdir, *, samples=16):
    """Create a new portable directory; never overwrite an existing job."""
    if type(samples) is not int or samples not in [1, 4, 8, 16, 32, 64]:
        raise ValueError('unsupported samples')
    manifest = Path(manifest).expanduser().resolve()
    poses = Path(poses).expanduser().resolve()
    placement = Path(placement).expanduser().resolve()
    job = Path(jobdir).expanduser().resolve()
    if job.exists():
        raise ValueError('Refusing to overwrite an existing job directory')
    raw = json.loads(placement.read_text())
    place = validate_placement(raw, placement.parent)
    track = validate_track(json.loads(poses.read_text()), place['seconds'])
    rig = load_rig(manifest)
    scene = _scene_inputs(rig, raw, place, track)
    gestures, color, rect, idle = (scene[k] for k in
                                  ('gesture_tracks', 'background_color', 'plate_rect', 'idle'))
    W, H = scene['plate_size']
    job.mkdir(parents=True)
    inp = job / 'inputs'
    inp.mkdir()
    packed = pack_rig(rig, inp / 'rig')
    portable = load_rig(packed)
    fragment = instantiate(
        portable,
        actor_id=rig.character_id,
        origin=place['origin'],
        scale=place['scale'],
    )
    for sprite in fragment['sprites']:
        sprite['path'] = str(Path(sprite['path']).relative_to(inp))
    plate_name = 'plate' + place['plate'].suffix.lower()
    shutil.copy2(place['plate'], inp / plate_name)
    shutil.copy2(poses, inp / 'poses.json')
    shutil.copy2(placement, inp / 'placement-source.json')
    shutil.copy2(ROOT / 'blender_renderer.py', inp / 'blender_renderer.py')
    cfg = {
        'canvas': [1920, 1080],
        'fps': 24,
        'frames': track['frames'],
        'seconds': place['seconds'],
        'samples': samples,
        'background_color': color,
        'plate': {
            'path': plate_name,
            'sha256': sha(inp / plate_name),
            'size': [W, H],
            'rect': rect,
        },
        'actors': [
            {'actor_id': rig.character_id, 'fragment': fragment, 'track': track}
        ],
        'idle': idle,
        'placement': {
            'origin': place['origin'],
            'scale': place['scale'],
            'plate_fit': place['plate_fit'],
        },
        'provenance': {
            'rig_manifest_sha256': sha(manifest),
            'track_sha256': sha(poses),
            'placement_sha256': sha(placement),
        },
        'limits': rig.data['limitations']
        + [
            'External mouth track is not a phoneme-verification certificate',
            'Layer motion is2D, not a new3D performance',
        ],
    }
    if gestures is not None:
        shutil.copy2(ROOT / 'gestures.py', inp / 'gestures.py')
        cfg['gesture_tracks'] = {rig.character_id + '__' + node: values for node, values in gestures.items()}
    if 'camera' in place:
        cfg['camera'] = place['camera']
    (inp / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')
    (job / 'job.sh').write_text('''#!/bin/sh
set -eu
cd "$(dirname "$0")"
exec "${BLENDER:-blender}" --background --factory-startup --python-exit-code 7 --python inputs/blender_renderer.py -- inputs/config.json out
''')
    (job / 'job.sh').chmod(0o755)
    (job / 'job.json').write_text(
        json.dumps(
            {
                'checks': {
                    'outputs': ['out/render.mp4'],
                    'expect': {
                        'width': 1920,
                        'height': 1080,
                        'fps': '24/1',
                        'frames': track['frames'],
                        'duration_s': place['seconds'],
                        'audio': False,
                        'video_codec': 'h264',
                    },
                }
            },
            indent=2,
        )
        + '\n'
    )
    (job / 'input-pins.json').write_text(
        json.dumps(
            [
                {'path': str(p.relative_to(job)), 'sha256': sha(p)}
                for p in sorted(inp.rglob('*'))
                if p.is_file()
            ],
            indent=2,
        )
        + '\n'
    )
    return job


def render(manifest, poses, placement, outdir, *, blender='blender', samples=16):
    (
        'Stage and render silently. Caller owns output probing and picture review.\n'
        '\n'
        ' Calls subprocess.run(..., check=True, cwd=job); no shell, machine profile,\n'
        ' queue override, downloads, generation or soundtrack.\n'
        ' '
    )
    job = stage_job(manifest, poses, placement, outdir, samples=samples)
    subprocess.run(
        [
            str(blender),
            '--background',
            '--factory-startup',
            '--python-exit-code',
            '7',
            '--python',
            'inputs/blender_renderer.py',
            '--',
            'inputs/config.json',
            'out',
        ],
        check=True,
        cwd=job,
    )
    output = job / 'out/render.mp4'
    if not output.is_file():
        raise RuntimeError('Blender completed without the expected video')
    return output


def _shot_inputs(shot, fps=24, res=1080):
    """The existing render_shot input checks; no target, staging or tool lookup."""
    if not isinstance(shot, dict):
        raise ValueError('shot must be an object')
    if shot.get('kind', 'rig') != 'rig':
        raise ValueError('render_shot requires kind=rig')
    if any(k not in shot for k in ['manifest', 'poses', 'placement']):
        raise ValueError('manifest, poses and placement are required')
    if not isinstance(shot['manifest'], (str, Path)):
        raise ValueError('manifest must be a path')
    if isinstance(fps, bool) or fps != 24:
        raise ValueError('Rig shots require24fps')
    n = shot.get('frames')
    offset = shot.get('poses_offset', 0)
    if type(n) is not int or not 0 < n <= 14400:
        raise ValueError('frames must be positive integer, max14400')
    if type(offset) is not int or offset < 0:
        raise ValueError('poses_offset must be a nonnegative integer frame offset')
    if (
        type(res) is not int
        or res < 2
        or res > 1080
        or res % 2
        or (res * 16) % 9
        or (res * 16 // 9) % 2
    ):
        raise ValueError('res must be even16:9 height at most1080')
    manifest = Path(shot['manifest']).expanduser().resolve()
    poses = shot['poses']
    raw = (
        json.loads(Path(poses).expanduser().resolve().read_text())
        if isinstance(poses, (str, Path))
        else poses
    )
    if (
        not isinstance(raw, dict)
        or not isinstance(raw.get('poses'), list)
        or not raw['poses']
    ):
        raise ValueError('Nonempty poses track required')
    full = validate_track(raw, len(raw['poses']) / 24)
    if offset + n > full['frames']:
        raise ValueError('Pose/blink track is shorter than requested frame window')
    selected = {
        'fps': 24,
        'poses': full['poses'][offset : offset + n],
        'blink': full['blink'][offset : offset + n],
    }
    placement = shot['placement']
    if isinstance(placement, (str, Path)):
        pp = Path(placement).expanduser().resolve()
        place = json.loads(pp.read_text())
        base = pp.parent
    elif isinstance(placement, dict):
        place = dict(placement)
        base = Path.cwd()
    else:
        raise ValueError('placement must be an object or JSON path')
    place['seconds'] = n / 24
    if isinstance(place.get('plate'), str):
        place['plate'] = str((base / Path(place['plate']).expanduser()).resolve())
    validate_placement(place, base)
    rig = load_rig(manifest)
    if 'gestures' in shot:
        if 'gestures' in place:
            raise ValueError('Specify gestures in shot or placement, not both')
        place['gestures'] = shot['gestures']
    gestures = None
    if 'gestures' in place:
        gestures = compile_gestures(place['gestures'], rig.data['nodes'],
                         {p['node'] for p in rig.data['parts']}, n)
    samples = shot.get('samples', 16)
    if type(samples) is not int or samples not in [1, 4, 8, 16, 32, 64]:
        raise ValueError('Unsupported samples')
    return {'manifest': manifest, 'selected': selected, 'full': full,
            'raw_placement': place, 'rig': rig, 'gesture_tracks': gestures,
            'frames': n, 'poses_offset': offset, 'samples': samples,
            'resolution_height': res}


def preflight_shot(shot, fps=24, res=1080):
    """Validate all rig-shot and staging source inputs without writes or Blender.

    Manifest assets, placement bases, the selected track window,
    gestures, plate decoding, idle and background checks are the existing ones.
    Returns normalized inputs for a future preview; no composition occurs here.
    Output/workspace existence policies remain the render/stage callers' concern.
    """
    inputs = _shot_inputs(shot, fps, res)
    place = validate_placement(inputs['raw_placement'], Path.cwd())
    track = validate_track(inputs['selected'], inputs['frames'] / 24)
    result = _scene_inputs(inputs['rig'], inputs['raw_placement'], place, track,
                           gesture_tracks=inputs['gesture_tracks'])
    result.update({key: inputs[key] for key in
                   ('manifest', 'raw_placement', 'frames', 'poses_offset', 'samples', 'resolution_height')})
    result['source_pose_frames'] = inputs['full']['frames']
    return result


def render_shot(shot, out, fps=24, res=1080):
    (
        'Render one ``kind=rig`` cut shot to an exact silent clip.\n'
        '\n'
        ' ``poses_offset`` is a zero-based integer FRAME offset into the pose and blink\n'
        ' tracks. No padding or time stretch is performed. Placement can be an object\n'
        ' or JSON path. Direct callers resolve other relative paths from their working\n'
        ' directory; shot-list callers should use ``cut.load_spec`` first.\n'
        ' '
    )
    from .. import util

    inputs = _shot_inputs(shot, fps, res)
    manifest, selected, full, place = (inputs[k] for k in
                                      ('manifest', 'selected', 'full', 'raw_placement'))
    n, offset, samples = (inputs[k] for k in ('frames', 'poses_offset', 'samples'))
    target = Path(out).expanduser().resolve()
    work = target.with_name(target.name + '.rig-work')
    if target.exists() or work.exists():
        raise ValueError('Refusing to overwrite rig output or workspace')
    blender = util.find_blender()
    target.parent.mkdir(parents=True, exist_ok=True)
    work.mkdir()
    trackfile = work / 'poses-window.json'
    placefile = work / 'placement.json'
    trackfile.write_text(json.dumps(selected, indent=2) + '\n')
    placefile.write_text(json.dumps(place, indent=2) + '\n')
    source = render(
        manifest, trackfile, placefile, work / 'job', blender=blender, samples=samples
    )
    if res == 1080:
        with open(source, 'rb') as inp, open(target, 'xb') as output:
            shutil.copyfileobj(inp, output)
    else:
        subprocess.run(
            [
                'ffmpeg',
                '-v',
                'error',
                '-n',
                '-i',
                str(source),
                '-vf',
                f'scale={res*16//9}:{res},setsar=1',
                '-frames:v',
                str(n),
                '-an',
                '-c:v',
                'libx264',
                '-pix_fmt',
                'yuv420p',
                '-crf',
                '18',
                str(target),
            ],
            check=True,
        )
    actual = util.count_frames(str(target))
    if actual != n:
        raise RuntimeError(
            f'Rig output clock mismatch: expected{n}, got{actual}; artifacts retained'
        )
    (work / 'shot-receipt.json').write_text(
        json.dumps(
            {
                'frames': n,
                'fps': 24,
                'poses_offset_frames': offset,
                'source_pose_frames': full['frames'],
                'resolution': [res * 16 // 9, res],
                'samples': samples,
                'output': str(target),
                'output_sha256': sha(target),
                'audio': False,
                'pose_timing': 'Exact supplied window, not verified phonemes',
            },
            indent=2,
        )
        + '\n'
    )
    return str(target)
