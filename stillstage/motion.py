"""Prepared layers -> moving shot (MP4), with the fast 2D renderer (default) or Blender."""
import json, os, subprocess, tempfile
from .presets import camera_path, actor_motion, framing_diagnostic, choose_preset
from .util import find_blender, validate_resolution

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'blender', 'motion_scene.py')


def build_plan(scene, layers_dir, frames, out, preset=None, fps=24, res=1080, motion_scale=1.0):
    W, H = scene['W'], scene['H']
    actors = scene['actors']
    moving = actors or scene.get('framing_actors', [])
    extras = scene.get('framing_extra', [])       # figures left in the plate: keep them in view, never moved
    framing_actors = moving + extras
    selection = choose_preset(W, H, framing_actors, preset)
    preset = selection['preset']
    motion = [actor_motion(a, W, H, frames, fps, preset, seed_phase=1.7 * (k + 1), amount=motion_scale)
              for k, a in enumerate(actors)]
    still = [(0, 1, 1, 0)] * frames
    framing_motion = (motion if actors else [still for _ in moving]) + [still for _ in extras]
    camera = camera_path(W, H, framing_actors, preset, frames, motion=framing_motion)
    return {
        'W': W, 'H': H, 'fps': fps, 'frames': frames, 'res': res, 'out': os.path.abspath(out),
        'plate': os.path.abspath(os.path.join(layers_dir, 'plate.png')),
        'actors': [{'png': a['png'], 'base': a['base']} for a in scene['actors']],
        'camera': camera,
        'preset_choice': selection,
        'motion_scale': motion_scale,
        'motion': motion,
        'framing_actors': framing_actors,
        'framing_motion': framing_motion,
        'framing': framing_diagnostic(W, H, framing_actors, camera, framing_motion),
    }


RENDERERS = ('fast2d', 'blender')


def renderer_file(renderer):
    """The source file whose hash identifies a renderer's output (for render caches)."""
    if renderer == 'fast2d':
        from . import fast2d
        return fast2d.__file__
    return SCRIPT


def render_shot(layers_dir, frames, out, preset=None, fps=24, res=1080, blender=None, quiet=True, renderer='fast2d',
                motion_scale=1.0, encode_preset=None, interp=None):
    res = validate_resolution(res)
    if renderer not in RENDERERS:
        raise ValueError(f'unknown renderer {renderer!r}; choose from {RENDERERS}')
    with open(os.path.join(layers_dir, 'scene.json')) as f:
        scene = json.load(f)
    plan = build_plan(scene, layers_dir, frames, out, preset, fps, res, motion_scale)
    if interp is not None:
        if renderer != 'fast2d':
            raise ValueError('interp applies to the fast2d renderer only')
        plan['interp'] = interp
    if renderer == 'fast2d':
        from . import fast2d
        return fast2d.render_plan(plan, out, **({'preset': encode_preset} if encode_preset else {}))
    with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as t:
        json.dump(plan, t)
    try:
        subprocess.run([blender or find_blender(), '-b', '--factory-startup', '--python-exit-code', '7', '-P', SCRIPT, '--', t.name],
                       check=True, stdout=subprocess.DEVNULL if quiet else None, stderr=subprocess.DEVNULL if quiet else None)
    finally:
        os.unlink(t.name)
    return out
