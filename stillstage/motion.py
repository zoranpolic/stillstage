"""Prepared layers -> moving shot (MP4) with Blender."""
import json, os, subprocess, tempfile
from .presets import camera_path, actor_motion, framing_diagnostic, choose_preset
from .util import find_blender

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'blender', 'motion_scene.py')


def build_plan(scene, layers_dir, frames, out, preset=None, fps=24, res=1080):
    W, H = scene['W'], scene['H']
    actors = scene['actors']
    framing_actors = actors or scene.get('framing_actors', [])
    selection = choose_preset(W, H, framing_actors, preset)
    preset = selection['preset']
    motion = [actor_motion(a, W, H, frames, fps, preset, seed_phase=1.7 * (k + 1))
              for k, a in enumerate(actors)]
    framing_motion = motion if actors else [[(0, 1, 1, 0)] * frames for _ in framing_actors]
    camera = camera_path(W, H, framing_actors, preset, frames, motion=framing_motion)
    return {
        'W': W, 'H': H, 'fps': fps, 'frames': frames, 'res': res, 'out': os.path.abspath(out),
        'plate': os.path.abspath(os.path.join(layers_dir, 'plate.png')),
        'actors': [{'png': a['png'], 'base': a['base']} for a in scene['actors']],
        'camera': camera,
        'preset_choice': selection,
        'motion': motion,
        'framing_actors': framing_actors,
        'framing_motion': framing_motion,
        'framing': framing_diagnostic(W, H, framing_actors, camera, framing_motion),
    }


def render_shot(layers_dir, frames, out, preset=None, fps=24, res=1080, blender=None, quiet=True):
    with open(os.path.join(layers_dir, 'scene.json')) as f:
        scene = json.load(f)
    plan = build_plan(scene, layers_dir, frames, out, preset, fps, res)
    with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as t:
        json.dump(plan, t)
    try:
        subprocess.run([blender or find_blender(), '-b', '--factory-startup', '--python-exit-code', '7', '-P', SCRIPT, '--', t.name],
                       check=True, stdout=subprocess.DEVNULL if quiet else None, stderr=subprocess.DEVNULL if quiet else None)
    finally:
        os.unlink(t.name)
    return out
