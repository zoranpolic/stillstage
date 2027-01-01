import shutil
import math
import numpy as np
import pytest
from PIL import Image

from stillstage import fast2d
from stillstage.presets import actor_rect


def test_actor_matrix_matches_actor_rect_corners():
    actor = {'bbox': [100, 50, 80, 120], 'base': [140, 170]}
    for state in [(0, 1, 1, 0), (3.0, 1.02, 0.98, 5.0), (-4.0, 0.97, 1.03, -7.5)]:
        m = fast2d._actor_matrix(actor['base'], state)
        x, y, w, h = actor['bbox']
        pts = np.array([[x, y, 1], [x + w, y, 1], [x, y + h, 1], [x + w, y + h, 1]], float) @ m.T
        l, t, r, b = actor_rect(actor, state)
        assert pts[:, 0].min() == pytest.approx(l) and pts[:, 0].max() == pytest.approx(r)
        assert pts[:, 1].min() == pytest.approx(t) and pts[:, 1].max() == pytest.approx(b)


def test_camera_matrix_maps_visible_window_to_output():
    W, out_w, out_h = 1600, 1920, 1080
    cam = (800, 450, 0.9)
    m = fast2d._camera_matrix(W, cam, out_w, out_h)
    vw = 0.9 * W; vh = vw * 9 / 16
    tl = m @ np.array([800 - vw / 2, 450 - vh / 2, 1]); br = m @ np.array([800 + vw / 2, 450 + vh / 2, 1])
    assert tl == pytest.approx([0, 0]) and br == pytest.approx([out_w, out_h])


def test_frames_composite_actor_over_plate(tmp_path):
    W, H = 320, 180
    plate = np.zeros((H, W, 4), np.uint8); plate[:, :, 2] = 200; plate[:, :, 3] = 255      # blue plate
    actor = np.zeros((H, W, 4), np.uint8); actor[60:120, 140:180] = (255, 0, 0, 255)      # red block
    Image.fromarray(plate).save(tmp_path / 'plate.png'); Image.fromarray(actor).save(tmp_path / 'a.png')
    plan = {'W': W, 'H': H, 'fps': 24, 'frames': 2, 'res': 180,
            'plate': str(tmp_path / 'plate.png'), 'actors': [{'png': str(tmp_path / 'a.png'), 'base': [160, 120]}],
            'camera': [[160, 90, 1.0], [160, 90, 1.0]], 'motion': [[(0, 1, 1, 0), (0, 1, 1, 40)]]}
    f0, f1 = list(fast2d.frames(plan))
    assert f0.shape == (180, 320, 3)
    assert tuple(f0[90, 160]) == (255, 0, 0) and tuple(f0[90, 20]) == (0, 0, 200)
    assert tuple(f1[90, 200]) == (255, 0, 0) and tuple(f1[90, 150]) == (0, 0, 200)   # shifted by dx=40


def test_custom_backend_factory_without_renderer_still_loads(tmp_path, monkeypatch):
    import sys, types
    from stillstage import backends
    mod = types.ModuleType('old_backend_mod')
    mod.make = lambda workers=1: ('ok', workers)
    monkeypatch.setitem(sys.modules, 'old_backend_mod', mod)
    assert backends.load('old_backend_mod:make', workers=2, renderer='fast2d') == ('ok', 2)


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='needs ffmpeg tools')
def test_frames_grabs_several_frames_in_one_pass(tmp_path, monkeypatch):
    import subprocess
    from stillstage import qa
    clip = tmp_path / 'c.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=size=160x90:rate=24:duration=1',
                    '-pix_fmt', 'yuv420p', str(clip)], check=True)
    references = {n: qa._frame(str(clip), n) for n in (6, 12, 18)}
    def forbidden(*args):
        raise AssertionError('per-frame fallback must not hide a broken multi-grab')
    monkeypatch.setattr(qa, '_frame', forbidden)
    got = qa._frames(str(clip), [18, 6, 12])
    assert sorted(got) == [6, 12, 18]
    for n, f in got.items():
        assert f.shape == (90, 160, 3)
        assert np.abs(f.astype(int) - references[n].astype(int)).max() <= 2


def test_transparent_rgb_cannot_tint_subpixel_edges():
    from stillstage.fast2d import _over, _premultiply
    source=np.zeros((5,5,4),dtype=np.uint8)
    source[:,:,:3]=(0,0,255);source[2,2]=(255,0,0,255)
    clean=source.copy();clean[clean[:,:,3]==0,:3]=0
    transform=np.array([[1,0,.5],[0,1,.5]],dtype=float)
    a=np.zeros((7,7,3),dtype=np.float32);b=np.zeros_like(a)
    _over(a,_premultiply(source),transform,7,7);_over(b,_premultiply(clean),transform,7,7)
    np.testing.assert_allclose(a,b,atol=1e-5)
    assert np.max(a[:,:,2])==0
    assert np.max(a[:,:,0])>0


def _scene_files(tmp_path, actor_alpha):
    W, H = 320, 180
    src = np.zeros((H, W, 4), np.uint8); src[:, :, :3] = (40, 160, 40); src[:, :, 3] = 255
    src[40:160, 100:220, :3] = (200, 60, 60)                                   # a figure
    plate = src.copy(); plate[40:160, 100:220, :3] = (120, 120, 240)             # badly filled behind it
    actor = np.zeros((H, W, 4), np.uint8); actor[40:160, 100:220] = (200, 60, 60, actor_alpha)
    for name, arr in (('src.png', src), ('plate.png', plate), ('a.png', actor)):
        Image.fromarray(arr).save(tmp_path / name)
    return {'W': W, 'H': H, 'fps': 24, 'frames': 2, 'res': 180, 'plate': str(tmp_path / 'plate.png'),
            'actors': [{'png': str(tmp_path / 'a.png'), 'base': [160, 160]}],
            'camera': [[160, 90, 1.0]] * 2, 'motion': [[(0, 1, 1, 0), (0, 1, 1, 0)]]}


def test_show_through_flags_translucent_figure_over_bad_fill(tmp_path):
    from stillstage import qa
    plan = _scene_files(tmp_path, 120)          # half-transparent figure: the bad fill shows through
    r = qa.show_through(plan, str(tmp_path / 'src.png'), B=16, min_patch=2)
    assert r['through_pct'] > qa.SHOW_THROUGH_PCT and r['frame'] == 0


def test_show_through_ignores_opaque_figure(tmp_path):
    from stillstage import qa
    plan = _scene_files(tmp_path, 255)          # opaque: the fill behind it is never seen at rest
    r = qa.show_through(plan, str(tmp_path / 'src.png'), B=16, min_patch=2)
    assert r['through_pct'] == 0.0 and r['revealed_pct'] == 0.0


def test_show_through_reports_revealed_fill_without_calling_it_through(tmp_path):
    from stillstage import qa
    plan = _scene_files(tmp_path, 255)
    plan['motion'] = [[(0, 1, 1, 40), (0, 1, 1, 40)]]   # the figure moved: bad fill revealed beside it
    r = qa.show_through(plan, str(tmp_path / 'src.png'), B=16, min_patch=2)
    assert r['through_pct'] == 0.0 and r['revealed_pct'] > 0.0


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='needs ffmpeg tools')
def test_review_sheet_lists_fallbacks_and_skips_when_nothing_to_review(tmp_path):
    import subprocess
    from stillstage.review import review_sheet
    clip = tmp_path / 'c.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=size=320x180:rate=24:duration=1',
                    '-pix_fmt', 'yuv420p', str(clip)], check=True)
    shots = [{'name': 'S1', 'frames': 24, 'src': str(clip)}]
    quiet = {'shot_risk': [{'shot': 'S1', 'actual_mode': 'cutout_motion'}], 'review_first': []}
    assert review_sheet(quiet, shots, [str(clip)], {}, str(tmp_path / 'r.jpg')) is None
    fell = {'shot_risk': [{'shot': 'S1', 'actual_mode': 'camera_only_original', 'reasons': ['smear_detected'],
                           'show_through': None}], 'review_first': []}
    out = review_sheet(fell, shots, [str(clip)], {}, str(tmp_path / 'r.jpg'))
    assert out and (tmp_path / 'r.jpg').stat().st_size > 1000


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='needs ffmpeg tools')
def test_caption_sheet_one_tile_per_caption(tmp_path):
    import subprocess
    import cv2
    from stillstage.review import caption_sheet
    clip = tmp_path / 'c.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=size=320x180:rate=24:duration=2',
                    '-pix_fmt', 'yuv420p', str(clip)], check=True)
    assert caption_sheet(str(clip), [], str(tmp_path / 'x.jpg')) is None
    out = caption_sheet(str(clip), [{'text': 'a', 'start': 0, 'end': 10}, {'text': 'b', 'start': 20, 'end': 40,
                                                                           'gutter': True}], str(tmp_path / 's.jpg'))
    img = cv2.imread(out)
    assert img.shape[1] == 2 * 320 and img.shape[0] == 22 + 180


# --- draft interpolation ---

def _gradient_plan(tmp_path, **extra):
    W, H = 320, 180
    yy, xx = np.mgrid[0:H, 0:W]
    plate = np.dstack([(xx * 255 // W), (yy * 255 // H), ((xx + yy) % 256), np.full((H, W), 255)]).astype(np.uint8)
    plate[::7] = 0                                                    # sharp lines: cubic and linear differ
    actor = np.zeros((H, W, 4), np.uint8); actor[60:120, 140:180] = (255, 0, 0, 255)
    Image.fromarray(plate).save(tmp_path / 'plate.png'); Image.fromarray(actor).save(tmp_path / 'a.png')
    return dict({'W': W, 'H': H, 'fps': 24, 'frames': 1, 'res': 180,
                 'plate': str(tmp_path / 'plate.png'), 'actors': [{'png': str(tmp_path / 'a.png'), 'base': [160, 120]}],
                 'camera': [[161.3, 90.7, 1.13]], 'motion': [[(0.1, 1.02, 1.02, 3.3)]]}, **extra)


def test_default_interpolation_is_cubic(tmp_path):
    plan = _gradient_plan(tmp_path)
    assert np.array_equal(next(fast2d.frames(plan)), next(fast2d.frames(dict(plan, interp='cubic'))))


def test_linear_interpolation_differs_slightly(tmp_path):
    plan = _gradient_plan(tmp_path)
    cubic = next(fast2d.frames(plan)).astype(int)
    linear = next(fast2d.frames(dict(plan, interp='linear'))).astype(int)
    assert not np.array_equal(cubic, linear)
    assert np.abs(cubic - linear).mean() < 8


def test_unknown_interpolation_is_refused(tmp_path):
    with pytest.raises(ValueError, match='unknown interpolation'):
        next(fast2d.frames(_gradient_plan(tmp_path, interp='nearest')))


def test_render_shot_passes_interp_to_fast2d_only(tmp_path, monkeypatch):
    import json
    from stillstage import motion
    seen = {}
    monkeypatch.setattr(motion, 'build_plan', lambda *a, **k: {'W': 1})
    monkeypatch.setattr(fast2d, 'render_plan', lambda plan, out, **k: seen.update(plan=plan) or out)
    (tmp_path / 'scene.json').write_text(json.dumps({}))
    motion.render_shot(str(tmp_path), 4, 'x.mp4', interp='linear')
    assert seen['plan']['interp'] == 'linear'
    motion.render_shot(str(tmp_path), 4, 'x.mp4')
    assert 'interp' not in seen['plan']
    with pytest.raises(ValueError, match='fast2d renderer only'):
        motion.render_shot(str(tmp_path), 4, 'x.mp4', renderer='blender', interp='linear')


@pytest.mark.parametrize('bad', ['nearest', 2, ['linear'], None])
def test_bad_interpolation_refused_before_ffmpeg_starts(tmp_path, monkeypatch, bad):
    import subprocess
    plan = _gradient_plan(tmp_path, interp=bad)
    out = tmp_path / 'existing.mp4'
    out.write_bytes(b'keep me')
    launched = []
    monkeypatch.setattr(subprocess, 'Popen', lambda *a, **k: launched.append(a) or pytest.fail('ffmpeg launched'))
    with pytest.raises(ValueError, match='unknown interpolation'):
        fast2d.render_plan(plan, str(out))
    assert not launched and out.read_bytes() == b'keep me'
