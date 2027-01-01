import json
import shutil
import subprocess
import sys

import pytest
from PIL import Image

from stillstage import cut, storyboard

needs_media = pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='needs ffmpeg tools')


def _still(path, size, colour=(200, 40, 40)):
    Image.new('RGB', size, colour).save(path)
    return str(path)


def _spec(tmp_path, shots, **extra):
    spec = dict({'fps': 24, 'shots': shots}, **extra)
    path = tmp_path / 'shots.json'
    path.write_text(json.dumps(spec))
    return str(path)


@pytest.mark.parametrize('size', [(1600, 400), (400, 1600), (1920, 1080), (37, 91)])
def test_compose_shows_the_whole_source_without_cropping(tmp_path, size):
    src = _still(tmp_path / 'a.png', size)
    frame = storyboard.compose(src, 540)
    assert frame.size == (960, 540)
    w, h = size
    fit = min(960 / w, 540 / h)
    fw, fh = round(w * fit), round(h * fit)
    # the contained copy touches two opposite edges and is centred; the source colour fills it
    centre = frame.getpixel((480, 270))
    assert centre == (200, 40, 40)
    assert fw == 960 or fh == 540


def test_unsupported_kinds_are_named():
    shots = [{'name': 'a'}, {'name': 'b', 'kind': 'rig'}, {'name': 'c', 'kind': 'talking'}, {'name': 'd', 'kind': 'clip'}]
    assert storyboard.unsupported(shots) == []
    assert storyboard.unsupported([{'name': 'x', 'kind': 'unknown'}]) == [('x', 'unknown')]


def test_storyboard_rejects_invalid_rig_before_any_output(tmp_path):
    src = _still(tmp_path / 'a.png', (320, 180))
    spec = _spec(tmp_path, [{'name': 'a', 'src': src, 'frames': 4}, {'name': 'r', 'kind': 'rig', 'frames': 4}])
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match='manifest, poses and placement are required'):
        cut.cut(spec, str(out), storyboard=True)
    assert not (out / 'storyboard-clips').exists() and not (out / 'first-cut.mp4').exists()


@pytest.mark.parametrize('options', [{'draft': True}, {'changed': True}, {'res': 1080}, {'renderer': 'fast2d'},
                                     {'backend': 'x:y'}])
def test_storyboard_is_its_own_mode(tmp_path, options):
    src = _still(tmp_path / 'a.png', (320, 180))
    with pytest.raises(ValueError, match='storyboard is its own mode'):
        cut.cut(_spec(tmp_path, [{'name': 'a', 'src': src, 'frames': 4}]), str(tmp_path / 'o'), storyboard=True, **options)


@needs_media
def test_storyboard_cut_uses_no_models_and_keeps_the_clock(tmp_path):
    a = _still(tmp_path / 'a.png', (640, 360))
    b = _still(tmp_path / 'b.png', (300, 600), (30, 90, 200))
    spec = _spec(tmp_path, [{'name': 'a', 'src': a, 'frames': 7}, {'name': 'b', 'src': b, 'frames': 5}],
                 captions=[{'text': 'Привет, hello', 'start': 0, 'end': 6}])
    out = tmp_path / 'out'
    code = ("import sys, json; from stillstage import cut; "
            f"r = cut.cut({spec!r}, {str(out)!r}, storyboard=True); "
            "print(json.dumps({'mods': [m for m in ('rembg', 'onnxruntime') if m in sys.modules], "
            "'mode': r['mode'], 'frames': r['frames'], 'release': r['storyboard']['release_ready']}))")
    done = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True)
    result = json.loads(done.stdout.strip().splitlines()[-1])
    assert result == {'mods': [], 'mode': 'storyboard', 'frames': 12, 'release': False}
    assert sorted(p.name for p in (out / 'storyboard-clips').glob('*.mp4')) == ['000-a.mp4', '001-b.mp4']
    assert not any((out / 'clips').glob('*.mp4'))   # draft/normal clip names stay free
    frames = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v', '-show_entries',
                             'stream=nb_read_frames,width,height', '-of', 'csv=p=0', str(out / 'first-cut.mp4')],
                            capture_output=True, text=True, check=True).stdout.strip()
    assert frames == '960,540,12'


def _video(path, size, frames=12):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i',
                    f'color=c=0x2060c0:s={size[0]}x{size[1]}:r=24:d={frames / 24}', '-pix_fmt', 'yuv420p',
                    str(path)], check=True)
    return str(path)


@needs_media
def test_storyboard_never_touches_normal_parts(tmp_path):
    a = _still(tmp_path / 'a.png', (640, 360))
    v = _video(tmp_path / 'v.mp4', (320, 180))
    spec = _spec(tmp_path, [{'name': 'a', 'src': a, 'frames': 6}, {'name': 'v', 'kind': 'clip', 'src': v, 'frames': 6}],
                 title={'text': 'Title', 'frames': 4})
    out = tmp_path / 'out'
    (out / 'clips').mkdir(parents=True)
    sentinels = {n: (out / 'clips' / n) for n in ('001-v.mp4', 'title.mp4')}
    sentinels['title.png'] = out / 'title.png'
    for p in sentinels.values():
        p.write_bytes(b'normal')
    cut.cut(spec, str(out), storyboard=True)
    assert all(p.read_bytes() == b'normal' for p in sentinels.values())
    parts = sorted(p.name for p in (out / 'storyboard-clips').iterdir())
    assert {'000-a.mp4', '001-v.mp4', 'title.mp4', 'title.png'} <= set(parts)


@needs_media
@pytest.mark.parametrize('tail', [False, True])
def test_storyboard_clips_are_contained_not_cropped(tmp_path, tail):
    v = _video(tmp_path / 'tall.mp4', (180, 320), frames=6)
    shot = {'name': 'v', 'kind': 'clip', 'src': v, 'frames': 10, 'clip_seconds': 6 / 24}
    if tail:
        shot['after_still'] = _still(tmp_path / 't.png', (180, 320), (32, 96, 192))
    out = storyboard.render_clip(shot, str(tmp_path / 'o.mp4'), 24, 540)
    n = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v', '-show_entries',
                        'stream=nb_read_frames', '-of', 'csv=p=0', out], capture_output=True, text=True).stdout.strip()
    assert n == '10'
    frame = tmp_path / 'last.png'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-sseof', '-0.05', '-i', out, '-frames:v', '1', str(frame)], check=True)
    im = Image.open(frame).convert('RGB')
    # the tall picture spans the full height at the centre, with the blurred backdrop (not the picture) at the sides
    cx = im.getpixel((480, 270))
    assert abs(cx[2] - 192) < 24 and abs(cx[0] - 32) < 24
    assert abs(im.getpixel((480, 4))[2] - 192) < 24   # full height: not cropped top/bottom


def test_direct_storyboard_refuses_another_modes_folder(tmp_path):
    a = _still(tmp_path / 'a.png', (320, 180))
    spec = _spec(tmp_path, [{'name': 'a', 'src': a, 'frames': 4}])
    for report in ({'mode': 'normal'}, {}, None):
        out = tmp_path / f'o{len(list(tmp_path.iterdir()))}'
        out.mkdir()
        (out / 'first-cut.mp4').write_bytes(b'final')
        if report is not None:
            (out / 'report.json').write_text(json.dumps(report))
        with pytest.raises(ValueError, match='choose another folder'):
            cut.cut(spec, str(out), storyboard=True)
        assert (out / 'first-cut.mp4').read_bytes() == b'final' and not (out / 'storyboard-clips').exists()


@needs_media
def test_a_storyboard_may_replace_its_own_storyboard(tmp_path):
    a = _still(tmp_path / 'a.png', (320, 180))
    spec = _spec(tmp_path, [{'name': 'a', 'src': a, 'frames': 4}])
    again = tmp_path / 'sb'
    cut.cut(spec, str(again), storyboard=True)
    cut.cut(spec, str(again), storyboard=True)   # a storyboard may replace its own earlier storyboard


@pytest.mark.parametrize('draft', [False, True])
def test_draft_or_normal_refuses_a_storyboard_folder_before_writing(tmp_path, draft):
    out = tmp_path / 'sb'
    out.mkdir()
    (out / 'report.json').write_text(json.dumps({'mode': 'storyboard'}))
    (out / 'first-cut.mp4').write_bytes(b'preview')
    with pytest.raises(ValueError, match='holds a storyboard'):
        cut.cut(str(tmp_path / 'missing-spec.json'), str(out), draft=draft)
    assert sorted(p.name for p in out.iterdir()) == ['first-cut.mp4', 'report.json']
    assert (out / 'first-cut.mp4').read_bytes() == b'preview'


def _talking(tmp_path, frames=6, pose_count=None):
    src = _still(tmp_path / 'face.png', (320, 180), (180, 120, 90))
    poses = tmp_path / 'poses.json'
    poses.write_text(json.dumps({'fps': 24, 'poses': ['REST', 'AI'] * ((pose_count or frames) // 2)}))
    return {'kind': 'talking', 'name': 'face', 'src': src, 'poses': str(poses), 'mouth_box': [140, 100, 40, 20],
            'frames': frames}


@needs_media
def test_storyboard_shows_a_talking_shot_as_its_still(tmp_path, monkeypatch):
    import stillstage.talking as talking
    monkeypatch.setattr(talking, 'render_shot', lambda *a, **k: pytest.fail('storyboard must not animate the mouth'))
    a = _still(tmp_path / 'a.png', (320, 180))
    spec = _spec(tmp_path, [{'name': 'a', 'src': a, 'frames': 4}, _talking(tmp_path)])
    out = tmp_path / 'out'
    report = cut.cut(spec, str(out), storyboard=True)
    assert report['mode'] == 'storyboard' and report['frames'] == 10 and report['clock_ok']
    assert (out / 'storyboard-clips' / '001-face.mp4').is_file()


def test_storyboard_still_validates_talking_shots_before_output(tmp_path):
    spec = _spec(tmp_path, [_talking(tmp_path, frames=6, pose_count=4)])   # poses do not match frames
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match='poses count must equal shot frames'):
        cut.cut(spec, str(out), storyboard=True)
    assert not (out / 'storyboard-clips').exists()
