import numpy as np
import pytest
from PIL import Image
from stillstage.talking import warp_frame, render_talking, validate_track


def fixture():
    a = np.arange(64 * 80 * 4, dtype=np.uint32).reshape(64, 80, 4) % 256
    return Image.fromarray(a.astype('uint8'))


@pytest.mark.parametrize('pose', ['REST', 'MBP', 'E', 'AI', 'O'])
def test_exact_outside_and_edges(pose):
    image = fixture()
    before = np.array(image)
    after = np.array(warp_frame(image, [20, 25, 30, 20], pose))
    outside = np.ones(before.shape[:2], dtype=bool)
    outside[26:44, 21:49] = False
    assert np.array_equal(before[outside], after[outside])
    if pose == 'REST':
        assert np.array_equal(before, after)
    else:
        assert not np.array_equal(before, after)


@pytest.mark.parametrize('box', [[-1, 0, 8, 8], [0, 0, 90, 8], [0, 0, 7, 8], [0., 0, 8, 8]])
def test_bad_box(box):
    with pytest.raises(ValueError):
        warp_frame(fixture(), box)


@pytest.mark.parametrize('strength', [-1, 2, float('nan')])
def test_bad_strength(strength):
    with pytest.raises(ValueError):
        warp_frame(fixture(), [0, 0, 8, 8], strength=strength)


def test_png_track(tmp_path):
    src = tmp_path / 'neutral.png'
    fixture().save(src)
    out = tmp_path / 'frames'
    report = render_talking(src, {'fps': 24, 'poses': ['REST', 'AI'], 'blink': [True, False]}, out, [20, 25, 30, 20])
    assert report['frames'] == 2
    assert len(list(out.glob('*.png'))) == 2
    with Image.open(out / '000000.png') as first:
        assert np.array_equal(np.array(first), np.array(fixture()))
    with pytest.raises(FileExistsError):
        render_talking(src, {'fps': 24, 'poses': ['REST']}, out, [20, 25, 30, 20])


@pytest.mark.parametrize('track', [{'fps': 0, 'poses': ['REST']}, {'fps': 24, 'poses': []}, {'fps': 24, 'poses': ['bogus']}])
def test_bad_track(track):
    with pytest.raises(ValueError):
        validate_track(track)


def test_cli(tmp_path, capsys):
    import json
    from stillstage.cli import main
    src = tmp_path / 'still.png'
    fixture().save(src)
    track = tmp_path / 'poses.json'
    track.write_text(json.dumps({'fps': 24, 'poses': ['REST', 'O']}))
    assert main(['talking', str(src), str(track), str(tmp_path / 'out'), '--mouth-box', '20', '25', '30', '20']) == 0
    assert json.loads(capsys.readouterr().out)['frames'] == 2


def test_ambiguous_estimate_refused(monkeypatch):
    import stillstage.talking as talking
    class Cascade:
        def empty(self):
            return False
        def detectMultiScale(self, *args, **kwargs):
            return [(0, 0, 20, 20), (30, 0, 20, 20)]
    from types import SimpleNamespace
    monkeypatch.setattr(talking.cv2, 'data', SimpleNamespace(haarcascades=''), raising=False)
    monkeypatch.setattr(talking.cv2, 'CascadeClassifier', lambda *args: Cascade(), raising=False)
    with pytest.raises(ValueError, match='exactly one'):
        talking.estimate_mouth_box(fixture())


def talking_shot(tmp_path):
    import json
    src = tmp_path / 'neutral.png'
    fixture().save(src)
    poses = tmp_path / 'poses.json'
    poses.write_text(json.dumps({'fps': 24, 'poses': ['REST', 'AI']}))
    return {'kind': 'talking', 'name': 'neutral', 'src': str(src), 'poses': str(poses),
            'mouth_box': [20, 25, 30, 20], 'frames': 2}


@pytest.mark.parametrize('field,value', [('frames', 3), ('mouth_box', None)])
def test_shot_rejects_mismatch(tmp_path, field, value):
    from stillstage.talking import validate_shot
    shot = talking_shot(tmp_path)
    shot[field] = value
    with pytest.raises(ValueError):
        validate_shot(shot)


def test_shot_rejects_fps(tmp_path):
    from stillstage.talking import validate_shot
    with pytest.raises(ValueError, match='fps'):
        validate_shot(talking_shot(tmp_path), 30)


def test_load_and_validate(tmp_path):
    import json
    from stillstage.cut import load_spec, validate
    shot = talking_shot(tmp_path)
    shot.update(src='neutral.png', poses='poses.json')
    path = tmp_path / 'shots.json'
    path.write_text(json.dumps({'fps': 24, 'shots': [shot]}))
    spec = load_spec(path)
    assert spec['shots'][0]['poses'] == str(tmp_path / 'poses.json')
    validate(spec)


def test_mp4_render_exact_frames_and_no_overwrite(tmp_path):
    import json
    import shutil
    import subprocess
    from stillstage.talking import render_shot
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        pytest.skip('ffmpeg/ffprobe needed')
    shot = talking_shot(tmp_path)
    original = (tmp_path / 'neutral.png').read_bytes()
    output = tmp_path / 'witness.mp4'
    assert render_shot(shot, output, res=64) == str(output)
    probe = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-count_frames',
        '-select_streams', 'v:0', '-show_entries', 'stream=nb_read_frames,width,height', '-of', 'json', str(output)]))
    assert probe['streams'][0] == {'width': 112, 'height': 64, 'nb_read_frames': '2'}
    encoded = output.read_bytes()
    with pytest.raises(FileExistsError):
        render_shot(shot, output, res=64)
    assert output.read_bytes() == encoded
    assert (tmp_path / 'neutral.png').read_bytes() == original
