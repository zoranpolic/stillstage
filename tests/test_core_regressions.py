"""Regressions from the pre-publication cross-review."""
import json, sys, types
import numpy as np
import pytest
from PIL import Image
from stillstage.presets import actor_motion
from stillstage.cut import load_spec

cv2 = pytest.importorskip('cv2')


@pytest.fixture
def fake_rembg(monkeypatch):
    """rembg stand-in: everything inside a 60x60 square at (20, 20) is foreground."""
    def remove(img, session=None):
        w, h = img.size
        a = np.zeros((h, w), np.uint8)
        a[20:80, 20:80] = 255
        return Image.fromarray(np.dstack([np.array(img), a]))
    mod = types.SimpleNamespace(remove=remove, new_session=lambda *_: None)
    monkeypatch.setitem(sys.modules, 'rembg', mod)
    return mod


def _src(tmp_path):
    rng = np.random.default_rng(0)
    p = tmp_path / 'src.png'
    Image.fromarray(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)).save(p)
    return p


def test_exclude_box_survives_closing_and_keeps_original_pixels(tmp_path, fake_rembg):
    from stillstage import prep
    src = _src(tmp_path)
    box = [45, 45, 10, 10]                      # inside the foreground square
    sc = prep.prepare(str(src), str(tmp_path / 'out'), overrides={'exclude_boxes': [box]})
    actor = np.array(Image.open(sc['actors'][0]['png']))
    assert (actor[45:55, 45:55, 3] == 0).all()
    plate = np.array(Image.open(tmp_path / 'out' / 'plate.png').convert('RGB'))
    orig = np.array(Image.open(src).convert('RGB'))
    assert (plate[45:55, 45:55] == orig[45:55, 45:55]).all()


def test_prep_refuses_non_empty_output(tmp_path, fake_rembg):
    from stillstage import prep
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'scene.json').write_text('keep me')
    with pytest.raises(FileExistsError):
        prep.prepare(str(_src(tmp_path)), str(out))
    assert (out / 'scene.json').read_text() == 'keep me'
    prep.prepare(str(_src(tmp_path)), str(out), overwrite=True)
    assert json.loads((out / 'scene.json').read_text())['actors']


@pytest.mark.parametrize('preset', ['panL', 'panR', 'pushL'])
def test_props_have_no_parallax(preset):
    a = {'bbox': [0, 500, 900, 200], 'base': [450, 700], 'area': 180000, 'prop': True}
    assert all(dx == 0 for *_, dx in actor_motion(a, 1920, 1080, 48, 24, preset, 1.0))


def test_placement_path_resolves_against_shot_list(tmp_path):
    (tmp_path / 'sub').mkdir()
    spec = {'shots': [{'name': 'R', 'kind': 'rig', 'frames': 24, 'placement': 'plate-layout.json'},
                      {'name': 'R2', 'kind': 'rig', 'frames': 24, 'placement': {'plate': 'p.png'}}]}
    p = tmp_path / 'sub' / 'shots.json'
    p.write_text(json.dumps(spec))
    s = load_spec(str(p))
    assert s['shots'][0]['placement'] == str(tmp_path / 'sub' / 'plate-layout.json')
    assert s['shots'][1]['placement']['plate'] == str(tmp_path / 'sub' / 'p.png')


def test_placement_wrong_type_is_rejected(tmp_path):
    p = tmp_path / 'shots.json'
    p.write_text(json.dumps({'shots': [{'name': 'R', 'kind': 'rig', 'frames': 1, 'placement': 3}]}))
    with pytest.raises(ValueError):
        load_spec(str(p))
