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
    mod = types.SimpleNamespace(remove=remove, new_session=lambda *_, **__: types.SimpleNamespace())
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


def test_cutout_score_prefers_solid_single_figure():
    import numpy as np
    from stillstage.prep import cutout_score
    solid = np.zeros((200, 200), np.uint8); solid[40:160, 60:140] = 255
    soft = solid.copy(); soft[40:160, 60:140] = 120            # same shape, model unsure everywhere
    frag = np.zeros((200, 200), np.uint8)
    for y in range(20, 180, 8):
        frag[y:y + 3, 20:180:7] = 255                          # foreground shattered into specks
    assert cutout_score(solid) < cutout_score(soft)
    assert cutout_score(solid) < cutout_score(frag)
    assert cutout_score(np.zeros((200, 200), np.uint8)) == 9.0          # found nothing
    assert cutout_score(np.full((200, 200), 255, np.uint8)) == 9.0      # took the whole picture


def test_best_alpha_keeps_lowest_score(monkeypatch):
    import numpy as np, types, sys
    from PIL import Image
    from stillstage import prep
    good = np.zeros((100, 100, 4), np.uint8); good[20:80, 30:70, 3] = 255
    bad = np.zeros((100, 100, 4), np.uint8); bad[20:80, 30:70, 3] = 100
    outs = {'bad': bad, 'good': good}
    monkeypatch.setitem(sys.modules, 'rembg', types.SimpleNamespace(remove=lambda im, session: Image.fromarray(outs[session])))
    a, i, scores = prep.best_alpha(Image.new('RGB', (100, 100)), ['bad', 'good'])
    assert i == 1 and scores[1] < scores[0] and a.max() == 255


def test_find_heads_separates_joined_figures():
    import numpy as np
    from stillstage.prep import find_heads
    m = np.zeros((400, 800), np.uint8)
    m[200:400, 50:750] = 1          # a joined body / table band
    m[60:200, 120:220] = 1          # tall figure's head and shoulders
    m[130:200, 560:640] = 1         # shorter figure (a cat) far to the right
    heads = find_heads(m)
    xs = [h[0] + h[2] / 2 for h in heads]
    assert any(100 < x < 240 for x in xs) and any(540 < x < 660 for x in xs)
    assert all(h[1] < 200 for h in heads)


def test_wide_tall_group_is_not_a_prop(tmp_path, monkeypatch):
    import numpy as np, sys, types
    from PIL import Image
    from stillstage import prep
    src = tmp_path / 's.png'; Image.fromarray(np.zeros((300, 600, 3), np.uint8)).save(src)
    def remove(img, session=None):
        a = np.zeros((300, 600), np.uint8); a[20:290, 40:560] = 255   # wide, but 90% of the height
        return Image.fromarray(np.dstack([np.array(img), a]))
    monkeypatch.setitem(sys.modules, 'rembg', types.SimpleNamespace(remove=remove, new_session=lambda *_, **__: types.SimpleNamespace()))
    sc = prep.prepare(str(src), str(tmp_path / 'o'))
    assert sc['actors'][0]['prop'] is False and sc['actors'][0]['heads']


def test_framing_extras_keep_background_figures_in_view():
    import numpy as np
    from stillstage import prep
    H, W = 200, 400
    keep = np.zeros((H, W), np.uint8); keep[80:190, 40:160] = 1          # the kept, moving figure
    a1 = np.zeros((H, W), np.uint8); a1[80:190, 40:160] = 255            # model 1 sees only it
    a2 = a1.copy(); a2[10:120, 330:380] = 255; a2[150:156, 160:330] = 255  # model 2 also sees a far figure, thinly bridged
    extras = prep.framing_extras([a1, a2], keep, np.zeros((H, W), bool), min_area=0.01)
    assert len(extras) == 1
    x, y, w, h = extras[0]['bbox']
    assert 325 <= x <= 335 and y <= 12 and x + w >= 375 and extras[0]['prop'] is False
    assert prep.framing_extras([a1], keep, np.zeros((H, W), bool), min_area=0.01) == []


def test_plan_frames_static_extras_without_moving_them():
    from stillstage import motion
    scene = {'W': 1600, 'H': 900, 'actors': [],
             'framing_extra': [{'bbox': [1450, 20, 140, 400], 'base': [1520, 420], 'prop': False,
                                'heads': [[1470, 20, 100, 90]]}]}
    plan = motion.build_plan(scene, '/tmp', 48, '/tmp/x.mp4', 'pushR')
    assert plan['actors'] == [] and plan['framing_motion'] == [[(0, 1, 1, 0)] * 48]
    assert plan['framing']['complete'] and plan['framing']['heads']['complete']
    cx, cy, s = plan['camera'][-1]
    assert cx + s * 1600 / 2 >= 1590      # right-edge figure stays in frame despite the push


def test_framing_extras_follow_faint_matte_connected_to_a_confident_figure():
    import numpy as np
    from stillstage.prep import framing_extras
    H, W = 300, 400
    a = np.zeros((H, W), np.uint8)
    a[120:280, 250:330] = 220            # confident body
    a[60:120, 260:320] = 70              # faint hair above it (soft edge in newer matting)
    a[20:60, 20:100] = 70                # faint blob with no confident part: not a figure
    keep = np.zeros((H, W), bool); keep[150:280, 20:120] = True
    extras = framing_extras([a], keep, np.zeros((H, W), bool), min_area=0.004)
    assert len(extras) == 1
    x, y, w, h = extras[0]['bbox']
    assert y <= 62 and y + h >= 278


def test_legacy_fake_sessions_are_mutable_with_ort_available(fake_rembg, monkeypatch):
    """Legacy rembg results accept diagnostics without a real ORT graph."""
    from stillstage import prep
    calls=[]
    def forbidden(*args, **kwargs):
        calls.append((args,kwargs))
        raise AssertionError('legacy fixture must not construct ORT options or graph')
    monkeypatch.setitem(sys.modules,'onnxruntime',types.SimpleNamespace(
        SessionOptions=forbidden,InferenceSession=forbidden))
    monkeypatch.delenv('STILLSTAGE_ORT_SPINNING',raising=False)
    sessions=prep._session()
    assert len(sessions)==2 and sessions[0] is not sessions[1]
    assert all(s._stillstage_spin_note=='default kept: rembg new_session has no sess_opts' for s in sessions)
    sessions[0].neutral_probe='mutable'
    assert sessions[0].neutral_probe=='mutable' and not hasattr(sessions[1],'neutral_probe')
    assert calls==[]
