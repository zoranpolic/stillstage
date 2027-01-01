import json
import pytest
from stillstage.presets import choose_preset, PRESETS
from stillstage.motion import build_plan
from stillstage.backends import LocalBackend


def actor(box, prop=False):
    x, y, w, h = box
    return {'bbox': box, 'base': [x + w / 2, y + h], 'area': w * h,
            'prop': prop, 'png': 'neutral.png'}


@pytest.mark.parametrize('boxes,expected,reason', [
    ([[850, 200, 200, 500]], 'push', 'push_into_centered_group'),
    ([[150, 200, 200, 500]], 'panR', 'pan_toward_open_side'),
    ([[1500, 200, 200, 500]], 'panL', 'pan_toward_open_side'),
    ([[200, 200, 200, 500], [1300, 200, 200, 500]], 'push', 'push_into_centered_group'),
    ([[100, 200, 200, 500], [1300, 200, 500, 500]], 'pushR', 'push_toward_faces'),
    ([[100, 200, 1750, 500]], 'pull', 'reveal_wide_centered_group'),
    ([[700, 0, 500, 1000]], 'push', 'push_into_centered_group'),
    ([], 'hold', 'no_non_prop_actor_bounds'),
])
def test_composition(boxes, expected, reason):
    choice = choose_preset(1920, 1080, [actor(b) for b in boxes])
    assert choice == choose_preset(1920, 1080, [actor(b) for b in boxes])
    assert choice['preset'] == expected
    assert choice['reason'] == reason
    assert choice['mode'] == 'auto'
    assert choice['uncertainty']


def test_props_do_not_count_as_figures():
    prop = actor([0, 0, 1920, 1080], True)
    assert choose_preset(1920, 1080, [prop])['preset'] == 'hold'
    a = actor([850, 200, 200, 500])
    assert choose_preset(1920, 1080, [a, prop]) == choose_preset(1920, 1080, [a])


@pytest.mark.parametrize('preset', PRESETS)
def test_explicit_presets_preserved(preset, tmp_path):
    scene = {'W': 1920, 'H': 1080, 'actors': [actor([100, 100, 200, 500])]}
    plan = build_plan(scene, str(tmp_path), 5, str(tmp_path / 'out.mp4'), preset)
    assert plan['preset_choice'] == {'preset': preset, 'mode': 'explicit',
                                     'reason': 'requested', 'uncertainty': None}


@pytest.mark.parametrize('preset', ['', 'unknown', False])
def test_invalid_explicit_is_not_auto(preset):
    with pytest.raises(ValueError, match='unknown preset'):
        choose_preset(1920, 1080, [], preset)


@pytest.mark.parametrize('box', [[0, 0, 0, 40], [0, 0, float('nan'), 10],
                                 [-1, 0, 10, 20], [0, 0, 2000, 20], [1, 2, 3]])
def test_invalid_bounds_choose_hold(box):
    assert choose_preset(1920, 1080, [{'bbox': box}])['reason'] == 'invalid_actor_bounds'


def test_original_fallback_uses_framing_bounds(tmp_path):
    scene = {'W': 1920, 'H': 1080, 'actors': [],
             'framing_actors': [actor([150, 200, 200, 500])]}
    plan = build_plan(scene, str(tmp_path), 5, str(tmp_path / 'out.mp4'))
    assert plan['preset_choice']['preset'] == 'panR'
    assert plan['actors'] == []
    assert len(plan['camera']) == 5


def test_backend_records_choice_in_risk_report(tmp_path, monkeypatch):
    directory = tmp_path / 'layers'
    directory.mkdir()
    (directory / 'scene.json').write_text(json.dumps({'W': 1920, 'H': 1080,
        'actors': [actor([850, 200, 200, 500])]}))
    (directory / 'plate.png').write_bytes(b'fixture')
    (tmp_path / 'clips').mkdir()
    monkeypatch.setattr('stillstage.backends.motion.render_shot', lambda *a: __import__('pathlib').Path(a[2]).write_bytes(b'clip'))
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'neutral.png').write_bytes(b'fixture')   # every render now binds its actor layers' bytes
    backend = LocalBackend()
    shot = {'name': 'neutral', 'src': str(directory / 'plate.png'), 'frames': 5, 'safe': False}
    backend._render_one(0, shot, str(directory), str(tmp_path), 24, 1080)
    assert backend.risk_report()[0]['preset_choice']['preset'] == 'push'
    assert backend.risk_report()[0]['preset_choice']['mode'] == 'auto'


@pytest.mark.parametrize('x,direction', [(150, 1), (1500, -1)])
def test_auto_pan_camera_moves_toward_open_side(tmp_path, x, direction):
    scene = {'W': 1920, 'H': 1080, 'actors': [actor([x, 250, 200, 450])]}
    plan = build_plan(scene, str(tmp_path), 25, str(tmp_path / 'out.mp4'))
    assert (plan['camera'][-1][0] - plan['camera'][0][0]) * direction > 0
    assert plan['framing']['complete']


def test_unknown_default_camera_is_conservative(tmp_path):
    plan = build_plan({'W': 1920, 'H': 1080, 'actors': []}, str(tmp_path),
                      5, str(tmp_path / 'out.mp4'))
    assert plan['preset_choice']['preset'] == 'hold'
    assert plan['preset_choice']['uncertainty']
    assert plan['camera'] == [(960, 540, 1)] * 5
    assert not plan['framing']['complete']
