import pytest
from stillstage.presets import actor_rect, camera_path, framing_diagnostic, ASPECT
from stillstage.motion import build_plan


def actor(box, prop=False):
    x, y, w, h = box
    return {'bbox': box, 'base': [x + w / 2, y + h], 'area': w * h,
            'prop': prop, 'png': 'neutral.png'}


def contained(path, actors, motion=None, W=1920, H=1080):
    assert framing_diagnostic(W, H, actors, path, motion)['complete']
    for cx, cy, s in path:
        assert 0 <= cx - s * W / 2 + 1e-6
        assert cx + s * W / 2 <= W + 1e-6
        assert 0 <= cy - s * W / ASPECT / 2 + 1e-6
        assert cy + s * W / ASPECT / 2 <= H + 1e-6


@pytest.mark.parametrize('box', [[790, 15, 300, 1050], [10, 250, 1880, 600], [20, 40, 250, 1000]])
def test_feet_and_sides(box):
    actors = [actor(box)]
    contained(camera_path(1920, 1080, actors, 'pushR', 49), actors)


def test_motion_extrema_and_clock():
    actors = [actor([30, 100, 280, 850])]
    states = [[(r, 1.02, 1.01, dx) for r, dx in [(0, 0), (2, 35), (-2, 100)]]]
    path = camera_path(1920, 1080, actors, 'panL', 3, motion=states)
    assert len(path) == 3
    contained(path, actors, states)
    assert path == camera_path(1920, 1080, actors, 'panL', 3, motion=states)


def test_props_ignored():
    person = actor([700, 250, 300, 600])
    assert camera_path(1920, 1080, [person], 'push', 4) == camera_path(
        1920, 1080, [person, actor([-500, -500, 3000, 3000], True)], 'push', 4)


def test_portrait_cannot_claim_full_figure():
    actors = [actor([200, 0, 500, 1500])]
    path = camera_path(900, 1500, actors, 'push', 5)
    report = framing_diagnostic(900, 1500, actors, path)
    assert not report['complete']
    assert report['unresolved'] == [{'frame': i, 'actors': [0]} for i in range(5)]
    for cx, cy, s in path:
        assert cx - s * 900 / 2 >= -1e-6
        assert cy - s * 900 / ASPECT / 2 >= -1e-6
        assert cy + s * 900 / ASPECT / 2 <= 1500 + 1e-6


def test_source_transform_and_head_selection():
    a = actor([10, 20, 20, 40])
    assert actor_rect(a, (0, 1, 1, 0)) == (10, 20, 30, 60)
    assert actor_rect(a, (0, 1, 1, 0), .25) == (10, 20, 30, 30)
    assert actor_rect(a, (90, 1, 1, 5)) == pytest.approx((-15, 50, 25, 70))


def test_plan_contains_render_motion_and_intact_fallback(tmp_path):
    a = actor([600, 100, 300, 850])
    scene = {'W': 1920, 'H': 1080, 'actors': [a]}
    plan = build_plan(scene, str(tmp_path), 13, str(tmp_path / 'neutral.mp4'))
    assert plan['framing_motion'] == plan['motion']
    assert plan['framing_actors'] == [a]
    assert len(plan['camera']) == 13
    scene.update(actors=[], framing_actors=[a])
    fallback = build_plan(scene, str(tmp_path), 13, str(tmp_path / 'neutral.mp4'))
    assert fallback['actors'] == fallback['motion'] == []
    assert fallback['framing_motion'] == [[(0, 1, 1, 0)] * 13]
    assert fallback['framing']['complete']


def test_moving_union_larger_than_view_uses_feasible_per_frame_fit():
    actors = [actor([100, 100, 300, 500])]
    states = [[(0, 1, 1, -100), (0, 1, 1, 1520)]]
    path = camera_path(1920, 1080, actors, 'push', 2, motion=states)
    contained(path, actors, states)


def test_motion_beyond_source_is_reported_without_outside_crop():
    actors = [actor([0, 100, 300, 700])]
    states = [[(0, 1, 1, -20)]]
    path = camera_path(1920, 1080, actors, 'push', 1, motion=states)
    assert framing_diagnostic(1920, 1080, actors, path, states)['unresolved'] == [
        {'frame': 0, 'actors': [0]}]
    cx, cy, s = path[0]
    assert cx - s * 1920 / 2 >= -1e-6


@pytest.mark.parametrize('actors', [[], [actor([0, 0, 1920, 1080], True)]])
def test_unknown_segmentation_preserves_source_and_reports_insufficient(actors):
    path = camera_path(1920, 1080, actors, 'pushL', 12)
    assert path == [(960, 540, 1)] * 12
    report = framing_diagnostic(1920, 1080, actors, path)
    assert not report['complete']
    assert not report['metadata_sufficient']
    assert report['reason'] == 'no_non_prop_actor_bounds'
    assert report['unresolved'] == []


def test_unknown_portrait_uses_maximum_source_bounded_view():
    path = camera_path(900, 1500, [], 'push', 3)
    assert path == [(450, 750, 1)] * 3
    assert not framing_diagnostic(900, 1500, [], path)['complete']


def test_explicit_head_outside_body_included_in_camera():
    a = actor([800, 200, 300, 600])
    a['heads'] = [[10, 20, 150, 150]]
    path = camera_path(1920, 1080, [a], 'pushR', 5)
    report = framing_diagnostic(1920, 1080, [a], path)
    assert report['heads']['complete']
    assert all(cx - s * 1920 / 2 <= 10 for cx, cy, s in path)


@pytest.mark.parametrize('heads', [None, [], [[1, 2, -3, 4]], [[0, float('nan'), 2, 3]], [[True, 0, 2, 3]]])
def test_head_metadata_unknown_does_not_clear_heads(heads):
    a = actor([700, 200, 200, 600])
    a['heads'] = heads
    path = camera_path(1920, 1080, [a], 'push', 1)
    report = framing_diagnostic(1920, 1080, [a], path)
    assert report['complete']
    assert not report['heads']['complete']
    assert report['heads']['unknown'] == [{'frame': 0, 'actors': [0]}]
