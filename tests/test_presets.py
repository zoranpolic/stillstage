import pytest
from stillstage.presets import PRESETS, camera_path, actor_motion, ASPECT


@pytest.mark.parametrize('preset', sorted(PRESETS))
@pytest.mark.parametrize('W,H', [(1920, 1080), (1752, 897), (1678, 937), (2752, 1536), (1200, 1200)])
def test_camera_never_leaves_picture(preset, W, H):
    actors = [{'bbox': [400, 120, 300, 700], 'base': [550, 820], 'area': 150000}]
    for cx, cy, s in camera_path(W, H, actors, preset, 48):
        vw, vh = s * W, s * W / ASPECT
        assert cx - vw / 2 >= -1e-6 and cx + vw / 2 <= W + 1e-6
        assert cy - vh / 2 >= -1e-6 and cy + vh / 2 <= H + 1e-6


def test_heads_stay_in_frame():
    W, H = 1920, 1080
    actors = [{'bbox': [800, 20, 300, 1000], 'base': [950, 1020], 'area': 200000}]
    for cx, cy, s in camera_path(W, H, actors, 'push', 60):
        assert cy - s * W / ASPECT / 2 <= max(0, 20 - 0.03 * H) + 1.5


def test_props_do_not_move():
    a = {'bbox': [0, 0, 900, 200], 'base': [450, 200], 'area': 180000, 'prop': True}
    assert all(r == 0 and sx == 1 and sy == 1 for r, sx, sy, _ in actor_motion(a, 1920, 1080, 30, 24, 'push', 1.0))


def test_unknown_preset():
    with pytest.raises(ValueError):
        camera_path(100, 100, [], 'zoom-to-mars', 10)


def test_actor_motion_amount_scales_all_idle_motion():
    from stillstage.presets import actor_motion
    a = {'bbox': [100, 100, 200, 400], 'base': [200, 500], 'area': 80000}
    full = actor_motion(a, 1600, 900, 48, 24, 'panR', 1.7)
    half = actor_motion(a, 1600, 900, 48, 24, 'panR', 1.7, amount=0.5)
    still = actor_motion(a, 1600, 900, 48, 24, 'panR', 1.7, amount=0.0)
    for (r1, sx1, sy1, d1), (r2, sx2, sy2, d2) in zip(full, half):
        assert abs(r2 - 0.5 * r1) < 1e-9 and abs(d2 - 0.5 * d1) < 1e-9
        assert abs(sy2 - 1) <= abs(sy1 - 1) + 1e-12
    assert all(s == (0.0, 1.0, 1.0, 0.0) or (abs(s[0]) < 1e-12 and abs(s[3]) < 1e-12) for s in still)
