"""Opt-in drawn mouth shapes (mouth_mode: drawn) on a neutral procedural face."""
import hashlib
import json
import shutil

import numpy as np
import pytest
from PIL import Image, ImageDraw

from stillstage import drawn_mouth, talking
from stillstage.talking import render_talking, validate_shot

needs_media = pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='needs ffmpeg tools')

SKIN, LINE = (236, 190, 150), (90, 50, 40)
BOX = [60, 90, 80, 40]   # x, y, w, h


def _face(tmp_path):
    im = Image.new('RGB', (200, 160), (120, 180, 230))
    d = ImageDraw.Draw(im)
    d.ellipse((30, 10, 170, 150), fill=SKIN)
    d.arc((75, 85, 125, 115), 20, 160, fill=LINE, width=4)   # a closed smile inside BOX
    path = tmp_path / 'face.png'
    im.save(path)
    return str(path)


def _patch(tmp_path, size=(80, 40), alpha='oval', name='patch.png'):
    w, h = size
    im = Image.new('RGBA', size, SKIN + (0,))
    if alpha == 'oval':
        mask = Image.new('L', size, 0)
        ImageDraw.Draw(mask).ellipse((4, 2, w - 5, h - 3), fill=255)
        im.putalpha(mask)
    elif alpha == 'full':
        im.putalpha(255)
    path = tmp_path / name
    im.save(path)
    return str(path), hashlib.sha256(path.read_bytes()).hexdigest()


def _track(tmp_path, poses):
    path = tmp_path / 'poses.json'
    path.write_text(json.dumps({'fps': 24, 'poses': poses}))
    return str(path)


def _sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def _shot(tmp_path, poses=('REST', 'MBP', 'E', 'AI', 'O'), **extra):
    patch, sha = _patch(tmp_path)
    src = _face(tmp_path)
    return dict({'kind': 'talking', 'name': 'face', 'src': src, 'source_sha256': _sha(src),
                 'poses': _track(tmp_path, list(poses)), 'mouth_box': BOX, 'frames': len(poses),
                 'mouth_mode': 'drawn', 'clean_patch': patch, 'clean_patch_sha256': sha}, **extra)


def _frames(tmp_path, shot):
    track, box = validate_shot(shot)
    render_talking(shot['src'], track, tmp_path / 'frames', box)
    return [np.asarray(Image.open(p)) for p in sorted((tmp_path / 'frames').glob('*.png'))]


def _source(shot):
    return np.asarray(Image.open(shot['src']).convert('RGBA'))


def _mask():
    m = np.zeros((160, 200), bool)
    x, y, w, h = BOX
    im = Image.new('L', (w, h), 0)
    ImageDraw.Draw(im).ellipse((4, 2, w - 5, h - 3), fill=255)
    m[y:y + h, x:x + w] = np.asarray(im) > 0
    return m


def test_default_mode_is_still_the_warp(tmp_path):
    shot = _shot(tmp_path)
    for k in ('mouth_mode', 'clean_patch', 'clean_patch_sha256', 'source_sha256'):
        shot.pop(k)
    track, box = validate_shot(shot)
    assert 'drawn' not in track
    render_talking(shot['src'], track, tmp_path / 'w', box)
    src = Image.open(shot['src']).convert('RGBA')
    for i, pose in enumerate(shot_poses := ['REST', 'MBP', 'E', 'AI', 'O']):
        assert np.array_equal(np.asarray(Image.open(tmp_path / 'w' / f'{i:06d}.png')),
                              np.asarray(talking.warp_frame(src, box, pose)))


def test_rest_and_mbp_are_the_source_exactly(tmp_path):
    shot = _shot(tmp_path)
    frames = _frames(tmp_path, shot)
    assert np.array_equal(frames[0], _source(shot)) and np.array_equal(frames[1], _source(shot))


def test_outside_the_mask_is_exact_in_every_pose(tmp_path):
    shot = _shot(tmp_path)
    src, outside = _source(shot), ~_mask()
    for f in _frames(tmp_path, shot):
        assert np.array_equal(f[outside], src[outside])


def test_active_poses_draw_an_opening_and_remove_the_original_line(tmp_path):
    shot = _shot(tmp_path)
    frames = _frames(tmp_path, shot)
    line = (np.abs(_source(shot)[..., :3].astype(int) - LINE) < 20).all(axis=2) & _mask()
    assert line.sum() > 30   # the fixture really has an original mouth inside the mask
    for f, pose in zip(frames[2:], ['E', 'AI', 'O']):
        rgb = f[..., :3].astype(int)
        inside = (np.abs(rgb - drawn_mouth.DEFAULT_COLORS['inside']) < 20).all(axis=2)
        assert inside.sum() > 20, pose   # an opening is drawn
        x, y, w, h = BOX
        footprint = np.zeros((160, 200), bool)
        footprint[y:y + h, x:x + w] = drawn_mouth.shape_layer(w, h, pose, drawn_mouth.DEFAULT_COLORS)[..., 3] > 0
        survivors = line & ~footprint & (np.abs(rgb - LINE) < 20).all(axis=2)
        assert not survivors.any(), pose   # outside the new shape, the original line is gone


@pytest.mark.parametrize('pose', ['E', 'AI', 'O'])
def test_no_original_mouth_pixels_survive_where_nothing_is_drawn(tmp_path, pose):
    shot = _shot(tmp_path, poses=(pose,))
    f = _frames(tmp_path, shot)[0]
    x, y, w, h = BOX
    layer = drawn_mouth.shape_layer(w, h, pose, drawn_mouth.DEFAULT_COLORS)[..., 3]
    untouched = np.zeros((160, 200), bool)
    untouched[y:y + h, x:x + w] = layer == 0
    inside_clean = untouched & _mask()
    assert (np.abs(f[inside_clean][:, :3].astype(int) - SKIN) <= 1).all()


def test_drawing_is_deterministic_and_never_cumulative(tmp_path):
    frames = _frames(tmp_path, _shot(tmp_path, poses=('AI', 'O', 'AI')))
    assert np.array_equal(frames[0], frames[2])   # each frame starts from the original image


@pytest.mark.parametrize('change,match', [
    ({'clean_patch_sha256': '0' * 64}, 'does not match'),
    ({'clean_patch_sha256': None}, 'needs clean_patch_sha256'),
    ({'clean_patch': None}, 'needs a clean_patch'),
    ({'mouth_mode': 'paint'}, 'mouth_mode must be'),
    ({'mouth_colors': {'line': [1, 2]}}, 'three integers'),
    ({'mouth_colors': {'teeth': [1, 2, 3]}}, 'unknown mouth_colors'),
    ({'mouth_box': [180, 140, 40, 40]}, 'must fit image'),
])
def test_invalid_inputs_fail_before_any_output(tmp_path, change, match):
    shot = dict(_shot(tmp_path), **change)
    with pytest.raises(ValueError, match=match):
        validate_shot(shot)


def test_patch_size_alpha_and_mode_are_checked(tmp_path):
    for kwargs, match in [({'size': (70, 40)}, 'mouth_box is 80x40'), ({'alpha': 'none'}, 'alpha is empty')]:
        patch, sha = _patch(tmp_path, name=f'bad-{match[:5]}.png', **kwargs)
        with pytest.raises(ValueError, match=match):
            validate_shot(_shot(tmp_path, clean_patch=patch, clean_patch_sha256=sha))
    rgb = tmp_path / 'rgb.png'
    Image.new('RGB', (80, 40), SKIN).save(rgb)
    with pytest.raises(ValueError, match='must be an RGBA PNG'):
        validate_shot(_shot(tmp_path, clean_patch=str(rgb), clean_patch_sha256=hashlib.sha256(rgb.read_bytes()).hexdigest()))


def test_track_windows_work_in_drawn_mode(tmp_path):
    shot = _shot(tmp_path, poses=('REST', 'E', 'AI', 'O', 'MBP', 'REST'))
    shot.update(frames=3, poses_start=2)
    track, _ = validate_shot(shot)
    assert track['poses'] == ['AI', 'O', 'MBP'] and 'drawn' in track


@needs_media
def test_drawn_talking_shot_through_a_real_cut(tmp_path):
    from stillstage import cut
    shot = _shot(tmp_path, poses=('REST', 'AI', 'O', 'E', 'MBP', 'AI'))
    spec = tmp_path / 'shots.json'
    spec.write_text(json.dumps({'fps': 24, 'shots': [shot]}))
    report = cut.cut(str(spec), str(tmp_path / 'out'), smear=False, res=180)
    assert report['frames'] == 6 and report['clock_ok']


# --- source binding, binary mask, strength, paths, metadata ---

def test_patch_is_bound_to_the_source_bytes(tmp_path):
    shot = _shot(tmp_path)
    with pytest.raises(ValueError, match='needs source_sha256'):
        validate_shot(dict(shot, source_sha256=None))
    Image.open(shot['src']).transpose(Image.FLIP_LEFT_RIGHT).save(shot['src'])   # same size, different art
    with pytest.raises(ValueError, match='made for another image'):
        validate_shot(shot)


def test_rendered_pixels_are_the_validated_source_not_a_later_file(tmp_path):
    shot = _shot(tmp_path, poses=('REST',))
    track, box = validate_shot(shot)
    before = _source(shot)
    Image.new('RGB', (200, 160), (0, 0, 0)).save(shot['src'])   # replaced after validation
    render_talking(shot['src'], track, tmp_path / 'f', box)
    assert np.array_equal(np.asarray(Image.open(tmp_path / 'f' / '000000.png')), before)


def test_soft_mask_is_refused(tmp_path):
    im = Image.new('RGBA', (80, 40), SKIN + (128,))
    path = tmp_path / 'soft.png'
    im.save(path)
    with pytest.raises(ValueError, match='alpha must be 0 or 255'):
        validate_shot(_shot(tmp_path, clean_patch=str(path), clean_patch_sha256=_sha(path)))


@pytest.mark.parametrize('strength', [0, 0.5, 1.0, True, 'x'])
def test_strength_is_refused_in_drawn_mode(tmp_path, strength):
    with pytest.raises(ValueError, match='warp only'):
        validate_shot(_shot(tmp_path, strength=strength))


def test_drawn_metadata_says_what_it_is(tmp_path):
    shot = _shot(tmp_path, poses=('AI',))
    track, box = validate_shot(shot)
    info = render_talking(shot['src'], track, tmp_path / 'f', box)
    assert info['mode'] == 'drawn' and info['source_sha256'] == shot['source_sha256']
    assert info['clean_patch_sha256'] == shot['clean_patch_sha256']
    text = ' '.join(info['limitations'])
    assert 'new illustrated pixels' in text and 'not verified' in text and 'source-pixel warp' not in text


def test_warp_metadata_is_unchanged(tmp_path):
    shot = _shot(tmp_path, poses=('AI',))
    for k in ('mouth_mode', 'clean_patch', 'clean_patch_sha256', 'source_sha256'):
        shot.pop(k)
    track, box = validate_shot(shot)
    info = render_talking(shot['src'], track, tmp_path / 'f', box)
    assert info['mode'] == 'warp' and info['limitations'][0].startswith('small source-pixel warp only')


def test_relative_clean_patch_resolves_from_the_shot_list(tmp_path, monkeypatch):
    from stillstage import cut
    shot = _shot(tmp_path)
    shot['clean_patch'] = 'patch.png'
    (tmp_path / 'shots.json').write_text(json.dumps({'fps': 24, 'shots': [shot]}))
    monkeypatch.chdir('/')
    spec = cut.load_spec(str(tmp_path / 'shots.json'))
    assert spec['shots'][0]['clean_patch'] == str(tmp_path / 'patch.png')
    cut.validate(spec)


def test_watch_fingerprint_follows_the_patch_and_guards_the_output(tmp_path):
    from stillstage import watch
    shot = _shot(tmp_path)
    spec = tmp_path / 'shots.json'
    spec.write_text(json.dumps({'fps': 24, 'shots': [shot]}))
    before = watch.fingerprint(str(spec), str(tmp_path / 'preview'))
    im = Image.open(shot['clean_patch'])
    im.putpixel((10, 10), (1, 2, 3, 255))
    im.save(shot['clean_patch'])
    shot['clean_patch_sha256'] = _sha(shot['clean_patch'])
    spec.write_text(json.dumps({'fps': 24, 'shots': [shot]}))
    assert watch.fingerprint(str(spec), str(tmp_path / 'preview')) != before
    inside = tmp_path / 'preview' / 'patch.png'
    inside.parent.mkdir()
    inside.write_bytes(open(shot['clean_patch'], 'rb').read())
    spec.write_text(json.dumps({'fps': 24, 'shots': [dict(shot, clean_patch=str(inside))]}))
    with pytest.raises(ValueError, match='watched inputs must be outside'):
        watch.fingerprint(str(spec), str(tmp_path / 'preview'))   # only the patch lies inside the output


# --- mouth_smile: upturned corners for smiling characters ---

def test_smile_zero_is_the_straight_shape():
    colors = drawn_mouth.DEFAULT_COLORS
    assert np.array_equal(drawn_mouth.shape_layer(80, 40, 'AI', colors, 0.),
                          drawn_mouth.shape_layer(80, 40, 'AI', colors))


def test_smile_lifts_the_corners_not_the_centre():
    colors = drawn_mouth.DEFAULT_COLORS
    flat = drawn_mouth.shape_layer(80, 40, 'E', colors)[..., 3]
    bent = drawn_mouth.shape_layer(80, 40, 'E', colors, 1.)[..., 3]
    def top(a, cols):
        rows = np.nonzero(a[:, cols].max(axis=1) > 128)[0]
        return rows.min()
    centre, corner = slice(38, 42), slice(20, 24)
    assert abs(top(bent, centre) - top(flat, centre)) <= 1
    assert top(bent, corner) < top(flat, corner) - 2


@pytest.mark.parametrize('smile', [-0.1, 1.5, True, 'x', None])
def test_smile_must_be_a_number_from_0_to_1(tmp_path, smile):
    with pytest.raises(ValueError, match='mouth_smile'):
        validate_shot(_shot(tmp_path, mouth_smile=smile))


def test_smile_is_accepted_and_rendered(tmp_path):
    shot = _shot(tmp_path, poses=('E',), mouth_smile=0.6)
    track, box = validate_shot(shot)
    render_talking(shot['src'], track, tmp_path / 'f', box)
    straight = _shot(tmp_path, poses=('E',))
    t2, _ = validate_shot(straight)
    render_talking(straight['src'], t2, tmp_path / 'g', box)
    a = np.asarray(Image.open(tmp_path / 'f' / '000000.png'))
    b = np.asarray(Image.open(tmp_path / 'g' / '000000.png'))
    assert not np.array_equal(a, b)


@pytest.mark.parametrize('key', ['clean_patch', 'clean_patch_sha256', 'mouth_colors', 'mouth_smile'])
def test_drawn_only_settings_are_refused_in_warp_mode(tmp_path, key):
    shot = _shot(tmp_path)
    value = shot.get(key, 0.5)
    for k in ('mouth_mode', 'clean_patch', 'clean_patch_sha256', 'source_sha256'):
        shot.pop(k)
    shot[key] = value if key != 'mouth_colors' else {'line': [0, 0, 0]}
    with pytest.raises(ValueError, match='only apply to mouth_mode "drawn"'):
        validate_shot(shot)
