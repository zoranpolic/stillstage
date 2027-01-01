"""Talking shots taking their window of a longer poses track (poses_start / poses_align: film)."""
import json
import os
import shutil

import pytest
from PIL import Image

from stillstage import cut, talking
from stillstage.talking import pose_window, validate_shot

needs_media = pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='needs ffmpeg tools')

POSES = ['REST', 'MBP', 'E', 'AI', 'O']


def _track(tmp_path, n, fps=24, name='song-poses.json'):
    """A track whose pose at frame k is POSES[k % 5], so any window is recognisable."""
    path = tmp_path / name
    path.write_text(json.dumps({'fps': fps, 'poses': [POSES[k % 5] for k in range(n)]}))
    return str(path)


def _face(tmp_path):
    path = tmp_path / 'face.png'
    Image.new('RGB', (320, 180), (180, 120, 90)).save(path)
    return str(path)


def _talking(tmp_path, frames, track, **extra):
    return dict({'kind': 'talking', 'name': 'sing', 'src': _face(tmp_path), 'poses': track,
                 'mouth_box': [140, 100, 40, 20], 'frames': frames}, **extra)


def _expected(start, frames):
    return [POSES[k % 5] for k in range(start, start + frames)]


# --- legacy behaviour is unchanged ---

def test_exact_length_track_still_required_without_window_fields(tmp_path):
    track, _ = validate_shot(_talking(tmp_path, 7, _track(tmp_path, 7)))
    assert track['poses'] == _expected(0, 7)
    with pytest.raises(ValueError, match='poses count must equal shot frames'):
        validate_shot(_talking(tmp_path, 6, _track(tmp_path, 7)))


# --- explicit offset ---

def test_poses_start_selects_the_half_open_window(tmp_path):
    shot = _talking(tmp_path, 6, _track(tmp_path, 40), poses_start=11)
    track, _ = validate_shot(shot)
    assert track['poses'] == _expected(11, 6)
    assert pose_window(shot) == (11, 17)


def test_window_ending_exactly_at_track_end_is_accepted(tmp_path):
    track, _ = validate_shot(_talking(tmp_path, 6, _track(tmp_path, 20), poses_start=14))
    assert track['poses'] == _expected(14, 6)


def test_window_past_track_end_is_refused_not_padded(tmp_path):
    with pytest.raises(ValueError, match='has 20 frames; this shot needs frames 15 to 21'):
        validate_shot(_talking(tmp_path, 6, _track(tmp_path, 20), poses_start=15))


@pytest.mark.parametrize('bad', [-1, True, 2.0, '3', None])
def test_poses_start_must_be_a_nonnegative_integer(tmp_path, bad):
    with pytest.raises(ValueError, match='nonnegative integer'):
        validate_shot(_talking(tmp_path, 6, _track(tmp_path, 40), poses_start=bad))


def test_align_and_start_are_mutually_exclusive(tmp_path):
    shot = _talking(tmp_path, 6, _track(tmp_path, 40), poses_start=0, poses_align='film')
    with pytest.raises(ValueError, match='not both'):
        validate_shot(shot, film_start=0)


def test_unknown_alignment_is_refused(tmp_path):
    with pytest.raises(ValueError, match='poses_align must be "film"'):
        validate_shot(_talking(tmp_path, 6, _track(tmp_path, 40), poses_align='song'), film_start=0)


def test_rig_poses_offset_is_not_an_alias(tmp_path):
    with pytest.raises(ValueError, match='poses count must equal'):
        validate_shot(_talking(tmp_path, 6, _track(tmp_path, 40), poses_offset=3))


@pytest.mark.parametrize('track_fps,ok', [(30, True), (24, False)])
def test_non_24_fps_must_match_exactly(tmp_path, track_fps, ok):
    shot = _talking(tmp_path, 6, _track(tmp_path, 40, fps=track_fps), poses_start=3)
    if ok:
        assert validate_shot(shot, fps=30)[0]['poses'] == _expected(3, 6)
    else:
        with pytest.raises(ValueError, match='fps must equal'):
            validate_shot(shot, fps=30)


# --- film alignment ---

def test_film_alignment_needs_a_cut_context(tmp_path):
    shot = _talking(tmp_path, 6, _track(tmp_path, 40), poses_align='film')
    with pytest.raises(ValueError, match='inside a cut'):
        validate_shot(shot)
    with pytest.raises(ValueError, match='inside a cut'):
        talking.render_shot(shot, str(tmp_path / 'x.mp4'))
    assert not (tmp_path / 'x.mp4').exists()


def test_film_starts_count_title_and_every_earlier_kind():
    spec = {'title': {'frames': 48}, 'shots': [
        {'kind': 'still', 'frames': 30}, {'kind': 'clip', 'frames': 12}, {'kind': 'talking', 'frames': 20},
        {'kind': 'rig', 'frames': 7}, {'kind': 'talking', 'frames': 5}]}
    assert cut.film_starts(spec) == [48, 78, 90, 110, 117]


def test_transitions_do_not_move_film_positions():
    shots = [{'frames': 30}, {'frames': 30, 'transition': {'type': 'dissolve', 'frames': 12}},
             {'frames': 30, 'transition': {'type': 'dip', 'frames': 8}}]
    assert cut.film_starts({'shots': shots}) == [0, 30, 60]


def test_validate_uses_the_film_position(tmp_path):
    track = _track(tmp_path, 200)
    shots = [{'kind': 'still', 'name': 'a', 'src': _face(tmp_path), 'frames': 30}, _talking(tmp_path, 10, track, poses_align='film')]
    spec = {'fps': 24, 'title': {'text': 'T', 'frames': 24}, 'shots': shots}
    cut.validate(spec)
    assert validate_shot(shots[1], film_start=cut.film_starts(spec)[1])[0]['poses'] == _expected(54, 10)


def test_film_aligned_shot_past_the_track_is_refused_by_validate(tmp_path):
    shots = [{'kind': 'still', 'name': 'a', 'src': _face(tmp_path), 'frames': 30}, _talking(tmp_path, 10, _track(tmp_path, 35), poses_align='film')]
    with pytest.raises(ValueError, match='has 35 frames; this shot needs frames 30 to 40'):
        cut.validate({'fps': 24, 'shots': shots})


def test_upstream_title_or_duration_edit_moves_the_window(tmp_path):
    track = _track(tmp_path, 300)
    def window(title, first):
        shots = [{'name': 'a', 'src': _face(tmp_path), 'frames': first}, _talking(tmp_path, 10, track, poses_align='film')]
        spec = {'fps': 24, 'shots': shots, **({'title': {'text': 'T', 'frames': title}} if title else {})}
        return cut._talking_poses(shots, cut.film_starts(spec), {})[0]['window']
    assert window(0, 30) == [30, 40]
    assert window(24, 30) == [54, 64]
    assert window(24, 36) == [60, 70]


# --- through the real cut ---

def _captured(monkeypatch):
    seen = []
    real = talking.render_talking
    def spy(image_path, track, *a, **k):
        seen.append(list(track['poses']))
        return real(image_path, track, *a, **k)
    monkeypatch.setattr(talking, 'render_talking', spy)
    return seen


@needs_media
def test_cut_renders_the_film_window_and_reports_it(tmp_path, monkeypatch):
    seen = _captured(monkeypatch)
    track = _track(tmp_path, 200)
    first = dict(_talking(tmp_path, 12, _track(tmp_path, 12, name='intro.json')), name='intro')   # exact-length, legacy
    shots = [first, _talking(tmp_path, 10, track, poses_align='film')]
    spec = tmp_path / 'shots.json'
    spec.write_text(json.dumps({'fps': 24, 'title': {'text': 'Song', 'frames': 24}, 'shots': shots}))
    report = cut.cut(str(spec), str(tmp_path / 'out'), smear=False)
    assert report['frames'] == 46 and report['clock_ok']
    assert sorted(seen) == sorted([_expected(0, 12), _expected(36, 10)])
    assert report['talking_poses'][0]['alignment'] == 'exact' and report['talking_poses'][0]['window'] == [0, 12]
    row = report['talking_poses'][1]
    assert row['alignment'] == 'film' and row['film_start'] == 36 and row['window'] == [36, 46]
    assert len(row['track_sha256']) == 64


@needs_media
def test_storyboard_validates_the_same_window_without_animating(tmp_path, monkeypatch):
    monkeypatch.setattr(talking, 'render_shot', lambda *a, **k: pytest.fail('storyboard must not animate the mouth'))
    track = _track(tmp_path, 200)
    shots = [{'name': 'a', 'src': _face(tmp_path), 'frames': 12}, _talking(tmp_path, 10, track, poses_align='film')]
    spec = tmp_path / 'shots.json'
    spec.write_text(json.dumps({'fps': 24, 'shots': shots}))
    report = cut.cut(str(spec), str(tmp_path / 'sb'), storyboard=True)
    assert report['talking_poses'][0]['window'] == [12, 22]
    short = tmp_path / 'short.json'
    short.write_text(json.dumps({'fps': 24, 'shots': [shots[0], _talking(tmp_path, 10, _track(tmp_path, 15, name='s.json'), poses_align='film')]}))
    with pytest.raises(ValueError, match='has 15 frames'):
        cut.cut(str(short), str(tmp_path / 'sb2'), storyboard=True)
    assert not (tmp_path / 'sb2' / 'storyboard-clips').exists()


# --- track identity is the bytes validated ---

def test_validated_track_carries_the_hash_of_the_bytes_read(tmp_path):
    import hashlib
    path = _track(tmp_path, 40)
    track, _ = validate_shot(_talking(tmp_path, 6, path, poses_start=2))
    assert track['sha256'] == hashlib.sha256(open(path, 'rb').read()).hexdigest()


def test_track_replaced_after_validation_is_refused_at_render(tmp_path):
    path = _track(tmp_path, 6)
    shot = _talking(tmp_path, 6, path)
    sha = validate_shot(shot)[0]['sha256']
    open(path, 'w').write(json.dumps({'fps': 24, 'poses': ['AI'] * 6}))
    with pytest.raises(ValueError, match='changed after the cut checked it'):
        validate_shot(shot, expect_sha256=sha)
    with pytest.raises(ValueError, match='changed after the cut checked it'):
        talking.render_shot(shot, str(tmp_path / 'x.mp4'), expect_sha256=sha)
    assert not (tmp_path / 'x.mp4').exists()


def test_report_uses_validation_hashes_not_a_late_read(tmp_path):
    path = _track(tmp_path, 40)
    shots = [_talking(tmp_path, 6, path, poses_start=1)]
    sha = cut.validate({'fps': 24, 'shots': shots})
    open(path, 'w').write(json.dumps({'fps': 24, 'poses': ['AI'] * 40}))   # changed after validation
    row = cut._talking_poses(shots, [0], sha)[0]
    assert row['track_sha256'] == sha[0] and row['window'] == [1, 7]


@needs_media
def test_cut_refuses_a_track_changed_between_validation_and_render(tmp_path, monkeypatch):
    path = _track(tmp_path, 10)
    spec = tmp_path / 'shots.json'
    spec.write_text(json.dumps({'fps': 24, 'shots': [_talking(tmp_path, 10, path)]}))
    real = cut.validate
    def validate_then_swap(s):
        result = real(s)
        open(path, 'w').write(json.dumps({'fps': 24, 'poses': ['O'] * 10}))
        return result
    monkeypatch.setattr(cut, 'validate', validate_then_swap)
    with pytest.raises(ValueError, match='changed after the cut checked it'):
        cut.cut(str(spec), str(tmp_path / 'out'), smear=False)
    assert not (tmp_path / 'out' / 'first-cut.mp4').exists()


@needs_media
def test_storyboard_reports_the_validated_hash(tmp_path):
    import hashlib
    path = _track(tmp_path, 30)
    spec = tmp_path / 'shots.json'
    spec.write_text(json.dumps({'fps': 24, 'shots': [_talking(tmp_path, 10, path, poses_start=5)]}))
    report = cut.cut(str(spec), str(tmp_path / 'sb'), storyboard=True)
    assert report['talking_poses'][0]['track_sha256'] == hashlib.sha256(open(path, 'rb').read()).hexdigest()


@needs_media
def test_second_cut_into_the_same_folder_re_renders_talking_shots(tmp_path, monkeypatch):
    seen = _captured(monkeypatch)
    path = _track(tmp_path, 60)
    shots = [dict(_talking(tmp_path, 12, _track(tmp_path, 12, name='intro.json')), name='intro'),
             _talking(tmp_path, 10, path, poses_align='film')]
    spec = tmp_path / 'shots.json'
    spec.write_text(json.dumps({'fps': 24, 'shots': shots}))
    out = tmp_path / 'out'
    cut.cut(str(spec), str(out), smear=False)
    shots[0]['frames'] = 14
    shots[0]['poses'] = _track(tmp_path, 14, name='intro2.json')
    spec.write_text(json.dumps({'fps': 24, 'shots': shots}))
    report = cut.cut(str(spec), str(out), smear=False, changed=True)
    assert report['frames'] == 24 and report['clock_ok']
    assert seen[-1] in (_expected(14, 10), _expected(0, 14)) and _expected(14, 10) in seen[2:]
    assert report['talking_poses'][1]['window'] == [14, 24]
    assert not [p for p in os.listdir(out / 'clips') if p.startswith('.')]


# --- rebuild output stays in the cut's own parts folder ---

@needs_media
def test_talking_name_cannot_write_outside_the_parts_folder(tmp_path):
    out = tmp_path / 'out'
    (out / 'clips' / '000-..').mkdir(parents=True)
    victim = tmp_path / 'victim.mp4'
    victim.write_bytes(b'keep me')
    shot = dict(_talking(tmp_path, 6, _track(tmp_path, 6)), name='../../../victim')
    spec = tmp_path / 'shots.json'
    spec.write_text(json.dumps({'fps': 24, 'shots': [shot]}))
    with pytest.raises(ValueError, match='would write outside'):
        cut.cut(str(spec), str(out), smear=False)
    assert victim.read_bytes() == b'keep me'


@needs_media
def test_failed_render_leaves_earlier_part_and_no_private_dirs(tmp_path, monkeypatch):
    path = _track(tmp_path, 6)
    spec = tmp_path / 'shots.json'
    spec.write_text(json.dumps({'fps': 24, 'shots': [_talking(tmp_path, 6, path)]}))
    out = tmp_path / 'out'
    cut.cut(str(spec), str(out), smear=False)
    part = out / 'clips' / '000-sing.mp4'
    before = part.read_bytes()
    def boom(*a, **k):
        raise RuntimeError('render failed')
    monkeypatch.setattr(talking, 'render_shot', boom)
    with pytest.raises(RuntimeError, match='render failed'):
        cut.cut(str(spec), str(out), smear=False)
    assert part.read_bytes() == before
    assert not [p for p in os.listdir(out / 'clips') if p.startswith('.')]
