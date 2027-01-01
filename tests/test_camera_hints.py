"""Opt-in storyboard camera-hint labels: a stated request, never evaluated framing."""
import json
import shutil

import numpy as np
import pytest
from PIL import Image

from stillstage import cut, storyboard, watch

needs_media = pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='needs ffmpeg tools')


def _still(path, size, colour=(200, 40, 40)):
    Image.new('RGB', size, colour).save(path)
    return str(path)


def _spec(tmp_path, shots, **extra):
    path = tmp_path / 'shots.json'
    path.write_text(json.dumps(dict({'fps': 24, 'shots': shots}, **extra)))
    return str(path)


@pytest.mark.parametrize('shot,label', [
    ({'kind': 'still', 'preset': 'push'}, 'Requested camera: push \u2014 framing not evaluated'),
    ({'kind': 'still', 'preset': 'full'}, 'Requested camera: full \u2014 framing not evaluated'),
    ({'kind': 'still'}, 'Auto camera: pending actor preparation'),
    ({}, 'Auto camera: pending actor preparation'),
    ({'kind': 'talking'}, 'Talking shot: mouth not animated here'),
    ({'kind': 'clip', 'preset': 'push'}, None),
])
def test_labels_state_the_request_only(shot, label):
    assert storyboard.camera_hint(shot) == label


def test_no_label_keeps_the_existing_frame(tmp_path):
    src = _still(tmp_path / 'a.png', (333, 211))
    a, b = storyboard.compose(src, 540), storyboard.compose(src, 540, None)
    assert a.tobytes() == b.tobytes() and a.size == (960, 540)


@pytest.mark.parametrize('size', [(333, 211), (300, 900), (1600, 400), (961, 541)])
def test_label_band_never_covers_the_picture(tmp_path, size):
    colour = (10, 200, 30)
    src = _still(tmp_path / 'a.png', size, colour)
    frame = np.asarray(storyboard.compose(src, 540, 'Auto camera: pending actor preparation'))
    band = storyboard.hint_band(540)
    assert frame.shape == (540, 960, 3) and band == 45
    top = frame[:band - 1]
    # the band is cream and ink only: no green source pixel reaches it
    assert not ((np.abs(top.astype(int) - colour) < 30).all(axis=2)).any()
    # the whole picture sits below the band, centred in what is left
    green = (np.abs(frame.astype(int) - colour) < 8).all(axis=2)
    rows = np.where(green.any(axis=1))[0]
    assert rows.min() >= band
    assert frame[:band - 1].mean() > 180   # light band: never mistaken for a black edge


def test_camera_hints_need_a_storyboard_before_any_write(tmp_path):
    spec = _spec(tmp_path, [{'name': 'a', 'src': _still(tmp_path / 'a.png', (320, 180)), 'frames': 4}])
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match='storyboard label only'):
        cut.cut(spec, str(out), camera_hints=True)
    assert not out.exists()


def test_unknown_preset_is_refused_before_storyboard_output(tmp_path):
    spec = _spec(tmp_path, [{'name': 'a', 'src': _still(tmp_path / 'a.png', (320, 180)), 'frames': 4, 'preset': 'zoomy'}])
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match="unknown camera preset: a \\('zoomy'\\)"):
        cut.cut(spec, str(out), storyboard=True, camera_hints=True)
    assert not (out / 'storyboard-clips').exists()


def test_watch_refuses_hints_without_storyboard(tmp_path):
    spec = _spec(tmp_path, [{'name': 'a', 'src': _still(tmp_path / 'a.png', (320, 180)), 'frames': 4}])
    with pytest.raises(ValueError, match='camera_hints requires storyboard=True'):
        watch.watch(spec, str(tmp_path / 'w'), camera_hints=True)


@needs_media
def test_hinted_storyboard_reports_labels_font_units_and_clean_edges(tmp_path):
    shots = [{'name': 'a', 'src': _still(tmp_path / 'a.png', (320, 180)), 'frames': 6, 'preset': 'panL'},
             {'name': 'b', 'src': _still(tmp_path / 'b.png', (180, 320), (40, 40, 200)), 'frames': 5}]
    spec = _spec(tmp_path, shots, captions=[{'text': 'Ђура', 'start': 0, 'end': 6}])
    report = cut.cut(spec, str(tmp_path / 'sb'), storyboard=True, camera_hints=True)
    assert report['frames'] == 11 and report['clock_ok']
    assert report['dark_top_frames'] == 0 and report['dark_bottom_frames'] == 0
    hints = report['camera_hints']
    assert hints['framing_evaluated'] is False
    assert [(h['shot'], h['source'], h['requested_preset']) for h in hints['shots']] == [('a', 'explicit', 'panL'), ('b', 'auto', None)]
    kinds = [u['kind'] for u in report['font_coverage']['units']]
    assert kinds.count('camera_hint') == 2 and kinds.count('caption') == 1
    assert not list((tmp_path / 'sb').glob('*.srt'))


@needs_media
def test_plain_storyboard_is_unchanged_and_records_no_hints(tmp_path):
    src = _still(tmp_path / 'a.png', (320, 180))
    report = cut.cut(_spec(tmp_path, [{'name': 'a', 'src': src, 'frames': 4}]), str(tmp_path / 'sb'), storyboard=True)
    assert report['camera_hints'] is None
    frame = Image.open(tmp_path / 'sb' / 'storyboard-clips' / '000-a.png')
    assert frame.tobytes() == storyboard.compose(src, 540).tobytes()


# --- quick records the option ---

def _quick_fakes(tmp_path, monkeypatch):
    from stillstage import plan
    calls = []
    def planning(folder, shots, *args, **kwargs):
        calls.append('plan')
        spec = {'shots': [{}]}
        open(shots, 'w').write(json.dumps(spec))
        return spec
    def cutting(shots, target, **kwargs):
        calls.append(('cut', kwargs))
        open(f'{target}/report.json', 'w').write('{}')
        return {'clock_ok': True, 'dark_top_frames': 0, 'dark_bottom_frames': 0, 'frames': 24, 'total_s': 0.}
    monkeypatch.setattr(plan, 'plan_dir', planning)
    monkeypatch.setattr(cut, 'cut', cutting)
    (tmp_path / 'art').mkdir()
    return calls, str(tmp_path / 'art'), tmp_path / 'out'


@pytest.mark.parametrize('first,second,expected', [(False, True, 2), (True, False, 2), (True, True, 0), (False, False, 0)])
def test_quick_storyboard_follow_on_checks_the_hint_option(tmp_path, monkeypatch, first, second, expected):
    from stillstage import cli
    calls, art, out = _quick_fakes(tmp_path, monkeypatch)
    args = ['quick', art, str(out), '--storyboard']
    assert cli.main(args + (['--camera-hints'] if first else [])) == 0
    original = (out / 'shots.json').read_bytes()
    assert cli.main(args + (['--camera-hints'] if second else [])) == expected
    assert (out / 'shots.json').read_bytes() == original
    assert len(calls) == (2 if expected else 3)
    if expected == 0:
        assert calls[-1][1].get('camera_hints', False) is second


def test_quick_draft_after_a_hinted_storyboard_is_still_a_follow_on(tmp_path, monkeypatch):
    from stillstage import cli
    calls, art, out = _quick_fakes(tmp_path, monkeypatch)
    assert cli.main(['quick', art, str(out), '--storyboard', '--camera-hints']) == 0
    assert json.loads((out / 'quick.json').read_text())['camera_hints'] is True
    assert cli.main(['quick', art, str(out), '--draft']) == 0
    assert calls.count('plan') == 1 and 'camera_hints' not in calls[-1][1]


def test_quick_overwrite_replans_with_a_changed_hint_option(tmp_path, monkeypatch):
    from stillstage import cli
    calls, art, out = _quick_fakes(tmp_path, monkeypatch)
    assert cli.main(['quick', art, str(out), '--storyboard']) == 0
    assert cli.main(['quick', art, str(out), '--storyboard', '--camera-hints', '--overwrite']) == 0
    assert calls.count('plan') == 2 and json.loads((out / 'quick.json').read_text())['camera_hints'] is True


def test_older_quick_json_without_the_key_still_matches(tmp_path, monkeypatch):
    from stillstage import cli
    calls, art, out = _quick_fakes(tmp_path, monkeypatch)
    assert cli.main(['quick', art, str(out), '--storyboard']) == 0
    assert 'camera_hints' not in json.loads((out / 'quick.json').read_text())


# --- label fonts are snapshotted before the first label is drawn ---

def _two_fonts():
    import os
    from stillstage import util
    found = [p for p in util.FONT_CANDIDATES if os.path.isfile(p)]
    distinct = {open(p, 'rb').read()[:4096]: p for p in found}
    return list(distinct.values())[:2]


@needs_media
@pytest.mark.skipif(len(_two_fonts()) < 2, reason='needs two different installed fonts')
def test_font_replaced_after_first_label_is_reported_as_changed(tmp_path, monkeypatch):
    import hashlib
    first, second = _two_fonts()
    chosen = tmp_path / 'chosen.ttf'
    chosen.write_bytes(open(first, 'rb').read())
    painted = hashlib.sha256(chosen.read_bytes()).hexdigest()
    real = storyboard.StoryboardBackend.render_one
    def render_then_swap(self, shot, path, fps, res):
        result = real(self, shot, path, fps, res)
        chosen.write_bytes(open(second, 'rb').read())   # after a label was painted with the first font
        return result
    monkeypatch.setattr(storyboard.StoryboardBackend, 'render_one', render_then_swap)
    shots = [{'name': 'a', 'src': _still(tmp_path / 'a.png', (320, 180)), 'frames': 4, 'preset': 'push'}]
    report = cut.cut(_spec(tmp_path, shots), str(tmp_path / 'sb'), storyboard=True, camera_hints=True,
                     font_path=str(chosen))
    hint = [u for u in report['font_coverage']['units'] if u['kind'] == 'camera_hint'][0]
    assert hint['font_sha256'] == painted   # the bytes the label was drawn with, not the later file
    assert hint['status'] == 'unknown' and 'font_selection_or_bytes_changed_during_cut' in hint['issues']
    assert report['font_coverage']['status'] == 'unknown'


# --- the band holds the measured ink of every label ---

ZAPFINO = next((p for p in ('/System/Library/Fonts/Supplemental/Zapfino.ttf', '/Library/Fonts/Zapfino.ttf')
                if __import__('os').path.isfile(p)), None)


def _ink_outside_band(frame, band, rule):
    """Dark label-ink pixels below the band (the picture area), ignoring the rule itself."""
    below = frame[band:band + 40].astype(int)
    return int(((np.abs(below - (60, 40, 30)) < 40).all(axis=2)).sum())


def test_default_font_keeps_the_default_band():
    band, size = storyboard.hint_layout([storyboard.camera_hint({'preset': 'pushL'}),
                                         storyboard.camera_hint({})], 540)
    assert band == storyboard.hint_band(540) == 45 and size == 27


@pytest.mark.skipif(ZAPFINO is None, reason='needs the Zapfino font')
def test_tall_font_grows_the_band_or_refuses_instead_of_painting_over(tmp_path):
    label = storyboard.camera_hint({'preset': 'push'})
    white = tmp_path / 'w.png'
    Image.new('RGB', (320, 180), (255, 255, 255)).save(white)
    try:
        band, size = storyboard.hint_layout([label], 540, ZAPFINO)
    except ValueError as e:
        assert 'choose another font' in str(e)
        return
    frame = np.asarray(storyboard.compose(str(white), 540, label, ZAPFINO, (band, size)))
    assert band > 45 and _ink_outside_band(frame, band, 2) == 0


def test_a_label_too_wide_even_at_the_smallest_size_is_refused():
    with pytest.raises(ValueError, match='do not fit'):
        storyboard.hint_layout(['Requested camera: ' + 'push ' * 80], 540)


def test_unfit_labels_fail_before_storyboard_output(tmp_path, monkeypatch):
    monkeypatch.setattr(storyboard, 'camera_hint', lambda shot: 'W' * 400)
    spec = _spec(tmp_path, [{'name': 'a', 'src': _still(tmp_path / 'a.png', (320, 180)), 'frames': 4}])
    with pytest.raises(ValueError, match='do not fit'):
        cut.cut(spec, str(tmp_path / 'sb'), storyboard=True, camera_hints=True)
    assert not (tmp_path / 'sb' / 'storyboard-clips').exists()


def test_rule_sits_inside_the_band(tmp_path):
    src = _still(tmp_path / 'a.png', (320, 180), (255, 255, 255))
    band, size = storyboard.hint_layout(['Auto camera: pending actor preparation'], 540)
    frame = np.asarray(storyboard.compose(src, 540, 'Auto camera: pending actor preparation', None, (band, size)))
    assert (frame[band - 1] < 100).all(axis=1).mean() > 0.95   # the rule is the band's last row
    assert frame[band:band + 2, 100:200].min() > 200           # the picture below starts clean


@needs_media
@pytest.mark.skipif(len(_two_fonts()) < 2, reason='needs two different installed fonts')
def test_font_replaced_after_layout_measurement_is_reported_as_changed(tmp_path, monkeypatch):
    import hashlib
    first, second = _two_fonts()
    chosen = tmp_path / 'chosen.ttf'
    chosen.write_bytes(open(first, 'rb').read())
    measured = hashlib.sha256(chosen.read_bytes()).hexdigest()
    real = storyboard.hint_layout
    def measure_then_swap(labels, res, font_path=None):
        layout = real(labels, res, font_path)
        chosen.write_bytes(open(second, 'rb').read())   # after sizing, before any label is painted
        return layout
    monkeypatch.setattr(storyboard, 'hint_layout', measure_then_swap)
    shots = [{'name': 'a', 'src': _still(tmp_path / 'a.png', (320, 180)), 'frames': 4, 'preset': 'push'}]
    report = cut.cut(_spec(tmp_path, shots), str(tmp_path / 'sb'), storyboard=True, camera_hints=True,
                     font_path=str(chosen))
    hint = [u for u in report['font_coverage']['units'] if u['kind'] == 'camera_hint'][0]
    assert hint['font_sha256'] == measured
    assert hint['status'] == 'unknown' and 'font_selection_or_bytes_changed_during_cut' in hint['issues']
