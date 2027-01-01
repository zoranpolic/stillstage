"""Neutral frame-clock and transition-content fixtures, with no model dependency."""
import json
import shutil
import subprocess

import numpy as np
import pytest

from stillstage.assemble import join_exact, validate_transitions


@pytest.mark.parametrize('value', [True, 'dissolve', {}, {'type': 'cut', 'frames': 2},
    {'type': 'dissolve', 'frames': True}, {'type': 'dissolve', 'frames': 1},
    {'type': 'dissolve', 'frames': 2.5}, {'type': 'dip-to-black', 'frames': 2},
    {'type': 'dissolve', 'frames': 2, 'extra': 0}])
def test_invalid_transition(value):
    with pytest.raises(ValueError):
        validate_transitions([None, value], [5, 5])


def test_budget_and_first_boundary():
    with pytest.raises(ValueError, match='preceding'):
        validate_transitions([{'type': 'dissolve', 'frames': 2}], [5])
    with pytest.raises(ValueError, match='budget'):
        validate_transitions([None, {'type': 'dissolve', 'frames': 6}], [5, 5])
    with pytest.raises(ValueError, match='one transition'):
        validate_transitions([None], [5, 5])
    assert validate_transitions([None, 'cut'], [5, 5]) == [('cut', 0), ('cut', 0)]


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='needs ffmpeg tools')
@pytest.mark.parametrize('kind,duration', [('cut', 0), ('dissolve', 4), ('dip-to-black', 5)])
def test_actual_neutral_join(tmp_path, kind, duration):
    parts = []
    for i, color in enumerate(('white', 'red', 'blue')):
        path = tmp_path / f'neutral-{i}.mp4'
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i',
                        f'color={color}:s=64x36:r=24', '-frames:v', '6',
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(path)], check=True)
        parts.append(str(path))
    value = 'cut' if not duration else {'type': kind, 'frames': duration}
    out = str(tmp_path / 'neutral-joined.mp4')
    join_exact(parts, out, res=36, transitions=[None, value, value])
    probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames',
                            '-show_entries', 'stream=nb_read_frames', '-of', 'json', out],
                           check=True, capture_output=True, text=True)
    assert int(json.loads(probe.stdout)['streams'][0]['nb_read_frames']) == 18
    result = subprocess.run(['ffmpeg', '-v', 'error', '-i', out, '-f', 'rawvideo',
                             '-pix_fmt', 'rgb24', '-'], check=True, capture_output=True)
    frames = np.frombuffer(result.stdout, dtype=np.uint8).reshape(18, 36, 64, 3).mean(axis=(1, 2))
    if kind == 'cut':
        default = str(tmp_path / 'neutral-default.mp4')
        join_exact(parts, default, res=36)
        assert (tmp_path / 'neutral-default.mp4').read_bytes() == (tmp_path / 'neutral-joined.mp4').read_bytes()
        invalid_out = tmp_path / 'invalid.mp4'
        with pytest.raises(ValueError, match='budget'):
            join_exact(parts, str(invalid_out), res=36,
                       transitions=[None, {'type': 'dissolve', 'frames': 7}, None])
        assert not invalid_out.exists()
        assert frames[6, 0] > 240 and frames[6, 1] < 10
    else:
        assert np.min(frames[6]) > 240  # previous white endpoint at incoming start
        assert frames[6 + duration - 1, 0] > 240
        assert frames[6 + duration - 1, 1] < 10
    if kind == 'dip-to-black':
        assert np.max(frames[8]) < 10
        assert np.max(frames[14]) < 10
    assert frames[-1, 2] > 240  # final frame survives the last transition


def test_shot_validation_before_render(tmp_path):
    from stillstage.cut import validate
    src = tmp_path / 'neutral.png'
    src.touch()
    shot = {'name': 'neutral', 'kind': 'still', 'src': str(src), 'frames': 5,
            'transition': {'type': 'dissolve', 'frames': 3}}
    with pytest.raises(ValueError, match='preceding'):
        validate({'shots': [shot]})
    validate({'title': {'frames': 2}, 'shots': [shot]})
    shot['transition']['frames'] = 6
    with pytest.raises(ValueError, match='budget'):
        validate({'title': {'frames': 2}, 'shots': [shot]})
