"""Public talking cut integration using the existing neutral procedural fixture."""
import json
import os
from pathlib import Path
import shutil

import pytest

from stillstage import cut, prep
from test_talking import fixture


def test_talking_uses_public_join_captions_and_qa(tmp_path, monkeypatch):
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        pytest.skip('ffmpeg and ffprobe required')
    root = Path(os.environ.get('STILLSTAGE_DIAGNOSTIC_DIR', tmp_path))
    root.mkdir(parents=True, exist_ok=True)
    source = root / 'neutral.png'
    fixture().convert('RGB').save(source)
    original = source.read_bytes()
    (root / 'poses.json').write_text(json.dumps({'fps': 24, 'poses': ['REST', 'AI', 'E', 'O'] * 3}))
    shots = [{'kind': 'talking', 'name': name, 'src': 'neutral.png', 'poses': 'poses.json',
              'mouth_box': [20, 25, 30, 20], 'frames': 12} for name in ['first', 'second']]
    spec = {'fps': 24, 'expected_frames': 24, 'shots': shots,
            'captions': [{'start': 0, 'end': 12, 'text': 'Neutral diagnostic'}]}
    path = root / 'shots.json'
    path.write_text(json.dumps(spec))
    monkeypatch.setattr(prep, '_session', lambda *a: pytest.fail('talking cut loaded a cutout model'))
    report = cut.cut(str(path), str(root / 'cut'), workers=1, res=180)
    assert report['clock_ok'] and report['encoded_frames'] == 24
    assert not report['dark_top_frames'] and not report['dark_bottom_frames']
    assert len(report['shot_timings']) == 2 and report['caption_layout']
    assert report['smear_flagged'] == []
    assert source.read_bytes() == original
    assert (root / 'cut' / 'clips' / '000-first.mp4').is_file()
    assert (root / 'cut' / 'clips' / '001-second.mp4').is_file()
