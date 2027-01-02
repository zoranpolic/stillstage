import json

import stillstage.cut
from stillstage.cli import main


def test_cut_keeps_json_on_stdout_and_adds_a_summary_on_stderr(monkeypatch, capsys):
    report = {'shots': 3, 'frames': 312, 'clock_ok': True, 'dark_top_frames': [], 'dark_bottom_frames': [],
              'total_s': 9.87, 'out': 'out/first-cut.mp4', 'review_sheet': 'out/review-first.jpg'}
    monkeypatch.setattr(stillstage.cut, 'cut', lambda *a, **k: report)
    assert main(['cut', 'shots.json', 'out']) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == report
    assert '3 shots, 312 frames, clock ok, edges ok, 9.9 s -> out/first-cut.mp4' in captured.err
    assert 'review first: out/review-first.jpg' in captured.err
