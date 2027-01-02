import pytest
from stillstage import qa


def _keyed(shot, clip, **settings):
    if qa._smear_memo_path(shot, clip, settings.get('threshold', 0.6), (0.25, 0.5, 0.75)) is None:
        pytest.skip('no content key here (decoder identity unavailable): early rows are never reused')


def _patch(monkeypatch, fn, complete=True):
    monkeypatch.setattr(qa, 'smear_row', fn)
    monkeypatch.setattr(qa, '_measured_smear_row', lambda *a, **k: (fn(*a, **k), complete))


def _fake_row(scanned):
    def row(i, s, c, out_dir, threshold=0.6, samples=(0.25, 0.5, 0.75)):
        scanned.append(s['name'])
        return {'shot': s['name'], 'smear_pct': 0.0, 'at': None, 'flag': False}
    return row


def _shots(tmp_path, names):
    shots, clips = [], []
    for n in names:
        src = tmp_path / f'{n}.png'; src.write_bytes(b'still-' + n.encode())
        clip = tmp_path / f'{n}.mp4'; clip.write_bytes(b'clip-' + n.encode())
        shots.append({'name': n, 'frames': 24, 'src': str(src)}); clips.append(str(clip))
    return shots, clips


def test_rows_bound_to_current_content_are_reused(tmp_path, monkeypatch):
    shots, clips = _shots(tmp_path, ['a', 'b', 'c'])
    _keyed(shots[0], clips[0])
    early_scans = []
    _patch(monkeypatch, _fake_row(early_scans))
    early = {i: qa.smear_row_bound(i, shots[i], clips[i], str(tmp_path)) for i in (0, 1)}
    assert all(v is not None for v in early.values())
    scanned = []
    _patch(monkeypatch, _fake_row(scanned))
    rep = qa.smearscan(shots, clips, str(tmp_path), precomputed=early)
    assert scanned == ['c'] and [r['shot'] for r in rep['shots']] == ['a', 'b', 'c']


def test_replaced_clip_bytes_at_the_same_path_are_rescanned(tmp_path, monkeypatch):
    shots, clips = _shots(tmp_path, ['a'])
    _keyed(shots[0], clips[0])
    _patch(monkeypatch, _fake_row([]))
    early = {0: qa.smear_row_bound(0, shots[0], clips[0], str(tmp_path))}
    with open(clips[0], 'wb') as fh:
        fh.write(b'a different render at the same path')
    scanned = []
    _patch(monkeypatch, _fake_row(scanned))
    qa.smearscan(shots, clips, str(tmp_path), precomputed=early)
    assert scanned == ['a']


def test_rows_measured_with_other_settings_are_rescanned(tmp_path, monkeypatch):
    shots, clips = _shots(tmp_path, ['a'])
    _keyed(shots[0], clips[0], threshold=0.9)
    _patch(monkeypatch, _fake_row([]))
    early = {0: qa.smear_row_bound(0, shots[0], clips[0], str(tmp_path), threshold=0.9)}
    scanned = []
    _patch(monkeypatch, _fake_row(scanned))
    qa.smearscan(shots, clips, str(tmp_path), precomputed=early)   # default threshold 0.6
    assert scanned == ['a']


def test_a_clip_changed_during_its_early_scan_is_not_bound(tmp_path, monkeypatch):
    shots, clips = _shots(tmp_path, ['a'])
    def changing(i, s, c, *a, **k):
        with open(c, 'wb') as fh:
            fh.write(b'rewritten mid-scan')
        return {'shot': s['name'], 'smear_pct': 0.0, 'at': None, 'flag': False}
    _patch(monkeypatch, changing)
    assert qa.smear_row_bound(0, shots[0], clips[0], str(tmp_path)) is None


def test_without_early_rows_every_still_is_scanned(tmp_path, monkeypatch):
    scanned = []
    _patch(monkeypatch, _fake_row(scanned))
    shots = [{'name': 'a', 'frames': 24}, {'name': 'x', 'frames': 24, 'kind': 'clip'}]
    qa.smearscan(shots, ['a.mp4', 'x.mp4'], str(tmp_path))
    assert scanned == ['a']


def test_an_incomplete_early_scan_is_never_bound(tmp_path, monkeypatch):
    # A missing or non-finite sample gives an unflagged zero row; it must not stand in for the real scan.
    shots, clips = _shots(tmp_path, ['a'])
    _keyed(shots[0], clips[0])
    _patch(monkeypatch, _fake_row([]), complete=False)
    assert qa.smear_row_bound(0, shots[0], clips[0], str(tmp_path)) is None


def test_completeness_comes_from_measurement_not_from_the_row(tmp_path, monkeypatch):
    import numpy as np
    shots, clips = _shots(tmp_path, ['a'])
    monkeypatch.setattr(qa, '_read_smear_memo', lambda *a: None)
    monkeypatch.setattr(qa, '_write_smear_memo', lambda *a: None)
    import cv2
    monkeypatch.setattr(cv2, 'imread', lambda p: np.zeros((8, 8, 3), np.uint8))
    frame = np.zeros((8, 8, 3), np.uint8)
    for grabbed, scores, expected in (({6: frame, 12: frame, 18: frame}, [0.0, 0.0, 0.0], True),   # all measured
                                      ({6: frame, 18: frame}, [0.0, 0.0], False),                   # one missing
                                      ({6: frame, 12: frame, 18: frame}, [0.0, float('nan'), 0.0], False)):
        it = iter(scores)
        monkeypatch.setattr(qa, '_frames', lambda c, idx, g=grabbed: g)
        monkeypatch.setattr(qa, 'smear_score', lambda src, f: (next(it), np.zeros((1, 1), bool)))
        row, complete = qa._measured_smear_row(0, shots[0], clips[0], str(tmp_path))
        assert complete is expected and row['flag'] is False
