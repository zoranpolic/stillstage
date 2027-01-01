import json

import pytest

from stillstage import qa, util


def test_pixel_library_versions_are_real():
    versions = util.pixel_library_versions()
    assert isinstance(versions['numpy'], str) and versions['numpy'] != 'unknown'


def _setup(tmp_path, monkeypatch, scores):
    src = tmp_path/'still.png'; src.write_bytes(b'still')
    clip = tmp_path/'clip.mp4'; clip.write_bytes(b'clip')
    calls = []
    monkeypatch.setattr(qa, '_decoder_identity', lambda: ['ffmpeg', 'test decoder', 1, 1])
    monkeypatch.setattr(qa, '_frames', lambda c, ns: {n: object() for n in ns})
    def score(src_img, frame):
        calls.append(1)
        return scores[(len(calls) - 1) % len(scores)], None
    monkeypatch.setattr(qa, 'smear_score', score)
    cv2 = pytest.importorskip('cv2')
    monkeypatch.setattr(cv2, 'imread', lambda p: object())
    return [{'name': 'x', 'src': str(src), 'frames': 24}], [str(clip)], calls


def test_unflagged_result_is_reused(tmp_path, monkeypatch):
    shots, clips, calls = _setup(tmp_path, monkeypatch, [0.1, 0.3, 0.2])
    first = qa.smearscan(shots, clips, str(tmp_path/'a'))
    assert len(calls) == 3 and first['shots'][0]['smear_pct'] == 0.3
    again = qa.smearscan(shots, clips, str(tmp_path/'b'))
    assert len(calls) == 3 and again['shots'][0]['reused'] is True
    assert {k: again['shots'][0][k] for k in ('shot', 'smear_pct', 'at', 'flag')} == \
           {k: first['shots'][0][k] for k in ('shot', 'smear_pct', 'at', 'flag')}


def test_changed_clip_is_rescanned(tmp_path, monkeypatch):
    shots, clips, calls = _setup(tmp_path, monkeypatch, [0.1])
    qa.smearscan(shots, clips, str(tmp_path/'a'))
    open(clips[0], 'wb').write(b'other clip')
    qa.smearscan(shots, clips, str(tmp_path/'b'))
    assert len(calls) == 6


def test_flagged_result_is_never_kept(tmp_path, monkeypatch):
    shots, clips, calls = _setup(tmp_path, monkeypatch, [0.0, 5.0, 0.0])
    monkeypatch.setattr(qa.cv2 if hasattr(qa, 'cv2') else __import__('cv2'), 'rectangle', lambda *a, **k: None)
    import numpy as np
    monkeypatch.setattr(qa, 'smear_score', lambda a, b: (calls.append(1) or 5.0, np.zeros((1, 1), bool)))
    monkeypatch.setattr(qa, '_frames', lambda c, ns: {n: np.zeros((8, 8, 3), np.uint8) for n in ns})
    qa.smearscan(shots, clips, str(tmp_path/'a'))
    assert not list(tmp_path.glob('clip.mp4.smear-*'))


@pytest.mark.parametrize('row', [
    {'shot': 'x', 'smear_pct': 0.9, 'at': 0.5, 'flag': False},
    {'shot': 'x', 'smear_pct': 0.1, 'at': 0.5, 'flag': True},
    {'shot': 'y', 'smear_pct': 0.1, 'at': 0.5, 'flag': False},
    {'shot': 'x', 'smear_pct': 0.1, 'at': 0.4, 'flag': False},
    {'shot': 'x', 'smear_pct': 0.1, 'at': None, 'flag': False},
    {'shot': 'x', 'smear_pct': float('nan'), 'at': 0.5, 'flag': False},
    {'shot': 'x', 'smear_pct': '0.1', 'at': 0.5, 'flag': False},
    {'shot': 'x', 'smear_pct': 0.1, 'at': 0.5, 'flag': False, 'extra': 1},
])
def test_invalid_kept_results_are_rescanned(tmp_path, monkeypatch, row):
    shots, clips, calls = _setup(tmp_path, monkeypatch, [0.1])
    qa.smearscan(shots, clips, str(tmp_path/'a'))
    memo = next(tmp_path.glob('clip.mp4.smear-*.json'))
    memo.write_text(json.dumps(row))
    qa.smearscan(shots, clips, str(tmp_path/'b'))
    assert len(calls) == 6


def test_incomplete_scans_are_never_kept(tmp_path, monkeypatch):
    shots, clips, calls = _setup(tmp_path, monkeypatch, [0.1])
    monkeypatch.setattr(qa, '_frames', lambda c, ns: {n: (None if k == 1 else object()) for k, n in enumerate(sorted(ns))})
    qa.smearscan(shots, clips, str(tmp_path/'a'))
    assert not list(tmp_path.glob('clip.mp4.smear-*'))


def test_unmeasured_scores_are_never_kept(tmp_path, monkeypatch):
    shots, clips, calls = _setup(tmp_path, monkeypatch, [0.1])
    monkeypatch.setattr(qa, 'smear_score', lambda a, b: (None, None))
    qa.smearscan(shots, clips, str(tmp_path/'a'))
    assert not list(tmp_path.glob('clip.mp4.smear-*'))


def test_clip_changed_during_scan_is_not_kept(tmp_path, monkeypatch):
    shots, clips, calls = _setup(tmp_path, monkeypatch, [0.1])
    real = qa._frames
    def mutate(c, ns):
        open(c, 'wb').write(b'changed while decoding')
        return {n: object() for n in ns}
    monkeypatch.setattr(qa, '_frames', mutate)
    qa.smearscan(shots, clips, str(tmp_path/'a'))
    assert not list(tmp_path.glob('clip.mp4.smear-*'))


def test_pathlike_clips_are_keyed(tmp_path, monkeypatch):
    shots, clips, calls = _setup(tmp_path, monkeypatch, [0.1])
    qa.smearscan(shots, [tmp_path/'clip.mp4'], str(tmp_path/'a'))
    assert list(tmp_path.glob('clip.mp4.smear-*'))


def test_no_decoder_means_nothing_kept(tmp_path, monkeypatch):
    shots, clips, calls = _setup(tmp_path, monkeypatch, [0.1])
    def missing():
        raise RuntimeError('ffmpeg not found')
    monkeypatch.setattr(qa, '_decoder_identity', missing)
    qa.smearscan(shots, clips, str(tmp_path/'a'))
    assert not list(tmp_path.glob('clip.mp4.smear-*'))


def test_hung_decoder_version_falls_back_unkeyed(tmp_path, monkeypatch):
    import subprocess
    src = tmp_path/'s.png'; src.write_bytes(b's'); clip = tmp_path/'c.mp4'; clip.write_bytes(b'c')
    monkeypatch.setattr(qa, '_DECODER_VERSIONS', {})
    fake = tmp_path/'ffmpeg'; fake.write_bytes(b'fake decoder')   # discovery works without a real ffmpeg
    import shutil
    monkeypatch.setattr(shutil, 'which', lambda name: str(fake))
    seen = {}
    def hang(*a, **kw):
        seen.update(kw)
        raise subprocess.TimeoutExpired(a[0], kw.get('timeout'))
    monkeypatch.setattr(qa.subprocess, 'run', hang)
    assert qa._smear_memo_path({'src': str(src), 'frames': 24}, str(clip), 0.6, (0.25, 0.5, 0.75)) is None
    assert seen.get('timeout') == 5
