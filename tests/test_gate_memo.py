from stillstage import backends
from test_safe_backend import setup_backend, low_stats


def _run(tmp_path, source, shot=None):
    b = backends.LocalBackend(workers=1)
    b.render_stills([dict({'name': 'x', 'src': str(source), 'frames': 24}, **(shot or {}))], str(tmp_path/'out'))
    return b


def _fake(monkeypatch, result):
    calls = []
    def scan(*a, **kw):
        calls.append(1)
        return dict(result)
    monkeypatch.setattr(backends.qa, 'show_through', scan)
    monkeypatch.setattr(backends.motion, 'render_shot',
                        lambda *args, **kw: __import__('pathlib').Path(args[2]).write_bytes(b'video'))
    return calls


def test_gate_result_is_reused_with_the_same_decision(tmp_path, monkeypatch):
    source, _ = setup_backend(tmp_path, monkeypatch, low_stats())
    calls = _fake(monkeypatch, {'through_pct': 0., 'revealed_pct': 3., 'frame': 0})
    first = _run(tmp_path, source)
    computed = len(calls)
    assert computed >= 2 and first.timings[0]['gate_reused'] is False
    second = _run(tmp_path, source)
    assert len(calls) == computed and second.timings[0]['gate_reused'] is True
    assert second.risks[0] == first.risks[0] and second.contexts[0]['motion_scale'] == first.contexts[0]['motion_scale']


def test_gate_reruns_when_an_input_changes(tmp_path, monkeypatch):
    source, _ = setup_backend(tmp_path, monkeypatch, low_stats())
    calls = _fake(monkeypatch, {'through_pct': 0., 'revealed_pct': 0., 'frame': 0})
    _run(tmp_path, source, {'preset': 'panR'})
    assert len(calls) == 1
    changed = _run(tmp_path, source, {'preset': 'panL'})
    assert len(calls) == 2 and changed.timings[0]['gate_reused'] is False
    again = _run(tmp_path, source, {'preset': 'panL'})
    assert len(calls) == 2 and again.timings[0]['gate_reused'] is True


def test_failed_gate_is_never_kept(tmp_path, monkeypatch):
    source, _ = setup_backend(tmp_path, monkeypatch, low_stats())
    _fake(monkeypatch, {})
    def broken(*a, **kw):
        raise RuntimeError('probe failed')
    monkeypatch.setattr(backends.qa, 'show_through', broken)
    _run(tmp_path, source)
    calls = _fake(monkeypatch, {'through_pct': 0., 'revealed_pct': 0., 'frame': 0})
    later = _run(tmp_path, source)
    assert len(calls) == 1 and later.timings[0]['gate_reused'] is False


def test_unreadable_memo_is_recomputed(tmp_path, monkeypatch):
    source, _ = setup_backend(tmp_path, monkeypatch, low_stats())
    calls = _fake(monkeypatch, {'through_pct': 0., 'revealed_pct': 0., 'frame': 0})
    _run(tmp_path, source)
    memos = list((tmp_path/'out'/'layers').glob('*/gate-*.json'))
    assert len(memos) == 1
    memos[0].write_text('{broken')
    later = _run(tmp_path, source)
    assert len(calls) == 2 and later.timings[0]['gate_reused'] is False
    replaced = _run(tmp_path, source)
    assert len(calls) == 2 and replaced.timings[0]['gate_reused'] is True


def test_gate_key_covers_the_renderer_and_pixel_libraries(tmp_path, monkeypatch):
    import os
    from stillstage import fast2d, qa
    code = backends._package_code_identity()
    for module in (fast2d, qa, backends.motion, backends.presets, backends.risk, backends):
        assert os.path.basename(module.__file__) in code
    assert set(backends._pixel_library_versions()) == {'numpy', 'cv2', 'PIL'}
    source, _ = setup_backend(tmp_path, monkeypatch, low_stats())
    calls = _fake(monkeypatch, {'through_pct': 0., 'revealed_pct': 0., 'frame': 0})
    _run(tmp_path, source)
    real = backends._package_code_identity
    monkeypatch.setattr(backends, '_package_code_identity', lambda: dict(real(), **{'fast2d.py': 'changed'}))
    again = _run(tmp_path, source)
    assert len(calls) == 2 and again.timings[0]['gate_reused'] is False
    monkeypatch.setattr(backends, '_package_code_identity', real)
    monkeypatch.setattr(backends, '_pixel_library_versions', lambda: {'numpy': 'other', 'cv2': None, 'PIL': None})
    third = _run(tmp_path, source)
    assert len(calls) == 3 and third.timings[0]['gate_reused'] is False


import json as _json
import math as _math
import pytest as _pytest


@_pytest.mark.parametrize('memo', [
    {'decision': []},
    {'through': None, 'motion_scale': '0.6', 'gated': False},
    {'through': None, 'motion_scale': _math.nan, 'gated': False},
    {'through': None, 'motion_scale': -1, 'gated': False},
    {'through': None, 'motion_scale': 5, 'gated': False},
    {'through': None, 'motion_scale': 0.5, 'gated': False},
    {'through': [1, 2], 'motion_scale': 1.0, 'gated': False},
    {'through': {'through_pct': _math.inf, 'revealed_pct': 0, 'frame': 0}, 'motion_scale': 1.0, 'gated': False},
    {'through': {'through_pct': 0, 'revealed_pct': 0, 'frame': -1}, 'motion_scale': 1.0, 'gated': False},
    {'through': {'through_pct': 0, 'revealed_pct': 0, 'frame': 0, 'extra': 1}, 'motion_scale': 1.0, 'gated': False},
    {'through': None, 'motion_scale': 1.0, 'gated': True},
    {'through': None, 'motion_scale': 1.0, 'gated': 'yes'},
])
def test_invalid_memos_are_recomputed_and_replaced(tmp_path, monkeypatch, memo):
    source, _ = setup_backend(tmp_path, monkeypatch, low_stats())
    calls = _fake(monkeypatch, {'through_pct': 0., 'revealed_pct': 0., 'frame': 0})
    first = _run(tmp_path, source)
    path = next((tmp_path/'out'/'layers').glob('*/gate-*.json'))
    path.write_text(_json.dumps(memo))   # json writes NaN/Infinity tokens, which load back as floats
    later = _run(tmp_path, source)
    assert len(calls) == 2 and later.timings[0]['gate_reused'] is False
    assert later.risks[0] == first.risks[0]
    assert _run(tmp_path, source).timings[0]['gate_reused'] is True


def test_gated_memo_rebuilds_the_camera_only_decision(tmp_path, monkeypatch):
    source, _ = setup_backend(tmp_path, monkeypatch, low_stats())
    calls = _fake(monkeypatch, {'through_pct': 5., 'revealed_pct': 0., 'frame': 3})
    first = _run(tmp_path, source)
    assert 'show_through' in first.risks[0]['reasons']
    second = _run(tmp_path, source)
    assert len(calls) == 1 and second.timings[0]['gate_reused'] is True and second.risks[0] == first.risks[0]


def test_memo_write_failure_keeps_the_render(tmp_path, monkeypatch):
    source, _ = setup_backend(tmp_path, monkeypatch, low_stats())
    calls = _fake(monkeypatch, {'through_pct': 0., 'revealed_pct': 3., 'frame': 0})
    real_open = open
    def guarded(path, *a, **kw):
        if 'gate-' in str(path) and '.tmp-' in str(path):
            raise PermissionError('read-only')
        return real_open(path, *a, **kw)
    monkeypatch.setattr('builtins.open', guarded)
    b = _run(tmp_path, source)
    assert b.risks[0]['motion_scale'] is not None and 'PermissionError' in b.timings[0]['gate_memo_error']
    assert not list((tmp_path/'out'/'layers').glob('*/gate-*'))


@_pytest.mark.parametrize('memo', [
    {'through': None, 'motion_scale': 1.0},
    {'through': {'through_pct': 5., 'revealed_pct': 0., 'frame': 0}, 'motion_scale': 1.0, 'gated': False},
    {'through': {'through_pct': 0., 'revealed_pct': 3., 'frame': 0}, 'motion_scale': 1.0},
    {'through': {'through_pct': 0., 'revealed_pct': 0., 'frame': 0}, 'motion_scale': 0.6},
    {'through': {'through_pct': 0., 'revealed_pct': 0., 'frame': 0, 'undamped_revealed_pct': 3.}, 'motion_scale': 1.0},
    {'through': {'through_pct': 0., 'revealed_pct': 0., 'frame': 0, 'undamped_revealed_pct': 0.5}, 'motion_scale': 0.6},
    {'through': {'through_pct': 0., 'revealed_pct': 3., 'frame': 0, 'undamped_revealed_pct': 4.}, 'motion_scale': 0.6},
    {'through': {'through_pct': 0., 'revealed_pct': 0., 'frame': 24}, 'motion_scale': 1.0},
])
def test_impossible_outcomes_are_rejected(tmp_path, memo):
    path = tmp_path/'gate.json'
    path.write_text(_json.dumps(memo))
    assert backends._read_gate_memo(str(path), 24) is None


@_pytest.mark.parametrize('memo,gated', [
    ({'through': {'through_pct': 0., 'revealed_pct': 0.5, 'frame': 23}, 'motion_scale': 1.0}, False),
    ({'through': {'through_pct': 5., 'revealed_pct': 9., 'frame': 3}, 'motion_scale': 1.0}, True),
    ({'through': {'through_pct': 0., 'revealed_pct': 0.5, 'frame': 0, 'undamped_revealed_pct': 3.}, 'motion_scale': 0.6}, False),
    ({'through': {'through_pct': 0., 'revealed_pct': 2., 'frame': 0, 'undamped_revealed_pct': 3.}, 'motion_scale': 0.35}, False),
    ({'through': {'through_pct': 2., 'revealed_pct': 2., 'frame': 0, 'undamped_revealed_pct': 3.}, 'motion_scale': 0.6}, True),
])
def test_possible_outcomes_are_kept_with_derived_gate(tmp_path, memo, gated):
    path = tmp_path/'gate.json'
    path.write_text(_json.dumps(memo))
    assert backends._read_gate_memo(str(path), 24)['gated'] is gated
