"""Independent neutral tests for prep concurrency, caches, and timing reports."""
import importlib
import json
from pathlib import Path
import threading

import pytest

from stillstage.backends import LocalBackend
from stillstage import backends


def _shots(tmp_path, count):
    shots = []
    for i in range(count):
        src = tmp_path / f'neutral-{i}.png'
        src.write_bytes(f'neutral unique {i}'.encode())
        shots.append({'name': f'neutral-{i}', 'kind': 'still', 'src': str(src), 'frames': 4})
    return shots


def _write_scene(directory):
    Path(directory).mkdir(parents=True, exist_ok=True)
    (Path(directory) / 'scene.json').write_text('{}')


def test_parallel_unique_prep_thread_local_sessions_and_order(tmp_path, monkeypatch):
    shots = _shots(tmp_path, 4)
    # Each wave requires both worker threads: serial preparation fails the barrier.
    barrier = threading.Barrier(2, timeout=5)
    lock = threading.Lock()
    sessions, calls = {}, []

    def session(model):
        ident = threading.get_ident()
        token = object()
        with lock:
            assert ident not in sessions
            sessions[ident] = token
        return token

    def prepare(src, directory, token, overrides, overwrite):
        ident = threading.get_ident()
        assert token is sessions[ident]
        assert overwrite is True
        barrier.wait()
        with lock:
            calls.append((src, ident, token, directory))
        _write_scene(directory)

    monkeypatch.setattr(backends.prep, '_session', session)
    monkeypatch.setattr(backends.prep, 'prepare', prepare)
    backend = LocalBackend(workers=2)
    dirs = backend.prepare_all(shots, str(tmp_path / 'out'))
    assert len(sessions) == 2
    assert len(set(sessions.values())) == 2
    assert len(calls) == 4
    source_by_directory = {directory: src for src, _, _, directory in calls}
    assert [source_by_directory[directory] for directory in dirs] == [s['src'] for s in shots]
    assert all(Path(d, 'scene.json').is_file() for d in dirs)
    assert len(set(dirs)) == 4
    rows = backend.timing_report()
    assert [r['index'] for r in rows] == list(range(4))
    assert all(r['prep_s'] >= 0 and r['prep_cache_hit'] is False for r in rows)
    assert backend.prep_wall_s > 0
    # Rendering preserves original mixed-kind ordering independently of completion order.
    mixed = [shots[0], {'name': 'external', 'kind': 'clip'}, *shots[1:]]
    monkeypatch.setattr(backend, '_render_one', lambda i, *a: f'clip-{i}')
    monkeypatch.setattr(backends.prep, '_session', lambda *a: pytest.fail('cached prep created a session'))
    result = backend.render_stills(mixed, str(tmp_path / 'out'))
    assert result == ['clip-0', None, 'clip-2', 'clip-3', 'clip-4']
    assert [r['index'] for r in backend.timing_report()] == [0, 2, 3, 4]


def test_shared_source_dedup_cache_and_override_separation(tmp_path, monkeypatch):
    shots = _shots(tmp_path, 1)
    shots += [{**shots[0], 'name': 'same'}, {**shots[0], 'name': 'override', 'overrides': {'actors': []}}]
    calls, sessions = [], []
    monkeypatch.setattr(backends.prep, '_session', lambda model: sessions.append(object()) or sessions[-1])

    def prepare(src, directory, session, overrides, overwrite):
        calls.append((src, directory, overrides))
        _write_scene(directory)

    monkeypatch.setattr(backends.prep, 'prepare', prepare)
    backend = LocalBackend(workers=2)
    dirs = backend.prepare_all(shots, str(tmp_path / 'out'))
    assert dirs[0] == dirs[1] and dirs[0] != dirs[2]
    assert len(calls) == 2
    rows = backend.timing_report()
    assert rows[1]['prep_shared_with'] == 0
    assert rows[1]['prep_s'] == 0
    assert rows[1]['prep_cache_hit'] is False
    monkeypatch.setattr(backends.prep, '_session', lambda *a: pytest.fail('cache miss'))
    monkeypatch.setattr(backends.prep, 'prepare', lambda *a, **kw: pytest.fail('prepared cached input'))
    assert backend.prepare_all(shots, str(tmp_path / 'out')) == dirs
    assert all(r['prep_cache_hit'] for r in backend.timing_report())


def test_parallel_prep_failure_propagates(tmp_path, monkeypatch):
    shots = _shots(tmp_path, 2)
    monkeypatch.setattr(backends.prep, '_session', lambda model: object())

    def prepare(*a, **kw):
        raise RuntimeError('neutral preparation failure')

    monkeypatch.setattr(backends.prep, 'prepare', prepare)
    with pytest.raises(RuntimeError, match='neutral preparation failure'):
        LocalBackend(workers=2).prepare_all(shots, str(tmp_path / 'out'))


def test_cut_report_stage_and_shot_timings(tmp_path, monkeypatch):
    cut = importlib.import_module('stillstage.cut')
    shots = _shots(tmp_path, 1)
    shots.append({**shots[0], 'name': 'neutral-clip', 'kind': 'clip'})

    class Backend:
        prep_wall_s = 0.125
        def render_stills(self, shots, out, fps, res):
            return ['neutral-still.mp4', None]
        def timing_report(self):
            return [{'index': 0, 'prep_s': .125, 'render_s': .25, 'prep_cache_hit': True}]

    monkeypatch.setattr(cut.backends, 'load', lambda *a, **kw: Backend())
    monkeypatch.setattr(cut.clips, 'render_clip', lambda shot, out, *a: out)
    monkeypatch.setattr(cut, 'layout_captions', lambda *a: ([], {}))
    monkeypatch.setattr(cut.assemble, 'join_exact', lambda parts, out, *a: out)
    monkeypatch.setattr(cut.assemble, 'finish', lambda raw, out, *a: out)
    monkeypatch.setattr(cut.qa, 'clock', lambda *a: {'clock_ok': True})
    monkeypatch.setattr(cut.qa, 'dark_edge_frames', lambda *a: {'dark_edge_ok': True})
    spec = tmp_path / 'neutral-spec.json'
    spec.write_text(json.dumps({'shots': shots}))
    report = cut.cut(str(spec), str(tmp_path / 'out'), smear=False)
    assert json.loads((tmp_path / 'out' / 'report.json').read_text()) == report
    stages = report['stage_timings']
    assert set(stages) == {'still_backend_wall_s', 'prep_wall_s', 'clips_wall_s',
                           'smear_qa_and_safe_retry_s', 'caption_layout_s', 'join_s', 'finish_s', 'final_qa_s', 'title_s'}
    assert all(value >= 0 for value in stages.values())
    assert stages['prep_wall_s'] == .125
    rows = report['shot_timings']
    assert [r['shot'] for r in rows] == ['neutral-0', 'neutral-clip']
    assert rows[0]['prep_s'] == .125 and rows[0]['render_s'] == .25
    assert rows[0]['prep_cache_hit'] is True
    assert rows[1]['clip_or_rig_s'] >= 0
    assert report['total_s'] >= 0


def test_render_cache_and_retry_timing_records(tmp_path, monkeypatch):
    shots = _shots(tmp_path, 1)
    layers = tmp_path / 'layers'
    _write_scene(layers)
    plate = layers / 'plate.png'
    plate.write_bytes(b'neutral plate')
    (tmp_path / 'clips').mkdir()
    renders = []
    monkeypatch.setattr(backends, 'risk_decision', lambda *a, **kw: {'fallback': False})
    monkeypatch.setattr(backends.motion, 'build_plan', lambda *a: {'plate': str(plate), 'preset_choice': {'preset': 'hold'}})

    def render(directory, frames, output, *a):
        renders.append(output)
        Path(output).write_bytes(b'neutral rendered output')

    monkeypatch.setattr(backends.motion, 'render_shot', render)
    backend = LocalBackend(workers=1)
    args = (0, shots[0], str(layers), str(tmp_path), 24, 1080)
    output = backend._render_one(*args)
    first = backend.timing_report()[0]
    assert first['render_cache_hit'] is False
    assert first['render_s'] >= 0
    assert backend._render_one(*args) == output
    cached = backend.timing_report()[0]
    assert cached['render_cache_hit'] is True
    assert cached['render_s'] >= first['render_s']
    assert len(renders) == 1
    backend._render_one(*args, force=True, smear=True)
    forced = backend.timing_report()[0]
    assert forced['render_cache_hit'] is False
    assert forced['render_s'] >= cached['render_s']
    assert len(renders) == 2
