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


def test_parallel_unique_prep_shares_one_session_and_order(tmp_path, monkeypatch):
    shots = _shots(tmp_path, 4)
    # Each wave requires both worker threads: serial preparation fails the barrier.
    barrier = threading.Barrier(2, timeout=5)
    lock = threading.Lock()
    created, calls = [], []

    def session(model):
        token = object()
        with lock:
            created.append(token)
        return token

    def prepare(src, directory, token, overrides, overwrite, alpha_cache_dir=None, png_level=None):
        ident = threading.get_ident()
        assert token is created[0]
        assert overwrite is True
        barrier.wait()
        with lock:
            calls.append((src, ident, token, directory))
        _write_scene(directory)

    monkeypatch.setattr(backends.prep, '_session', session)
    monkeypatch.setattr(backends.prep, 'prepare', prepare)
    backend = LocalBackend(workers=2)
    dirs = backend.prepare_all(shots, str(tmp_path / 'out'))
    assert len(created) == 1                              # one model set for every prep thread
    assert len({ident for _, ident, _, _ in calls}) == 2  # still two threads in parallel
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

    def prepare(src, directory, session, overrides, overwrite, alpha_cache_dir=None, png_level=None):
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


@pytest.mark.parametrize('external_cache', [False, True, 'empty'])
def test_cut_report_stage_and_shot_timings(tmp_path, monkeypatch, external_cache):
    monkeypatch.delenv('STILLSTAGE_ALPHA_CACHE_DIR', raising=False)
    if external_cache:
        cache = tmp_path / ('out/matting' if external_cache == 'empty' else 'shared-matting')
        cache.mkdir(parents=True)
        (cache / ('a' * 64 + '.npz')).write_bytes(b'published-entry')
        monkeypatch.setenv('STILLSTAGE_ALPHA_CACHE_DIR', '' if external_cache == 'empty' else str(cache))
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
    monkeypatch.setattr(cut.assemble, 'join_exact', lambda parts, out, *a, **kw: out)
    monkeypatch.setattr(cut.assemble, 'finish', lambda raw, out, *a: out)
    monkeypatch.setattr(cut.assemble, 'finish_command', lambda *a, **kw: ['ffmpeg'])
    monkeypatch.setattr(cut.qa, 'clock', lambda *a: {'clock_ok': True})
    monkeypatch.setattr(cut.qa, 'dark_edge_frames', lambda *a: {'dark_edge_ok': True})
    spec = tmp_path / 'neutral-spec.json'
    spec.write_text(json.dumps({'shots': shots}))
    report = cut.cut(str(spec), str(tmp_path / 'out'), smear=False)
    assert json.loads((tmp_path / 'out' / 'report.json').read_text()) == report
    stages = report['stage_timings']
    assert set(stages) == {'still_backend_wall_s', 'prep_wall_s', 'clips_wall_s',
                           'smear_qa_and_safe_retry_s', 'caption_layout_s', 'join_s', 'finish_s', 'final_qa_s', 'title_s',
                           'caption_sheet_s', 'matting_metadata_s', 'review_sheet_s', 'review_sheet_build_s', 'font_coverage_s'}
    assert all(value >= 0 for value in stages.values())
    assert stages['prep_wall_s'] == .125
    rows = report['shot_timings']
    assert [r['shot'] for r in rows] == ['neutral-0', 'neutral-clip']
    assert rows[0]['prep_s'] == .125 and rows[0]['render_s'] == .25
    assert rows[0]['prep_cache_hit'] is True
    assert rows[1]['clip_or_rig_s'] >= 0
    assert report['total_s'] >= 0
    assert report['matting_cache'] == ({'entries': 1, 'bytes': 15, 'MB': .000015, 'scan_complete': True}
                                        if external_cache else {'entries': 0, 'bytes': 0, 'MB': 0.0, 'scan_complete': True})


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


def test_default_workers_is_six_capped_by_cpu_count():
    import os
    from stillstage import backends
    assert backends.DEFAULT_WORKERS == min(6, os.cpu_count() or 1)
    assert backends.load('local').workers == backends.DEFAULT_WORKERS
    assert backends.load('local', workers=None).workers == backends.DEFAULT_WORKERS
    assert backends.load('local', workers=2).workers == 2


def test_limit_inference_bounds_concurrent_predicts_and_keeps_objects():
    import time
    from concurrent.futures import ThreadPoolExecutor
    from stillstage import backends

    state = {'active': 0, 'peak': 0}
    lock = threading.Lock()

    class Session:
        inner_session = object()

        def predict(self, x):
            with lock:
                state['active'] += 1
                state['peak'] = max(state['peak'], state['active'])
            time.sleep(0.02)
            with lock:
                state['active'] -= 1
            return x

    a, b = Session(), Session()
    same = backends._limit_inference([a, b], 2)
    assert same[0] is a and same[1] is b and type(a) is Session and a.inner_session is Session.inner_session
    with ThreadPoolExecutor(6) as pool:
        assert list(pool.map(lambda k: (a if k % 2 else b).predict(k), range(12))) == list(range(12))
    assert state['peak'] == 2     # one shared gate across both models, and it is actually reached
    assert backends._limit_inference(a, None) is a


def test_prepared_layers_are_not_reused_after_inference_library_or_weight_change(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from stillstage import prep
    active = {'rembg': '1.0', 'weight': b'weights-v1'}
    calls = []
    real_version = importlib.metadata.version
    monkeypatch.setattr(importlib.metadata, 'version',
                        lambda pkg: active['rembg'] if pkg in ('rembg', 'onnxruntime') else real_version(pkg))
    home = tmp_path / 'u2net'
    home.mkdir()
    monkeypatch.setattr(prep, '_existing_weight_path',
                        lambda name: str(home / (name + '.onnx')) if (home / (name + '.onnx')).exists() else None)
    monkeypatch.setattr(prep, '_session', lambda model: [SimpleNamespace(model_name='mock')])

    def prepare(source, out, session, *a, **kw):
        Path(out).mkdir(parents=True, exist_ok=True)
        calls.append(dict(active))
        (Path(out) / 'scene.json').write_text('{}')
    monkeypatch.setattr(prep, 'prepare', prepare)
    src = tmp_path / 'source.png'
    src.write_bytes(b'not decoded')
    shot = {'src': str(src), 'frames': 24, 'name': 'neutral'}

    def run():
        (home / 'mock.onnx').write_bytes(active['weight'])
        be = LocalBackend(workers=1, cutout_model='mock')
        dirs = be.prepare_all([shot], str(tmp_path / 'out'))
        return dirs[0], be.timing_report()[0]['prep_cache_hit']

    first = run()
    assert run() == (first[0], True) and len(calls) == 1          # unchanged: reused
    active['rembg'] = '2.0'
    changed_lib = run()
    assert changed_lib[0] != first[0] and changed_lib[1] is False and len(calls) == 2
    active['weight'] = b'weights-v2-different'
    changed_weight = run()
    assert changed_weight[0] not in (first[0], changed_lib[0]) and changed_weight[1] is False and len(calls) == 3

    # A weight that cannot be located never allows reuse, run after run.
    active['weight'] = None
    (home / 'mock.onnx').unlink()
    def run_missing():
        be = LocalBackend(workers=1, cutout_model='mock')
        be.prepare_all([shot], str(tmp_path / 'out'))
        return be.timing_report()[0]['prep_cache_hit']
    assert run_missing() is False and run_missing() is False and len(calls) == 5


@pytest.mark.real_weight_lookup
def test_existing_weight_path_uses_rembg_resolver_without_downloading(monkeypatch, tmp_path):
    import sys, types
    from stillstage import prep
    nested = tmp_path / 'models' / 'u2net' / 'u2net.onnx'
    nested.parent.mkdir(parents=True)
    nested.write_bytes(b'x')

    class New:
        @classmethod
        def name(cls, *a, **k): return 'u2net'
        @classmethod
        def resolve_existing(cls, fname, *a, **k):
            return str(nested) if nested.exists() else None
        @classmethod
        def download_models(cls, *a, **k): raise AssertionError('must not download')

    class Old:
        @classmethod
        def name(cls, *a, **k): return 'isnet-general-use'
        @classmethod
        def u2net_home(cls, *a, **k): return str(tmp_path / 'flat')
        @classmethod
        def download_models(cls, *a, **k): raise AssertionError('must not download')

    mod = types.ModuleType('rembg.sessions')
    mod.sessions_class = [New, Old]
    monkeypatch.setitem(sys.modules, 'rembg.sessions', mod)
    assert prep._existing_weight_path('u2net') == str(nested)
    assert prep._existing_weight_path('isnet-general-use') is None        # old layout, file absent
    (tmp_path / 'flat').mkdir(); (tmp_path / 'flat' / 'isnet-general-use.onnx').write_bytes(b'y')
    assert prep._existing_weight_path('isnet-general-use') == str(tmp_path / 'flat' / 'isnet-general-use.onnx')
    assert prep._existing_weight_path('custom') is None


def test_coreml_accel_swaps_graph_and_keeps_cpu_on_failure(monkeypatch):
    import sys, types
    from types import SimpleNamespace
    from stillstage import prep
    made = []

    def inference_session(path, providers):
        if 'bad' in path:
            raise RuntimeError('no CoreML for this graph')
        made.append((path, providers))
        return SimpleNamespace(_model_path=path, providers=providers)
    fake = types.ModuleType('onnxruntime')
    fake.get_available_providers = lambda: ['CoreMLExecutionProvider', 'CPUExecutionProvider']
    fake.InferenceSession = inference_session
    monkeypatch.setitem(sys.modules, 'onnxruntime', fake)
    good_inner, bad_inner = SimpleNamespace(_model_path='good.onnx'), SimpleNamespace(_model_path='bad.onnx')
    good, bad = SimpleNamespace(inner_session=good_inner), SimpleNamespace(inner_session=bad_inner)
    prep._accelerate_coreml([good, bad])
    assert good.inner_session is not good_inner and good.inner_session.providers[0] == 'CoreMLExecutionProvider'
    assert bad.inner_session is bad_inner and made == [('good.onnx', ['CoreMLExecutionProvider', 'CPUExecutionProvider'])]
    fake.get_available_providers = lambda: ['CPUExecutionProvider']
    plain = SimpleNamespace(inner_session=SimpleNamespace(_model_path='good.onnx'))
    before = plain.inner_session
    prep._accelerate_coreml([plain])
    assert plain.inner_session is before


def test_coreml_accel_discards_loads_that_miss_the_timeout(monkeypatch):
    import sys, types, time as _t
    from types import SimpleNamespace
    from stillstage import prep

    def inference_session(path, providers):
        if 'slow' in path:
            _t.sleep(0.5)
        return SimpleNamespace(_model_path=path, providers=providers)
    fake = types.ModuleType('onnxruntime')
    fake.get_available_providers = lambda: ['CoreMLExecutionProvider', 'CPUExecutionProvider']
    fake.InferenceSession = inference_session
    monkeypatch.setitem(sys.modules, 'onnxruntime', fake)
    fast_inner, slow_inner = SimpleNamespace(_model_path='fast.onnx'), SimpleNamespace(_model_path='slow.onnx')
    fast, slow = SimpleNamespace(inner_session=fast_inner), SimpleNamespace(inner_session=slow_inner)
    assert prep._accelerate_coreml([fast, slow], timeout=0.1) == 1
    assert fast.inner_session is not fast_inner and slow.inner_session is slow_inner
    _t.sleep(0.6)                                   # the late load finishes, and is still not swapped in
    assert slow.inner_session is slow_inner


def test_accelerated_layers_never_cross_the_provider_boundary(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from stillstage import prep
    calls = []
    monkeypatch.setattr(prep, '_session', lambda model, accel=None: [SimpleNamespace(model_name='mock', accel=accel)])

    def prepare(source, out, session, *a, **kw):
        Path(out).mkdir(parents=True, exist_ok=True)
        calls.append(session[0].accel)
        (Path(out) / 'scene.json').write_text('{}')
    monkeypatch.setattr(prep, 'prepare', prepare)
    src = tmp_path / 'source.png'
    src.write_bytes(b'not decoded')
    shot = {'src': str(src), 'frames': 24, 'name': 'neutral'}

    def run(accel):
        if accel:
            monkeypatch.setenv('STILLSTAGE_DRAFT_ACCEL', accel)
        else:
            monkeypatch.delenv('STILLSTAGE_DRAFT_ACCEL', raising=False)
        be = LocalBackend(workers=1, cutout_model='mock')
        be.draft = True
        d = be.prepare_all([shot], str(tmp_path / 'out'))[0]
        return d, be.timing_report()[0]['prep_cache_hit']

    cpu = run(None)
    assert run(None) == (cpu[0], True)                          # CPU drafts keep their reuse
    coreml = run('coreml')                                      # CPU -> CoreML: no reuse of CPU layers
    assert coreml[0] != cpu[0] and coreml[1] is False
    again = run('coreml')                                       # fallback-or-success runs never reuse each other
    assert again[0] not in (cpu[0], coreml[0]) and again[1] is False
    back = run(None)                                            # CoreML -> CPU: back on the CPU layers
    assert back == (cpu[0], True)
    assert calls == [None, 'coreml', 'coreml']
