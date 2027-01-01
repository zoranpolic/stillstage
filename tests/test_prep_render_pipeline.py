"""Scheduling proofs without model inference or video encoding."""
import threading
from pathlib import Path
import pytest
from stillstage import backends
from test_stage_timings import _shots, _write_scene


def test_render_before_last_prep_finishes(tmp_path, monkeypatch):
    shots = _shots(tmp_path, 2)
    slow, rendered = threading.Event(), threading.Event()
    monkeypatch.setattr(backends.prep, '_session', lambda model: object())
    def prepare(src, directory, *args, **kwargs):
        if src == shots[1]['src']:
            slow.set()
            assert rendered.wait(5), 'render waited for prep barrier'
        else:
            assert slow.wait(5)
        _write_scene(directory)
    backend = backends.LocalBackend(workers=2)
    def render(i, shot, directory, *args):
        assert Path(directory, 'scene.json').is_file()
        if i == 0:
            rendered.set()
        return str(i)
    monkeypatch.setattr(backends.prep, 'prepare', prepare)
    monkeypatch.setattr(backend, '_render_one', render)
    assert backend.render_stills(shots, str(tmp_path / 'out')) == ['0', '1']
    assert not hasattr(backend, '_prepared_callback')


def test_shared_group_and_order(tmp_path, monkeypatch):
    originals = _shots(tmp_path, 2)
    shots = [originals[0], {'kind': 'clip'}, {**originals[0], 'name': 'duplicate'}, originals[1]]
    prepared, rendered = [], []
    monkeypatch.setattr(backends.prep, '_session', lambda model: object())
    def prepare(src, directory, *args, **kwargs):
        prepared.append(src)
        _write_scene(directory)
    backend = backends.LocalBackend(workers=2)
    def render(i, *args):
        rendered.append(i)
        backend.risks[i] = {'index': i}
        return str(i)
    monkeypatch.setattr(backends.prep, 'prepare', prepare)
    monkeypatch.setattr(backend, '_render_one', render)
    assert backend.render_stills(shots, str(tmp_path / 'out')) == ['0', None, '2', '3']
    assert len(prepared) == 2 and sorted(rendered) == [0, 2, 3]
    assert backend.layer_dirs[0] == backend.layer_dirs[2]
    assert backend.timings[2]['prep_shared_with'] == 0
    assert [r['index'] for r in backend.risk_report()] == [0, 2, 3]


@pytest.mark.parametrize('failure', ['prep', 'render'])
def test_failure_cancels_pending_groups(tmp_path, monkeypatch, failure):
    shots = _shots(tmp_path, 3)
    prepared, rendered = [], []
    monkeypatch.setattr(backends.prep, '_session', lambda model: object())
    def prepare(src, directory, *args, **kwargs):
        prepared.append(src)
        if failure == 'prep':
            raise RuntimeError('prep failed')
        _write_scene(directory)
    def render(i, *args):
        rendered.append(i)
        raise RuntimeError('render failed')
    backend = backends.LocalBackend(workers=1)
    monkeypatch.setattr(backends.prep, 'prepare', prepare)
    monkeypatch.setattr(backend, '_render_one', render)
    with pytest.raises(RuntimeError, match=f'{failure} failed'):
        backend.render_stills(shots, str(tmp_path / 'out'))
    assert len(prepared) == 1
    assert rendered == ([] if failure == 'prep' else [0])
    assert not hasattr(backend, '_prepared_callback')


def test_legacy_prepare_override(tmp_path, monkeypatch):
    shots = _shots(tmp_path, 2)
    class Legacy(backends.LocalBackend):
        def prepare_all(self, shots, out):
            self.layer_dirs = [str(tmp_path / str(i)) for i in range(len(shots))]
            for directory in self.layer_dirs:
                _write_scene(directory)
            return self.layer_dirs
    backend = Legacy(workers=2)
    monkeypatch.setattr(backend, '_render_one', lambda i, *args: str(i))
    assert backend.render_stills(shots, str(tmp_path / 'out')) == ['0', '1']
