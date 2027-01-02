import json, threading
from pathlib import Path
import pytest
from stillstage import cut, review
from test_safe_backend import setup_backend, low_stats


def _failing_cut(tmp_path, monkeypatch, builder):
    source, _ = setup_backend(tmp_path, monkeypatch, low_stats())
    started = threading.Event()
    def sheet(*args):
        started.set()
        return builder(*args)
    def join(*a, **k):
        assert started.wait(timeout=2)
        raise RuntimeError('encoder primary')
    monkeypatch.setattr(review, 'review_sheet', sheet)
    monkeypatch.setattr(cut.assemble, 'join_exact', join)
    monkeypatch.setattr(cut.assemble, 'finish_command', lambda *a, **k: ['fake'])
    monkeypatch.setattr(cut, 'layout_captions', lambda caps, *a: (caps, {}))
    spec = tmp_path / 'spec.json'
    spec.write_text(json.dumps({'fps': 24, 'shots': [{'name': 'one', 'src': str(source), 'frames': 24}]}))
    with pytest.raises(RuntimeError, match='encoder primary'):
        cut.cut(str(spec), str(tmp_path / 'out'), workers=1, smear=False)


def test_a_failed_join_returns_only_after_the_sheet_writer_is_done(tmp_path, monkeypatch):
    finished = threading.Event()
    def builder(report, shots, paths, plans, out):
        threading.Event().wait(0.3)   # still writing when the join fails
        Path(out).write_bytes(b'sheet'); finished.set(); return out
    _failing_cut(tmp_path, monkeypatch, builder)
    assert finished.is_set()           # nothing is left writing into the output folder


def test_a_sheet_error_never_replaces_the_primary_error(tmp_path, monkeypatch):
    def builder(*args):
        raise OSError('sheet broke too')
    _failing_cut(tmp_path, monkeypatch, builder)   # still raises the encoder error


@pytest.mark.parametrize('fault', ['shutdown-after-submit', 'interrupt-while-draining'])
def test_terminal_faults_still_settle_the_sheet_before_returning(tmp_path, monkeypatch, fault):
    # Adapted from review probes, with the fixed outcome asserted.
    from concurrent.futures import Future, ThreadPoolExecutor
    source, _ = setup_backend(tmp_path, monkeypatch, low_stats())
    started, finished, injected = threading.Event(), threading.Event(), []
    def builder(*args):
        started.set(); threading.Event().wait(0.3)
        Path(args[-1]).write_bytes(b'sheet'); finished.set(); return args[-1]
    def join(*a, **k):
        assert started.wait(timeout=2)
        raise RuntimeError('primary encoder')
    monkeypatch.setattr(review, 'review_sheet', builder)
    monkeypatch.setattr(cut.assemble, 'join_exact', join)
    monkeypatch.setattr(cut.assemble, 'finish_command', lambda *a, **k: ['fake'])
    monkeypatch.setattr(cut, 'layout_captions', lambda caps, *a: (caps, {}))
    if fault == 'interrupt-while-draining':
        real = Future.result
        def interrupted(self, *a, **k):
            if started.is_set() and not self.done() and not injected and threading.current_thread() is threading.main_thread():
                injected.append(True); raise KeyboardInterrupt('interrupt while draining')
            return real(self, *a, **k)
        monkeypatch.setattr(Future, 'result', interrupted); message = 'primary encoder'
    else:
        real = ThreadPoolExecutor.shutdown
        def shutdown(self, *a, **kw):
            if kw.get('wait') is False and started.wait(timeout=2):
                injected.append(True); raise RuntimeError('shutdown after submit')
            return real(self, *a, **kw)
        monkeypatch.setattr(ThreadPoolExecutor, 'shutdown', shutdown); message = 'shutdown after submit'
    spec = tmp_path / 'spec.json'
    spec.write_text(json.dumps({'shots': [{'name': 'one', 'src': str(source), 'frames': 24}]}))
    with pytest.raises(RuntimeError, match=message):
        cut.cut(str(spec), str(tmp_path / 'out'), workers=1, smear=False)
    assert injected and finished.is_set()
