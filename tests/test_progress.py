import io
import sys

from stillstage import progress


class _Tty(io.StringIO):
    def isatty(self):
        return True


def test_progress_is_silent_off_a_terminal(monkeypatch):
    buf = io.StringIO()
    monkeypatch.setattr(sys, 'stderr', buf)
    monkeypatch.delenv('STILLSTAGE_PROGRESS', raising=False)
    progress.start(prepared=3)
    progress.tick('prepared')
    progress.stage('joining')
    progress.done()
    assert buf.getvalue() == ''


def test_progress_draws_counts_and_clears_on_a_terminal(monkeypatch):
    buf = _Tty()
    monkeypatch.setattr(sys, 'stderr', buf)
    monkeypatch.delenv('STILLSTAGE_PROGRESS', raising=False)
    progress.start(prepared=0, rendered=0)
    progress.total('prepared', 2)
    progress.total('rendered', 3)
    progress.tick('prepared')
    progress.stage('checking')
    out = buf.getvalue()
    assert 'prepared 1/2' in out and 'rendered 0/3' in out and 'checking' in out
    assert out.index('prepared') < out.index('rendered')
    progress.done()
    assert buf.getvalue().endswith('\r\033[K')


def test_progress_env_forces_on_or_off(monkeypatch):
    buf = _Tty()
    monkeypatch.setattr(sys, 'stderr', buf)
    monkeypatch.setenv('STILLSTAGE_PROGRESS', '0')
    progress.start(prepared=1)
    progress.stage('x')
    progress.done()
    assert buf.getvalue() == ''
    plain = io.StringIO()
    monkeypatch.setattr(sys, 'stderr', plain)
    monkeypatch.setenv('STILLSTAGE_PROGRESS', '1')
    progress.start(prepared=1)
    progress.stage('x')
    progress.done()
    assert 'prepared 0/1' in plain.getvalue()


def test_cut_keeps_its_public_signature():
    import inspect
    from stillstage import cut
    params = inspect.signature(cut.cut).parameters
    assert list(params) == ['spec_path', 'out', 'backend', 'workers', 'res', 'limit', 'font_path', 'smear',
                            'renderer', 'changed', 'draft', 'storyboard', 'camera_hints']
    assert params['storyboard'].default is False and params['camera_hints'].default is False
    assert params['backend'].default == 'local' and params['limit'].default == 0 and params['smear'].default is True
    assert params['draft'].default is False and params['workers'].default is None
    assert inspect.signature(cut._cut).parameters.keys() == params.keys()
