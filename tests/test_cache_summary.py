"""Cache size reporting reads filesystem metadata only."""
from types import SimpleNamespace
from stillstage import alpha_cache


def test_missing_and_published_only(tmp_path, monkeypatch):
    missing = tmp_path / 'missing'
    assert alpha_cache.summary(missing) == {'entries': 0, 'bytes': 0, 'MB': 0.0, 'scan_complete': True}
    assert not missing.exists()
    for name in ['a' * 64 + '.npz', 'b' * 64 + '.npz']:
        (tmp_path / name).write_bytes(b'12345')
    for name in ['c' * 64 + '.corrupt-1.npz', 'd' * 64 + '.lock', 'e' * 64 + '.tmp', 'bad.npz', 'F' * 64 + '.npz']:
        (tmp_path / name).write_bytes(b'ignored')
    (tmp_path / ('0' * 64 + '.npz')).mkdir()
    (tmp_path / ('1' * 64 + '.npz')).symlink_to(tmp_path / ('a' * 64 + '.npz'))
    monkeypatch.setattr(alpha_cache.np, 'load', lambda *a, **kw: (_ for _ in ()).throw(AssertionError('loaded array')))
    assert alpha_cache.summary(tmp_path) == {'entries': 2, 'bytes': 10, 'MB': .00001, 'scan_complete': True}


def test_concurrent_disappearance_keeps_partial_summary(monkeypatch):
    class Entries:
        def __enter__(self):
            return iter([SimpleNamespace(name='a' * 64 + '.npz', stat=lambda **kw: SimpleNamespace(st_mode=0o100600, st_size=7)),
                         SimpleNamespace(name='b' * 64 + '.npz', stat=lambda **kw: missing())])
        def __exit__(self, *args):
            pass
    def missing():
        raise FileNotFoundError('concurrent removal')
    monkeypatch.setattr(alpha_cache.os, 'scandir', lambda directory: Entries())
    assert alpha_cache.summary('cache') == {'entries': 1, 'bytes': 7, 'MB': .000007, 'scan_complete': False}


def test_unreadable_directory_is_nonfatal(monkeypatch):
    def denied(*args):
        raise PermissionError('unreadable')
    monkeypatch.setattr(alpha_cache.os, 'scandir', denied)
    assert alpha_cache.summary('cache')['scan_complete'] is False


def test_interrupted_iteration_reports_partial(monkeypatch):
    class Entries:
        def __enter__(self):
            def iterate():
                yield SimpleNamespace(name='a' * 64 + '.npz', stat=lambda **kw: SimpleNamespace(st_mode=0o100600, st_size=9))
                raise FileNotFoundError('directory disappeared')
            return iterate()
        def __exit__(self, *args):
            pass
    monkeypatch.setattr(alpha_cache.os, 'scandir', lambda directory: Entries())
    assert alpha_cache.summary('cache') == {'entries': 1, 'bytes': 9, 'MB': .000009, 'scan_complete': False}
