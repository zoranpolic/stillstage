from stillstage import backends
from stillstage.backends import LocalBackend
from test_stage_timings import _shots, _write_scene


def _record(monkeypatch):
    calls = []
    monkeypatch.setattr(backends.prep, '_session', lambda model: object())

    def prepare(src, directory, session, overrides, overwrite, alpha_cache_dir=None, png_level=None, paint=True):
        calls.append((directory, paint))
        _write_scene(directory)

    monkeypatch.setattr(backends.prep, 'prepare', prepare)
    return calls


def test_only_all_safe_groups_skip_paint(tmp_path, monkeypatch):
    shots = _shots(tmp_path, 3)
    shots[0]['safe'] = True                                   # alone and safe: unpainted
    shots[1]['safe'] = True
    shots.append({**shots[1], 'name': 'same-auto', 'safe': 'auto'})   # mixed group: painted
    shots[2]['safe'] = False                                  # explicitly unsafe: painted
    calls = _record(monkeypatch)
    dirs = LocalBackend(workers=1).prepare_all(shots, str(tmp_path/'out'))
    by_dir = dict(calls)
    assert dirs[0].endswith('-original') and by_dir[dirs[0]] is False
    assert dirs[1] == dirs[3] and not dirs[1].endswith('-original') and by_dir[dirs[1]] is True
    assert by_dir[dirs[2]] is True and len(calls) == 3


def test_unpainted_layers_never_share_a_directory_with_painted_ones(tmp_path, monkeypatch):
    shots = _shots(tmp_path, 1)
    calls = _record(monkeypatch)
    painted = LocalBackend(workers=1).prepare_all(shots, str(tmp_path/'out'))[0]
    shots[0]['safe'] = True
    unpainted = LocalBackend(workers=1).prepare_all(shots, str(tmp_path/'out'))[0]
    assert unpainted == painted + '-original' and [c[1] for c in calls] == [True, False]
    shots[0]['safe'] = 'auto'
    assert LocalBackend(workers=1).prepare_all(shots, str(tmp_path/'out'))[0] == painted
    assert len(calls) == 2   # reused, not prepared again
