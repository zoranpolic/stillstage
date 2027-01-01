"""Backend cache plumbing with no model inference or media rendering."""
from stillstage import backends, prep
from test_stage_timings import _shots, _write_scene


def test_draft_normal_share_raw_cache_but_not_layers(tmp_path, monkeypatch):
    monkeypatch.delenv('STILLSTAGE_ALPHA_CACHE_DIR', raising=False)
    shots = _shots(tmp_path, 1)
    observed = []
    monkeypatch.setattr(backends.prep, '_session', lambda model: object())
    def prepare(src, directory, session, overrides, overwrite, alpha_cache_dir, **kwargs):
        observed.append((directory, alpha_cache_dir, kwargs.get('fill_scale', 1.)))
        _write_scene(directory)
    monkeypatch.setattr(backends.prep, 'prepare', prepare)
    for draft in (True, False):
        backend = backends.LocalBackend(workers=1)
        backend.draft = draft
        backend.prepare_all(shots, str(tmp_path/'out'))
    assert observed[0][0] != observed[1][0]
    assert observed[0][1] == observed[1][1] == str(tmp_path/'out'/'matting')
    assert [item[2] for item in observed] == [prep.DRAFT_FILL_SCALE, 1.]


def test_explicit_shared_cache_location(tmp_path, monkeypatch):
    cache = str(tmp_path/'shared-cache')
    monkeypatch.setenv('STILLSTAGE_ALPHA_CACHE_DIR', cache)
    monkeypatch.setattr(backends.prep, '_session', lambda model: object())
    observed = []
    def prepare(src, directory, session, overrides, overwrite, alpha_cache_dir, **kwargs):
        observed.append(alpha_cache_dir)
        _write_scene(directory)
    monkeypatch.setattr(backends.prep, 'prepare', prepare)
    backends.LocalBackend(workers=1).prepare_all(_shots(tmp_path, 1), str(tmp_path/'out'))
    assert observed == [cache]
