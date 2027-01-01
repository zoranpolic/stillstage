"""Imported-clip cache dependency and public-cut tests without media tools."""
import copy
import json
from pathlib import Path
import pytest
from stillstage import clip_cache


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    src = tmp_path / 'source.mp4'; src.write_bytes(b'neutral source')
    after = tmp_path / 'after.png'; after.write_bytes(b'neutral after still')
    shot = {'name': 'neutral', 'kind': 'clip', 'src': str(src), 'after_still': str(after),
            'frames': 24, 'clip_seconds': .5}
    calls = []
    monkeypatch.setattr(clip_cache, '_tool', lambda: {'path': 'neutral-encoder', 'sha256': 'v1'})
    def render(shot, out, fps, res):
        calls.append((copy.deepcopy(shot), fps, res))
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_bytes(f'neutral rendered {len(calls)}'.encode())
        return out
    monkeypatch.setattr(clip_cache.clips, 'render_clip', render)
    return shot, tmp_path / 'output.mp4', calls


def render_once(shot, out, fps=24, res=1080):
    cache = clip_cache.ImportedClipCache()
    path, hit = cache.render(shot, str(out), fps, res)
    cache.finish()
    return path, hit


def test_unchanged_reuse_and_output_content_verification(fixture):
    shot, out, calls = fixture
    assert render_once(shot, out)[1] is False
    assert render_once(shot, out)[1] is True and len(calls) == 1
    out.write_bytes(b'corrupted output')
    assert render_once(shot, out)[1] is False and len(calls) == 2


@pytest.mark.parametrize('change', ['source', 'after_still', 'trim', 'frames', 'fps', 'res'])
def test_render_dependencies_invalidate(fixture, change):
    shot, out, calls = fixture
    render_once(shot, out)
    fps, res = 24, 1080
    if change == 'source':
        Path(shot['src']).write_bytes(b'changed source')
    elif change == 'after_still':
        Path(shot['after_still']).write_bytes(b'changed after still')
    elif change == 'trim':
        shot['clip_seconds'] = .75
    elif change == 'frames':
        shot['frames'] = 48
    elif change == 'fps':
        fps = 30
    elif change == 'res':
        res = 540
    assert render_once(shot, out, fps, res)[1] is False and len(calls) == 2


def test_tool_or_runtime_change_invalidates(fixture, monkeypatch):
    shot, out, calls = fixture
    render_once(shot, out)
    monkeypatch.setattr(clip_cache, '_tool', lambda: {'path': 'neutral-encoder', 'sha256': 'v2'})
    assert render_once(shot, out)[1] is False
    original = clip_cache._sha
    monkeypatch.setattr(clip_cache, '_sha', lambda path: 'changed implementation' if str(path) == clip_cache.clips.__file__ else original(path))
    assert render_once(shot, out)[1] is False and len(calls) == 3


def test_input_change_during_render_prevents_receipt(fixture):
    shot, out, _ = fixture
    cache = clip_cache.ImportedClipCache(); cache.render(shot, str(out), 24, 1080)
    Path(shot['src']).write_bytes(b'changed during render')
    with pytest.raises(RuntimeError, match='inputs/output changed'):
        cache.finish()
    assert not Path(str(out) + '.imported-cache.json').exists()


def test_missing_tool_never_promotes_legacy_output(fixture, monkeypatch):
    shot, out, calls = fixture
    out.write_bytes(b'legacy output, no proof')
    monkeypatch.setattr(clip_cache, '_tool', lambda: None)
    assert render_once(shot, out)[1] is False
    assert not Path(str(out) + '.imported-cache.json').exists() and len(calls) == 1


def test_failed_renderer_does_not_publish(fixture, monkeypatch):
    shot, out, _ = fixture
    def fail(*a):
        raise RuntimeError('neutral renderer failure')
    monkeypatch.setattr(clip_cache.clips, 'render_clip', fail)
    with pytest.raises(RuntimeError, match='renderer failure'):
        render_once(shot, out)
    assert not Path(str(out) + '.imported-cache.json').exists()


@pytest.mark.parametrize('changed', [False, True])
def test_public_cut_reuses_only_imported_clips_and_still_rejoins(fixture, tmp_path, monkeypatch, changed):
    import importlib
    from stillstage import backends, review, talking, rig
    cut = importlib.import_module('stillstage.cut')
    shot, _, calls = fixture
    counts = {'talking': 0, 'rig': 0, 'join': 0}
    def other(kind):
        def render(shot, out, **kw):
            counts[kind] += 1
            Path(out).write_bytes(b'neutral other output')
            return out
        return render
    monkeypatch.setattr(talking, 'render_shot', other('talking'))
    monkeypatch.setattr(rig, 'render_shot', other('rig'))
    backend = backends.LocalBackend(workers=1)
    monkeypatch.setattr(backend, 'render_stills', lambda shots, *a: [None] * len(shots))
    monkeypatch.setattr(cut.backends, 'load', lambda *a, **kw: backend)
    monkeypatch.setattr(cut, 'validate', lambda spec: None)  # renderer dispatch only; not asset validation
    monkeypatch.setattr(cut, 'layout_captions', lambda captions, *a: (captions, []))
    def join(*a, **kw):
        counts['join'] += 1
    monkeypatch.setattr(cut.assemble, 'join_exact', join)
    monkeypatch.setattr(cut.assemble, 'finish_command', lambda *a, **kw: ['neutral-not-executed'])
    monkeypatch.setattr(cut.qa, 'clock', lambda *a: {'clock_ok': True})
    monkeypatch.setattr(cut.qa, 'dark_edge_frames', lambda *a: {'dark_edge_ok': True})
    monkeypatch.setattr(review, 'caption_sheet', lambda *a: None)
    # This fixture never creates a real final movie; shared decoding has dedicated orchestration tests.
    monkeypatch.setattr(__import__('stillstage.shared_review', fromlist=['eligible_captions']), 'eligible_captions', lambda *a: (False, 'synthetic_output_fixture'))
    monkeypatch.setattr(review, 'review_sheet', lambda *a: None)
    spec = {'shots': [shot, {'kind': 'talking', 'name': 'talking', 'frames': 24},
                      {'kind': 'rig', 'name': 'rig', 'frames': 24}]}
    source = tmp_path / 'shots.json'; source.write_text(json.dumps(spec)); out = tmp_path / 'film'
    first = cut.cut(str(source), str(out), changed=changed, smear=False)
    spec['captions'] = [{'start': 0, 'end': 24, 'text': 'Neutral caption change'}]
    source.write_text(json.dumps(spec))
    second = cut.cut(str(source), str(out), changed=changed, smear=False)
    assert len(calls) == (1 if changed else 2)
    assert counts == {'talking': 2, 'rig': 2, 'join': 2}
    if changed:
        assert first['shot_timings'][0]['clip_cache_hit'] is False
        assert second['shot_timings'][0]['clip_cache_hit'] is True
        assert second['changed']['reused'] == [0]
    else:
        assert 'clip_cache_hit' not in second['shot_timings'][0]
        assert not list((out / 'clips').glob('*.imported-cache.json'))
