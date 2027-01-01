import json
from pathlib import Path

import numpy as np
import pytest

from stillstage import review, review_cache


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    files = []
    for name in ('clip.mp4', 'source.png', 'plate.png', 'actor.png'):
        p = tmp_path / name
        p.write_bytes(name.encode())
        files.append(str(p))
    report = {'review_first': [{'shot': 'one'}], 'shot_risk': [{'shot': 'one', 'motion_scale': 1}]}
    shots = [{'name': 'one', 'frames': 24, 'src': files[1]}]
    plans = {0: {'source': files[1], 'plate': files[2], 'actors': [{'png': files[3]}], 'motion': [[1]]}}
    identity = {'version': 1}
    monkeypatch.setattr(review_cache, '_implementation', lambda: identity.copy())
    calls = []
    complete = [True]
    def build(*args):
        calls.append(args)
        Path(args[4]).write_bytes(b'neutral-jpeg')
        return args[4], {'complete': complete[0], 'issues': []}
    monkeypatch.setattr(review, '_build_review_sheet', build)
    def run():
        return review_cache.cached_review_sheet(report, shots, files[:1], plans, str(tmp_path / 'review.jpg'))
    return run, calls, report, files, identity, complete, tmp_path


def test_caption_only_reuses_without_legacy_promotion(fixture):
    run, calls, report, _, _, _, tmp = fixture
    (tmp / 'review.jpg').write_bytes(b'legacy')
    assert run()[1]['hit'] is False
    report.update(captions=[{'text': 'new text'}], total_s=12, final='other-movie')
    assert run()[1]['hit'] is True
    assert len(calls) == 1


@pytest.mark.parametrize('change', ['clip', 'source', 'plate', 'actor', 'risk', 'code', 'jpeg', 'receipt'])
def test_read_dependencies_invalidate(fixture, change):
    run, calls, report, files, identity, _, tmp = fixture
    run()
    if change in ('clip', 'source', 'plate', 'actor'):
        Path(files[('clip', 'source', 'plate', 'actor').index(change)]).write_bytes(b'changed')
    elif change == 'risk':
        report['shot_risk'][0]['motion_scale'] = .5
    elif change == 'code':
        identity['version'] = 2
    elif change == 'jpeg':
        (tmp / 'review.jpg').write_bytes(b'corrupt')
    else:
        receipt = tmp / 'review.jpg.cache.json'
        data = json.loads(receipt.read_text()); data['complete'] = 1
        receipt.write_text(json.dumps(data))
    assert run()[1]['hit'] is False
    assert len(calls) == 2


def test_incomplete_and_unstable_are_not_cached(fixture, monkeypatch):
    run, calls, _, files, _, complete, tmp = fixture
    complete[0] = False
    assert run()[1]['complete'] is False
    assert not (tmp / 'review.jpg.cache.json').exists()
    run(); assert len(calls) == 2
    complete[0] = True
    original = review._build_review_sheet
    def changing(*args):
        result = original(*args)
        Path(files[0]).write_bytes(Path(files[0]).read_bytes() + b'x')
        return result
    monkeypatch.setattr(review, '_build_review_sheet', changing)
    assert run()[1]['stable_inputs'] is False
    assert not (tmp / 'review.jpg.cache.json').exists()


def test_receipt_write_failure_keeps_artifact(fixture, monkeypatch):
    run, _, _, _, _, _, tmp = fixture
    original = review_cache.os.replace
    def replace(src, dst):
        if str(dst).endswith('.cache.json'):
            raise OSError('receipt unavailable')
        return original(src, dst)
    monkeypatch.setattr(review_cache.os, 'replace', replace)
    path, info = run()
    assert Path(path).read_bytes() == b'neutral-jpeg'
    assert 'cache_write_error' in info
    assert not list(tmp.glob('.review-*'))


def test_builder_marks_missing_frames_incomplete(tmp_path, monkeypatch):
    from stillstage import qa
    clip = tmp_path / 'clip.mp4'; clip.write_bytes(b'fixture')
    monkeypatch.setattr(qa, '_frames', lambda *a: {})
    result, status = review._build_review_sheet(
        {'smear_flagged': ['one']}, [{'name': 'one', 'frames': 10}], [str(clip)], {}, str(tmp_path / 'out.jpg'))
    assert result is None and status['complete'] is False


def test_public_builder_pixels_unchanged(tmp_path, monkeypatch):
    from stillstage import qa
    clip = tmp_path / 'clip.mp4'; clip.write_bytes(b'fixture')
    monkeypatch.setattr(qa, '_frames', lambda *a: {5: np.full((24, 32, 3), 100, np.uint8)})
    args = ({'smear_flagged': ['one']}, [{'name': 'one', 'frames': 10}], [str(clip)], {})
    a, b = str(tmp_path / 'a.jpg'), str(tmp_path / 'b.jpg')
    assert review.review_sheet(*args, a) == a
    result, status = review._build_review_sheet(*args, b)
    assert result == b and status['complete'] is True
    assert Path(a).read_bytes() == Path(b).read_bytes()


def test_cut_keeps_caption_clock_and_edges_unconditional(tmp_path, monkeypatch):
    import json
    from stillstage import cut
    from test_safe_backend import setup_backend, low_stats
    source, _ = setup_backend(tmp_path, monkeypatch, low_stats())
    counts = {'clock': 0, 'edge': 0, 'caption': 0, 'review': 0}
    monkeypatch.setattr(review_cache, '_implementation', lambda: {})
    def build(*args):
        counts['review'] += 1
        Path(args[4]).write_bytes(b'neutral')
        return args[4], {'complete': True, 'issues': []}
    monkeypatch.setattr(review, '_build_review_sheet', build)
    def caption(*a):
        counts['caption'] += 1
    monkeypatch.setattr(review, 'caption_sheet', caption)
    # This fixture never creates a real final movie; shared decoding has dedicated orchestration tests.
    monkeypatch.setattr(__import__('stillstage.shared_review', fromlist=['eligible_captions']), 'eligible_captions', lambda *a: (False, 'synthetic_output_fixture'))
    monkeypatch.setattr(cut.assemble, 'join_exact', lambda parts, out, *a, **k: out)
    monkeypatch.setattr(cut.assemble, 'finish_command', lambda *a, **k: ['ffmpeg'])
    monkeypatch.setattr(cut, 'layout_captions', lambda caps, *a: (caps, {}))
    def clock(final, expected):
        counts['clock'] += 1
        return {'clock_ok': True, 'checked_frames': expected}
    def edge(*a):
        counts['edge'] += 1
        return {'dark_top_frames': [], 'dark_bottom_frames': []}
    monkeypatch.setattr(cut.qa, 'clock', clock)
    monkeypatch.setattr(cut.qa, 'dark_edge_frames', edge)
    spec = {'fps': 24, 'shots': [{'name': 'one', 'src': str(source), 'frames': 24}], 'captions': []}
    path = tmp_path / 'shots.json'
    path.write_text(json.dumps(spec))
    first = cut.cut(str(path), str(tmp_path / 'out'), workers=1, smear=False, changed=True)
    spec['captions'] = [{'start': 0, 'end': 24, 'text': 'Changed caption'}]
    path.write_text(json.dumps(spec))
    second = cut.cut(str(path), str(tmp_path / 'out'), workers=1, smear=False, changed=True)
    assert first['review_sheet_cache']['hit'] is False
    assert second['review_sheet_cache']['hit'] is True
    assert counts == {'clock': 2, 'edge': 2, 'caption': 2, 'review': 1}


def test_black_decode_never_complete(tmp_path, monkeypatch):
    from stillstage import qa
    clip = tmp_path / 'clip.mp4'; clip.write_bytes(b'fixture')
    monkeypatch.setattr(qa, '_frames', lambda *a: {5: np.zeros((24, 32, 3), np.uint8)})
    result, status = review._build_review_sheet(
        {'smear_flagged': ['one']}, [{'name': 'one', 'frames': 10}], [str(clip)], {}, str(tmp_path / 'out.jpg'))
    assert result is not None and status['complete'] is False


def test_successful_build_survives_artifact_hash_error(fixture, monkeypatch):
    run, calls, _, _, _, _, tmp = fixture
    run()
    (tmp / 'review.jpg').write_bytes(b'force-rebuild')
    original = review_cache._sha
    def sha(path):
        if Path(path).name.startswith('.review-') and str(path).endswith('.jpg'):
            raise OSError('hash read unavailable')
        return original(path)
    monkeypatch.setattr(review_cache, '_sha', sha)
    path, info = run()
    assert Path(path).read_bytes() == b'neutral-jpeg'
    assert 'artifact_hash_error' in info and info['stable_inputs'] is False
    assert json.loads((tmp / 'review.jpg.cache.json').read_text()) == {'invalid': True}
    assert len(calls) == 2


def test_loaded_callable_defaults_and_code_are_bound():
    def reader(value=1):
        return value
    before = review_cache._callable_identity(reader)
    reader.__defaults__ = (2,)
    assert review_cache._callable_identity(reader) != before
    with pytest.raises(ValueError):
        review_cache._callable_identity(object())


def test_unknown_loaded_fingerprint_bypasses_cache(fixture, monkeypatch):
    run, calls, _, _, _, _, tmp = fixture
    def unknown():
        raise ValueError('unverified reader')
    monkeypatch.setattr(review_cache, '_implementation', unknown)
    assert run()[1]['hit'] is False
    assert run()[1]['hit'] is False
    assert len(calls) == 2 and not (tmp / 'review.jpg.cache.json').exists()


def test_implementation_binds_native_files_os_and_loaded_reader(monkeypatch):
    from stillstage import qa
    monkeypatch.setattr(review_cache, '_sha', lambda path: str(path))
    before = review_cache._implementation()
    assert len(before['native_extensions']) == 3
    assert all(Path(p).is_file() for p in before['native_extensions'])
    assert before['os_build'][0] and before['pillow_reader_files']
    old = qa._frames.__defaults__
    monkeypatch.setattr(qa._frames, '__defaults__', ('different-default',))
    assert review_cache._implementation()['loaded_readers'] != before['loaded_readers']
    monkeypatch.setattr(qa._frames, '__defaults__', old)
    monkeypatch.setattr(review_cache.platform, 'version', lambda: 'other-build')
    assert review_cache._implementation()['os_build'] != before['os_build']


@pytest.mark.parametrize('module_name,name', [('qa', '_frames'), ('review', '_label'), ('review', '_build_review_sheet')])
def test_mandatory_reader_objects_are_never_silently_omitted(monkeypatch, module_name, name):
    from stillstage import qa
    module = {'qa': qa, 'review': review}[module_name]
    class UnknownReader:
        def __call__(self, *args):
            return None
    monkeypatch.setattr(review_cache, '_sha', lambda path: str(path))
    monkeypatch.setattr(module, name, UnknownReader())
    with pytest.raises(ValueError, match='unknown.*pixel reader'):
        review_cache._implementation()


@pytest.mark.parametrize('module_name,name', [('qa', '_frames'), ('review', '_label'), ('review', '_build_review_sheet')])
def test_mandatory_external_python_functions_bypass(monkeypatch, module_name, name):
    from stillstage import qa
    module = {'qa': qa, 'review': review}[module_name]
    monkeypatch.setattr(review_cache, '_sha', lambda path: str(path))
    namespace = {'__name__': 'external_reader', 'COLOR': 1}
    exec('def reader(*args):\n    return COLOR\n', namespace)
    monkeypatch.setattr(module, name, namespace['reader'])
    for value in (1, 2):
        namespace['COLOR'] = value
        with pytest.raises(ValueError, match='external'):
            review_cache._implementation()


@pytest.mark.parametrize('target,name', [('review', 'TILE_W'), ('review', 'TILE_H'), ('review', 'BAR'),
                                        ('cv2', 'FONT_HERSHEY_SIMPLEX'), ('cv2', 'LINE_AA'),
                                        ('cv2', 'INTER_AREA'), ('cv2', 'IMWRITE_JPEG_QUALITY'),
                                        ('cv2', 'INTER_CUBIC'), ('cv2', 'BORDER_REPLICATE')])
def test_effective_global_style_changes_cache_key(tmp_path, monkeypatch, target, name):
    import cv2
    module = review if target == 'review' else cv2
    monkeypatch.setattr(review_cache, '_sha', lambda path: str(path))
    report = {'smear_flagged': ['one']}
    shots = [{'name': 'one', 'frames': 24}]
    args = (report, shots, ['synthetic-clip.mp4'], {}, 3)
    before = review_cache._key(*args)
    monkeypatch.setattr(module, name, getattr(module, name) + 1)
    assert review_cache._key(*args) != before


def test_spoofed_module_name_with_foreign_globals_bypasses(monkeypatch):
    from stillstage import qa
    monkeypatch.setattr(review_cache, '_sha', lambda path: str(path))
    namespace = {'__name__': qa.__name__, 'COLOR': 1}
    exec(compile('def _frames(*args):\n    return COLOR\n', qa.__file__, 'exec'), namespace)
    monkeypatch.setattr(qa, '_frames', namespace['_frames'])
    with pytest.raises(ValueError, match='ownership'):
        review_cache._implementation()
