"""Small synthetic arrays only; no decoder or model execution."""
import json
from pathlib import Path

import numpy as np
import pytest
from stillstage import review, review_cache, qa


@pytest.fixture
def scene(tmp_path, monkeypatch):
    clips = []
    for name in ('one', 'two', 'three', 'four'):
        path = tmp_path / (name + '.mp4')
        path.write_bytes(name.encode())
        clips.append(str(path))
    shots = [{'name': n, 'frames': 10} for n in ('one', 'two', 'three', 'four')]
    report = {'smear_flagged': [s['name'] for s in shots], 'shot_risk': []}
    identity = {'version': 1}
    monkeypatch.setattr(review_cache, '_implementation', lambda: identity.copy())
    calls = []
    def frames(path, requested):
        calls.append(path)
        return {f: np.full((24, 32, 3), 60 + clips.index(path), np.uint8) for f in requested}
    monkeypatch.setattr(qa, '_frames', frames)
    out = str(tmp_path / 'review.jpg')
    def run(cols=3):
        return review_cache.cached_review_sheet(report, shots, clips, {}, out, cols)
    return run, calls, report, shots, clips, out, identity


def exact(scene, tmp_path, cols=3):
    _, _, report, shots, clips, out, _ = scene
    baseline = str(tmp_path / 'baseline.jpg')
    review.review_sheet(report, shots, clips, {}, baseline, cols)
    assert Path(out).read_bytes() == Path(baseline).read_bytes()


def test_one_label_change_and_reorder_exact(scene, tmp_path):
    run, calls, report, _, _, _, _ = scene
    assert run()[1]['tile_builds'] == 4
    assert run()[1]['hit'] is True
    assert len(calls) == 4
    report['captions'] = [{'text': 'unrelated'}]
    assert run()[1]['hit'] is True
    report['shot_risk'] = [{'shot': 'one', 'preset_choice': {'preset': 'push', 'mode': 'auto'}}]
    info = run()[1]
    assert (info['tile_hits'], info['tile_builds']) == (3, 1)
    assert len(calls) == 5
    exact(scene, tmp_path)
    report['smear_flagged'].reverse()
    report['smear_flagged'].append('one')  # deduplication unchanged
    info = run(cols=2)[1]
    assert (info['tile_hits'], info['tile_builds']) == (4, 0)
    exact(scene, tmp_path, cols=2)


@pytest.mark.parametrize('damage', ['header', 'oversize', 'object', 'receipt', 'sha'])
def test_corrupt_tile_rebuilds(scene, damage):
    run, calls, report, _, _, out, _ = scene
    run()
    root = Path(out + '.tiles')
    artifact = next(root.glob('*.tile'))
    if damage == 'header':
        artifact.write_bytes(b'broken')
    elif damage == 'oversize':
        with artifact.open('ab') as f:
            f.write(b'x' * 2048)
    elif damage == 'object':
        with artifact.open('wb') as f:
            np.save(f, np.array([object()], dtype=object), allow_pickle=True)
    else:
        receipt = artifact.with_suffix('.json')
        value = json.loads(receipt.read_text())
        value['complete' if damage == 'receipt' else 'artifact_sha256'] = False if damage == 'receipt' else '0' * 64
        receipt.write_text(json.dumps(value))
    Path(out).write_bytes(b'force whole miss')
    info = run()[1]
    assert (info['tile_hits'], info['tile_builds']) == (3, 1)
    assert len(calls) == 5


def test_clip_and_style_invalidation(scene):
    run, calls, _, _, clips, _, identity = scene
    run()
    Path(clips[0]).write_bytes(b'new clip')
    info = run()[1]
    assert (info['tile_hits'], info['tile_builds']) == (3, 1)
    identity['version'] = 2
    assert run()[1]['tile_builds'] == 4
    assert len(calls) == 9


def test_black_tile_not_promoted(scene, monkeypatch):
    run, _, _, _, _, out, _ = scene
    monkeypatch.setattr(qa, '_frames', lambda p, fs: {f: np.zeros((24, 32, 3), np.uint8) for f in fs})
    assert run()[1]['complete'] is False
    assert not list(Path(out + '.tiles').glob('*.tile'))
    assert run()[1]['tile_builds'] == 4


def test_unknown_identity_bypasses_tiles(scene, monkeypatch):
    run, _, _, _, _, out, _ = scene
    def unknown():
        raise ValueError('unknown reader')
    monkeypatch.setattr(review_cache, '_implementation', unknown)
    assert run()[1]['complete'] is True
    assert not Path(out + '.tiles').exists()


def test_external_raw_reader_rejected(monkeypatch):
    monkeypatch.setattr(np, 'frombuffer', lambda *a, **k: np.zeros((1,), np.uint8))
    with pytest.raises(ValueError, match='unknown raw tile reader'):
        review_cache._tile_readers()


def test_global_identity_once_pre_post(scene, monkeypatch):
    calls = []
    monkeypatch.setattr(review_cache, '_implementation', lambda: calls.append(1) or {'version': 1})
    scene[0]()
    assert len(calls) == 2


def test_transaction_mutation_never_promotes(scene, monkeypatch):
    run, _, _, _, _, out, identity = scene
    original = review._build_tile
    def mutate(*args):
        result = original(*args)
        identity['version'] += 1
        return result
    monkeypatch.setattr(review, '_build_tile', mutate)
    assert run()[1]['stable_inputs'] is False
    assert not Path(out + '.tiles').exists()


def test_review_dependencies_and_mask(scene, tmp_path, monkeypatch):
    _, _, _, shots, clips, out, _ = scene
    report = {'review_first': [{'shot': 'one'}], 'shot_risk': [{'shot': 'one', 'motion_scale': 1}]}
    files = []
    for name in ('source', 'plate', 'actor'):
        path = tmp_path / name
        path.write_bytes(name.encode()); files.append(str(path))
    plan = {'source': files[0], 'plate': files[1], 'actors': [{'png': files[2]}], 'motion': [[1]]}
    monkeypatch.setattr(qa, 'show_through', lambda *a, **kw: {'frame': 3, 'mask': np.ones((24, 32), bool)})
    def run():
        return review_cache.cached_review_sheet(report, shots, clips, {0: plan}, out)
    assert run()[1]['tile_builds'] == 1
    # Change assembly only to force per-tile hit.
    Path(out).write_bytes(b'invalid jpeg')
    assert run()[1]['tile_hits'] == 1
    for file in files:
        Path(file).write_bytes(Path(file).read_bytes() + b'x')
        assert run()[1]['tile_builds'] == 1
    plan['motion'] = [[2]]
    assert run()[1]['tile_builds'] == 1
    monkeypatch.setattr(qa, 'show_through', lambda *a, **kw: {'frame': 3, 'mask': None})
    plan['motion'] = [[3]]
    assert run()[1]['complete'] is False


def test_invalid_raw_reader_result_rebuilds(scene, monkeypatch):
    run, _, _, _, _, out, _ = scene
    run()
    Path(out).write_bytes(b'force miss')
    # Synthetic identity stub isolates the defensive result validation itself.
    monkeypatch.setattr(np, 'frombuffer', lambda data, dtype: np.zeros(len(data), dtype=np.int16))
    info = run()[1]
    assert info['tile_hits'] == 0 and info['tile_builds'] == 4
