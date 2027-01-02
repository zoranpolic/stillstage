import hashlib
import json
import pytest
from stillstage.talking_sync_io import reconstruct_used_windows


def fixture():
    track = json.dumps({'fps': 24, 'poses': ['REST', 'AI', 'MBP', 'O']}).encode()
    spec = json.dumps({'fps': 24, 'title': {'frames': 2}, 'shots': [
        {'name': 'intro', 'frames': 3},
        {'name': 'speaker', 'kind': 'talking', 'frames': 2, 'poses': 'p.json', 'poses_start': 1}]}).encode()
    row = {'shot': 'speaker', 'track': 'p.json', 'track_sha256': hashlib.sha256(track).hexdigest(),
           'alignment': 'start', 'film_start': 5, 'window': [1, 3]}
    report = {'mode': 'normal', 'clock_ok': True, 'shots': 2, 'frames': 7,
              'encoded_frames': 7, 'expected_frames': 7, 'talking_poses': [row],
              'provenance': {'spec': {'sha256': hashlib.sha256(spec).hexdigest()}}}
    return spec, report, {'/fixture/p.json': track}


def test_selected_window():
    s, r, t = fixture()
    out = reconstruct_used_windows(s, r, t, spec_directory='/fixture')
    assert out['shots'][0]['poses'] == ['AI', 'MBP']
    assert out['shots'][0]['film_window'] == [5, 7]
    assert out['shots'][0]['activity'] == [1, 0]


@pytest.mark.parametrize('fault', ['spec', 'track', 'clock', 'rows', 'fps', 'mode'])
def test_refusals(fault):
    s, r, t = fixture()
    if fault == 'spec': s += b' '
    if fault == 'track': t['/fixture/p.json'] += b' '
    if fault == 'clock': r['encoded_frames'] = 6
    if fault == 'rows': r['talking_poses'] *= 2
    if fault == 'fps':
        obj = json.loads(s); obj['fps'] = True; s = json.dumps(obj).encode()
        r['provenance']['spec']['sha256'] = hashlib.sha256(s).hexdigest()
    if fault == 'mode': r['mode'] = 'storyboard'
    with pytest.raises(ValueError): reconstruct_used_windows(s, r, t, spec_directory='/fixture')


def test_prefix_without_talking():
    s, r, t = fixture()
    r.update(shots=1, frames=5, encoded_frames=5, expected_frames=5, talking_poses=[])
    assert reconstruct_used_windows(s, r, t, spec_directory='/fixture')['shots'] == []


@pytest.mark.parametrize('alignment', ['exact', 'film'])
def test_exact_and_film(alignment):
    s, r, t = fixture()
    obj = json.loads(s)
    shot = obj['shots'][1]
    del shot['poses_start']
    poses = ['E', 'O'] if alignment == 'exact' else ['REST'] * 5 + ['AI', 'O']
    if alignment == 'film': shot['poses_align'] = 'film'
    payload = json.dumps({'fps': 24, 'poses': poses}).encode()
    t['/fixture/p.json'] = payload
    s = json.dumps(obj).encode()
    r['provenance']['spec']['sha256'] = hashlib.sha256(s).hexdigest()
    r['talking_poses'][0].update(alignment=alignment, window=[0, 2] if alignment == 'exact' else [5, 7],
                                 track_sha256=hashlib.sha256(payload).hexdigest())
    assert reconstruct_used_windows(s, r, t, spec_directory='/fixture')['shots'][0]['activity'] == [1, 1]


@pytest.mark.parametrize('field', ['frames', 'shots', 'film_start', 'window'])
def test_boolean_recorded_numbers_refused(field):
    s, r, t = fixture()
    if field == 'film_start': r['talking_poses'][0][field] = True
    elif field == 'window': r['talking_poses'][0][field] = [True, 3]
    else: r[field] = True
    with pytest.raises(ValueError): reconstruct_used_windows(s, r, t, spec_directory='/fixture')


def test_no_file_access(monkeypatch):
    import builtins
    s, r, t = fixture()
    def deny(*args, **kwargs): raise AssertionError('IO forbidden')
    monkeypatch.setattr(builtins, 'open', deny)
    assert reconstruct_used_windows(s, r, t, spec_directory='/fixture')['frames'] == 7


def test_duplicate_json_and_nonfinite_refused():
    s, r, t = fixture()
    for payload in (b'{"fps":24,"fps":24}', b'{"fps":NaN}'):
        r['provenance']['spec']['sha256'] = hashlib.sha256(payload).hexdigest()
        with pytest.raises(ValueError): reconstruct_used_windows(payload, r, t, spec_directory='/fixture')
