import json
import pytest
from stillstage.cut import load_spec, validate


def test_paths_resolve_against_shot_list(tmp_path):
    (tmp_path / 'art').mkdir()
    (tmp_path / 'art' / 'a.png').write_bytes(b'x')
    spec = {'fps': 24, 'shots': [{'name': 'A', 'src': 'art/a.png', 'frames': 24}]}
    p = tmp_path / 'shots.json'
    p.write_text(json.dumps(spec))
    s = load_spec(str(p))
    assert s['shots'][0]['src'] == str(tmp_path / 'art' / 'a.png')
    assert s['shots'][0]['kind'] == 'still'
    validate(s)


def test_validate_rejects_bad_rows(tmp_path):
    spec = {'shots': [{'name': 'A', 'kind': 'still', 'src': str(tmp_path / 'missing.png'), 'frames': 0},
                      {'name': 'B', 'kind': 'dance', 'frames': 5}]}
    with pytest.raises(ValueError) as e:
        validate(spec)
    assert 'frames' in str(e.value) and 'dance' in str(e.value) and 'missing' in str(e.value)
