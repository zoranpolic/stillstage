import json

import pytest
from PIL import Image, ImageDraw

from stillstage.overrides import build_override_helper
from stillstage.cli import main


def fixture_scene(tmp_path):
    layers = tmp_path / 'layers'
    layers.mkdir()
    source = tmp_path / 'source.png'
    Image.new('RGB', (100, 80), 'white').save(source)
    actor = Image.new('RGBA', (100, 80))
    ImageDraw.Draw(actor).ellipse((10, 10, 40, 70), fill='blue')
    actor.save(layers / 'actor.png')
    scene = {'source': str(source), 'W': 100, 'H': 80,
             'actors': [{'png': 'actor.png', 'bbox': [10, 10, 31, 61],
                         'label': '</script><img src=x onerror=alert(1)>', 'prop': False}],
             'unrelated': {'path': '/never/read/this'}}
    (layers / 'scene.json').write_text(json.dumps(scene))
    return layers, source


def test_helper_is_portable_escaped_and_preserves_inputs(tmp_path):
    layers, source = fixture_scene(tmp_path)
    before = {p: p.read_bytes() for p in (source, layers/'scene.json', layers/'actor.png')}
    out = tmp_path / 'helper'
    report = build_override_helper(layers, out)
    assert report['actors'] == 1
    page = (out / 'index.html').read_text()
    assert str(tmp_path) not in page
    assert '&lt;/script&gt;&lt;img' in page
    assert '<img src=x onerror=' not in page
    assert 'cutout estimates, not ground truth' in page
    assert 'data-index="0"' in page
    assert 'data-box="[10, 10, 31, 61]"' in page
    assert 'https://' not in page and 'http://' not in page
    assert 'connect-src \'none\'' in page
    assert Image.open(out/'contact.png').size == (100, 80)
    assert Image.open(out/'source.png').tobytes() == Image.open(source).tobytes()
    assert Image.open(out/'contact.png').tobytes() != Image.open(source).tobytes()
    assert all(p.read_bytes() == data for p, data in before.items())


def test_refuses_existing_output_even_empty(tmp_path):
    layers, _ = fixture_scene(tmp_path)
    out = tmp_path / 'existing'
    out.mkdir()
    with pytest.raises(FileExistsError):
        build_override_helper(layers, out)
    assert not list(out.iterdir())


def test_bbox_fallback_and_cli_without_model(tmp_path, capsys):
    layers, _ = fixture_scene(tmp_path)
    path = layers / 'scene.json'
    scene = json.loads(path.read_text())
    del scene['actors'][0]['png']
    path.write_text(json.dumps(scene))
    out = tmp_path / 'helper'
    assert main(['overrides', str(layers), str(out)]) == 0
    assert json.loads(capsys.readouterr().out)['actors'] == 1
    assert 'bounding-box cutout estimate' in (out/'index.html').read_text()


def test_bad_schema_fails_before_output_creation(tmp_path):
    layers, _ = fixture_scene(tmp_path)
    scene = json.loads((layers/'scene.json').read_text())
    scene['actors'][0]['bbox'] = ['bad', 1, 2, 3]
    (layers/'scene.json').write_text(json.dumps(scene))
    out = tmp_path / 'helper'
    with pytest.raises(ValueError):
        build_override_helper(layers, out)
    assert not out.exists()


@pytest.mark.parametrize('bbox', [[-1, 0, 10, 10], [0, -1, 10, 10],
                                  [95, 0, 10, 10], [0, 75, 10, 10],
                                  [0, 0, 10**12, 10**12], [0, 0, 0, 10]])
def test_out_of_bounds_bbox_rejected_before_crop(tmp_path, monkeypatch, bbox):
    layers, _ = fixture_scene(tmp_path)
    path = layers / 'scene.json'
    scene = json.loads(path.read_text())
    del scene['actors'][0]['png']
    scene['actors'][0]['bbox'] = bbox
    path.write_text(json.dumps(scene))
    def unexpected_crop(*args, **kwargs):
        pytest.fail('invalid bbox reached image crop')
    monkeypatch.setattr(Image.Image, 'crop', unexpected_crop)
    out = tmp_path / 'helper'
    with pytest.raises(ValueError, match='within the source'):
        build_override_helper(layers, out)
    assert not out.exists()


def test_layers_relative_asset_wins_over_conflicting_cwd(tmp_path, monkeypatch):
    layers, _ = fixture_scene(tmp_path)
    cwd = tmp_path / 'elsewhere'
    cwd.mkdir()
    Image.new('RGBA', (100, 80), 'red').save(cwd / 'actor.png')
    monkeypatch.chdir(cwd)
    out = tmp_path / 'helper'
    build_override_helper(layers, out)
    assert Image.open(out/'actor-0.png').tobytes() == Image.open(layers/'actor.png').tobytes()


def test_legacy_cwd_relative_asset_remains_supported(tmp_path, monkeypatch):
    layers, _ = fixture_scene(tmp_path)
    cwd = tmp_path / 'elsewhere'
    cwd.mkdir()
    Image.new('RGBA', (100, 80), 'red').save(cwd / 'legacy.png')
    path = layers / 'scene.json'
    scene = json.loads(path.read_text())
    scene['actors'][0]['png'] = 'legacy.png'
    path.write_text(json.dumps(scene))
    monkeypatch.chdir(cwd)
    out = tmp_path / 'helper'
    build_override_helper(layers, out)
    assert Image.open(out/'actor-0.png').tobytes() == Image.open(cwd/'legacy.png').tobytes()
