import hashlib
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from stillstage.rig.loader import RigAsset, RigError
from stillstage.rig.storyboard import compose_rest, UnsupportedRigPreview, _layer


def fixture(tmp_path):
    def image(name, color):
        path = tmp_path / name
        Image.new('RGBA', (4, 4), color).save(path)
        return path
    plate = image('plate.png', (0, 0, 0, 255))
    sprite = image('part.png', (255, 0, 0, 128))
    data = dict(character_id='Test', assets=[dict(id='a', sha256=hashlib.sha256(sprite.read_bytes()).hexdigest())],
                nodes=[dict(id='root', pivot=[0, 0])],
                parts=[dict(id='body', asset='a', node='root', rect=[0, 0, 4, 4], z=1)],
                mouth_states={p: [] for p in ['REST', 'MBP', 'AI', 'E', 'O']}, limitations=['flat'])
    return RigAsset(tmp_path/'rig.json', data, {'a': sprite}), dict(plate=plate, origin=[10, 20], scale=2, canvas=[1920, 1080])


def test_registration_alpha_and_preservation(tmp_path):
    rig, place = fixture(tmp_path)
    before = {p: p.read_bytes() for p in rig.assets.values()}
    result = np.asarray(compose_rest(rig, place))
    assert result.shape == (1080, 1920, 4)
    assert tuple(result[23, 13]) == (128, 0, 0, 255)
    assert tuple(result[30, 30]) == (0, 0, 0, 255)
    assert all(p.read_bytes() == data for p, data in before.items())


def test_transparent_rgb_does_not_bleed():
    rgba = np.array([[[1., 0, 0, 0], [0, 1., 0, 1.]]], dtype=np.float32)
    layer = _layer(rgba, [10, 10, 8, 4])
    assert np.max(layer[..., 0]) == 0


@pytest.mark.parametrize('kind', ['cover', 'ear', 'procedural', 'blink', 'offcanvas', 'equalz'])
def test_restricted_subset(tmp_path, kind):
    rig, place = fixture(tmp_path)
    if kind == 'cover': place['plate_fit'] = 'cover'
    if kind == 'ear': rig.data['parts'][0]['ear_weight'] = {'some': 'mesh'}
    if kind == 'procedural': rig.data['procedural_features'] = [dict(id='f', pose='REST')]
    if kind == 'blink':
        rig.data['blink'] = dict(part='body'); rig.data['mouth_states']['REST'] = ['body']
    if kind == 'offcanvas': place['origin'] = [-1, 0]
    if kind == 'equalz': rig.data['parts'].append(dict(rig.data['parts'][0], id='other'))
    with pytest.raises(UnsupportedRigPreview): compose_rest(rig, place)


def test_z_order(tmp_path):
    rig, place = fixture(tmp_path)
    rig.data['parts'].append(dict(rig.data['parts'][0], id='front', z=2))
    assert tuple(np.asarray(compose_rest(rig, place))[23, 13]) == (192, 0, 0, 255)


def test_hash_failure_is_not_fallback(tmp_path):
    rig, place = fixture(tmp_path)
    rig.assets['a'].write_bytes(b'bad')
    with pytest.raises(RigError, match='hash'): compose_rest(rig, place)


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), True, 0, -1])
def test_bad_scale(tmp_path, bad):
    rig, place = fixture(tmp_path); place['scale'] = bad
    with pytest.raises(RigError): compose_rest(rig, place)


@pytest.mark.parametrize('depth', [-1, -.1])
def test_plate_depth_is_not_flat_foreground(tmp_path, depth):
    rig, place = fixture(tmp_path)
    rig.data['parts'][0]['z'] = depth
    with pytest.raises(UnsupportedRigPreview, match='depth'):
        compose_rest(rig, place)


def test_file_bound_before_decode(tmp_path, monkeypatch):
    from stillstage.rig import storyboard
    rig, place = fixture(tmp_path)
    monkeypatch.setattr(storyboard, 'MAX_FILE_BYTES', 8)
    with pytest.raises(RigError, match='file bound'):
        compose_rest(rig, place)
