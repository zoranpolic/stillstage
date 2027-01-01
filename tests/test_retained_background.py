"""Explicit image-space masks; no inferred scene semantics or model calls."""
import json
import numpy as np
import pytest
from PIL import Image
from stillstage import prep
from stillstage.cut import load_spec


def test_masks_protect_foreground_and_explicit_exclusions_win(tmp_path):
    retain = np.zeros((20, 30), np.uint8); retain[2:18, 3:27] = 255
    protect = np.zeros_like(retain); protect[8:12, 10:14] = 255
    Image.fromarray(retain).save(tmp_path/'retain.png')
    Image.fromarray(protect).save(tmp_path/'protect.png')
    excluded = np.zeros_like(retain, dtype=bool); excluded[9, 11] = True
    result = prep.retained_background({'retain_background_mask': 'retain.png',
        'protect_foreground_mask': 'protect.png'}, (30, 20), tmp_path)
    assert result[3, 4] and not result[9, 11]
    # Existing explicit exclusions are applied separately and still win.
    assert (result | excluded)[9, 11]


def test_mask_requires_exact_size_and_binary_values(tmp_path):
    path = tmp_path/'mask.png'
    Image.new('L', (3, 4), 128).save(path)
    with pytest.raises(ValueError):
        prep.retained_background({'retain_background_mask': str(path)}, (3, 4))
    Image.new('L', (3, 4), 255).save(path)
    with pytest.raises(ValueError):
        prep.retained_background({'retain_background_mask': str(path)}, (8, 9))


def test_shot_mask_paths_relative_to_spec(tmp_path):
    path = tmp_path/'shots.json'
    path.write_text(json.dumps({'shots': [{'overrides': {
        'retain_background_mask': 'retain.png', 'protect_foreground_mask': 'protect.png'}}]}))
    overrides = load_spec(path)['shots'][0]['overrides']
    assert overrides['retain_background_mask'] == str(tmp_path/'retain.png')
    assert overrides['protect_foreground_mask'] == str(tmp_path/'protect.png')


def test_preparation_keeps_retained_plate_and_protected_actor(tmp_path, monkeypatch):
    import sys, types
    rgb = np.random.default_rng(7).integers(0, 255, (80, 100, 3), dtype=np.uint8)
    source = tmp_path/'source.png'; Image.fromarray(rgb).save(source)
    alpha = np.zeros((80, 100), np.uint8); alpha[10:70, 10:90] = 255
    def remove(image, session=None):
        return Image.fromarray(np.dstack([np.array(image), alpha]))
    monkeypatch.setitem(sys.modules, 'rembg', types.SimpleNamespace(remove=remove))
    retain = np.zeros_like(alpha); retain[10:40, 10:90] = 255
    protect = np.zeros_like(alpha); protect[20:60, 40:60] = 255
    Image.fromarray(retain).save(tmp_path/'retain.png')
    Image.fromarray(protect).save(tmp_path/'protect.png')
    out = tmp_path/'layers'
    scene = prep.prepare(str(source), str(out), session=object(), overrides={
        'retain_background_mask': 'retain.png', 'protect_foreground_mask': 'protect.png'})
    selected = (retain > 0) & (protect == 0)
    plate = np.array(Image.open(out/'plate.png').convert('RGB'))
    assert np.array_equal(plate[selected], rgb[selected])
    actor_alpha = np.maximum.reduce([np.array(Image.open(a['png']))[:, :, 3] for a in scene['actors']])
    assert not actor_alpha[selected].any()
    assert (actor_alpha[24:36, 44:56] > 0).all()


def test_mask_content_change_changes_backend_cache(tmp_path, monkeypatch):
    from stillstage import backends
    source = tmp_path/'source.png'; Image.new('RGB', (20, 20)).save(source)
    mask = tmp_path/'retain.png'; Image.new('L', (20, 20), 0).save(mask)
    calls = []
    monkeypatch.setattr(prep, '_session', lambda *_: object())
    def prepare(source, directory, *args, **kwargs):
        from pathlib import Path
        Path(directory).mkdir(parents=True)
        (Path(directory)/'scene.json').write_text('{}')
        calls.append(directory)
    monkeypatch.setattr(prep, 'prepare', prepare)
    shot = {'src': str(source), 'overrides': {'retain_background_mask': 'retain.png'}}
    backend = backends.LocalBackend()
    backend.prepare_all([shot], str(tmp_path/'out'))
    backend.prepare_all([shot], str(tmp_path/'out'))
    assert len(calls) == 1
    Image.new('L', (20, 20), 255).save(mask)
    backend.prepare_all([shot], str(tmp_path/'out'))
    assert len(calls) == 2 and calls[0] != calls[1]
