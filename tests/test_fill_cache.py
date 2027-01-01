import numpy as np
import pytest

from stillstage import prep


def sample():
    rng = np.random.default_rng(7)
    bgr = rng.integers(0, 256, (60, 90, 3), dtype=np.uint8)
    mask = np.zeros((60, 90), np.uint8)
    mask[20:40, 30:55] = 255
    return bgr, mask


@pytest.mark.parametrize('scale', [1.0, 0.25])
def test_hit_is_byte_identical_and_skips_the_fill(tmp_path, monkeypatch, scale):
    bgr, mask = sample()
    fresh = prep.fill_plate(bgr, mask, scale)
    first = prep.cached_fill_plate(bgr, mask, scale, str(tmp_path))
    calls = []
    import cv2
    real = cv2.inpaint
    monkeypatch.setattr(cv2, "inpaint", lambda *a: calls.append(1) or real(*a))   # counts calls only; not an equivalence claim for other inpaint builds
    second = prep.cached_fill_plate(bgr, mask, scale, str(tmp_path))
    assert first.tobytes() == fresh.tobytes() == second.tobytes() and not calls
    assert len(list((tmp_path / 'fill').glob('*.npz'))) == 1


def test_any_input_change_misses(tmp_path):
    bgr, mask = sample()
    prep.cached_fill_plate(bgr, mask, 1.0, str(tmp_path))
    other_mask = mask.copy(); other_mask[10, 10] = 255
    other_pixels = bgr.copy(); other_pixels[0, 0, 0] ^= 1
    for b, m, s in [(bgr, other_mask, 1.0), (other_pixels, mask, 1.0), (bgr, mask, 0.5)]:
        assert prep.cached_fill_plate(b, m, s, str(tmp_path)).tobytes() == prep.fill_plate(b, m, s).tobytes()
    assert len(list((tmp_path / 'fill').glob('*.npz'))) == 4


def test_corrupt_entry_is_quarantined_and_refilled(tmp_path):
    bgr, mask = sample()
    prep.cached_fill_plate(bgr, mask, 1.0, str(tmp_path))
    entry, = (tmp_path / 'fill').glob('*.npz')
    entry.write_bytes(b'not an npz')
    again = prep.cached_fill_plate(bgr, mask, 1.0, str(tmp_path))
    assert again.tobytes() == prep.fill_plate(bgr, mask, 1.0).tobytes()
    assert len(list((tmp_path / 'fill').glob('*.corrupt-*.npz'))) == 1


def test_a_tampered_entry_with_valid_format_is_not_trusted(tmp_path):
    bgr, mask = sample()
    prep.cached_fill_plate(bgr, mask, 1.0, str(tmp_path))
    entry, = (tmp_path / 'fill').glob('*.npz')
    with np.load(entry, allow_pickle=False) as data:
        fill, manifest = data['fill'].copy(), data['manifest']
    fill[0, 0, 0] ^= 1
    np.savez(entry.open('wb'), fill=fill, manifest=manifest)
    assert prep.cached_fill_plate(bgr, mask, 1.0, str(tmp_path)).tobytes() == prep.fill_plate(bgr, mask, 1.0).tobytes()


@pytest.mark.parametrize('variant', ['int8-image', 'bool-mask', 'gray-image', 'short-mask'])
def test_unsupported_inputs_bypass_a_warm_cache(tmp_path, variant):
    import cv2
    bgr, mask = sample()
    prep.cached_fill_plate(bgr, mask, 1.0, str(tmp_path))          # a warm entry for the same bytes
    b, m = bgr, mask
    if variant == 'int8-image':
        b = bgr.view(np.int8)
    elif variant == 'bool-mask':
        m = mask > 0
    elif variant == 'gray-image':
        b = bgr[..., 0]
    else:
        m = mask[:-1]
    try:
        expected = prep.fill_plate(b, m, 1.0)
    except cv2.error:
        with pytest.raises(cv2.error):
            prep.cached_fill_plate(b, m, 1.0, str(tmp_path))
    else:
        assert prep.cached_fill_plate(b, m, 1.0, str(tmp_path)).tobytes() == expected.tobytes()
    assert len(list((tmp_path / 'fill').glob('*.npz'))) == 1
