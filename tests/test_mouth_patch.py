"""Neutral pixel fixtures only: no encoder, models or artist-approval claim."""
import builtins
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from stillstage import mouth_patch

BOX = [4, 5, 12, 10]


def fixture(tmp_path, mode='L'):
    yy, xx = np.mgrid[:20, :24]
    rgba = np.stack((80 + 2 * xx, 100 + 2 * yy, 120 + xx + yy, np.full_like(xx, 255)), axis=-1).astype('uint8')
    selected = np.zeros((10, 12), dtype=bool)
    selected[3:7, 4:8] = True
    rgba[8:12, 8:12, :3] = (10, 20, 30)  # original procedural closed mouth
    src = tmp_path / 'neutral.png'; Image.fromarray(rgba).save(src)
    mask = tmp_path / 'mask.png'
    values = selected.astype('uint8') * 255
    if mode == 'RGBA':
        pixels = np.full((10, 12, 4), 83, dtype='uint8'); pixels[..., 3] = values
        image = Image.fromarray(pixels)
    elif mode == 'RGB':
        image = Image.fromarray(np.repeat(values[..., None], 3, axis=2))
    else:
        image = Image.fromarray(values).convert(mode)
    image.save(mask)
    return src, mask, rgba, selected


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize('mode', ['1', 'L', 'RGB', 'RGBA'])
def test_mask_encodings_and_gradient_ring_median(tmp_path, mode):
    src, mask, source, selected = fixture(tmp_path, mode)
    before = src.read_bytes(), mask.read_bytes()
    result = mouth_patch.create_patch(src, BOX, mask)
    patch = np.asarray(Image.open(result['clean_patch']))
    x, y, w, h = BOX; roi = source[y:y+h, x:x+w]
    # This rectangle's radius-three ring is rows0:10/cols1:11 minus the mask.
    ring = np.zeros_like(selected); ring[:, 1:11] = True; ring[selected] = False
    expected = np.rint(np.median(roi[ring, :3], axis=0)).astype('uint8')
    assert result['fill_rgb'] == expected.tolist()
    assert result['ring_samples'] == int(ring.sum())
    assert (patch[selected, :3] == expected).all()
    assert np.array_equal(patch[~selected, :3], roi[~selected, :3])
    assert np.array_equal(patch[..., 3], selected.astype('uint8') * 255)
    assert (src.read_bytes(), mask.read_bytes()) == before
    assert result['source_sha256'] == sha(src) and result['mask_sha256'] == sha(mask)
    assert result['clean_patch_sha256'] == sha(Path(result['clean_patch']))
    assert result['manual_verification_required'] is True and result['method'] == 'ring-median-radius3'
    assert not {'name', 'frames', 'poses', 'kind'} & result['shot_fields'].keys()
    json.dumps(result)


def test_consumer_accepts_snippet_and_rest_and_outside_pixels_stay_exact(tmp_path):
    from stillstage.talking import validate_shot
    from stillstage import drawn_mouth
    src, mask, source, selected = fixture(tmp_path)
    result = mouth_patch.create_patch(src, BOX, mask)
    poses = tmp_path / 'poses.json'; poses.write_text(json.dumps({'fps': 24, 'poses': ['REST', 'AI', 'O']}))
    shot = dict(result['shot_fields'], kind='talking', name='neutral', frames=3, poses=str(poses))
    track, box = validate_shot(shot)
    drawn = track['drawn']; image = drawn['source']
    assert np.array_equal(np.asarray(drawn_mouth.frame(image, box, 'REST', drawn)), source)
    allowed = np.zeros(source.shape[:2], bool); allowed[5:15, 4:16] = selected
    for pose in ('AI', 'E', 'O'):
        frame = np.asarray(drawn_mouth.frame(image, box, pose, drawn))
        assert np.array_equal(frame[~allowed], source[~allowed])
        assert np.array_equal(frame[..., 3], source[..., 3])
        assert not np.array_equal(frame[allowed], source[allowed])


def test_inputs_read_once_and_hashes_bind_the_decoded_bytes(tmp_path, monkeypatch):
    src, mask, _, _ = fixture(tmp_path)
    original = {str(p): p.read_bytes() for p in (src, mask)}
    seen = []
    real_open = builtins.open
    def reading(path, mode='r', *args, **kwargs):
        if str(path) in original and mode == 'rb':
            seen.append(str(path))
            return io.BytesIO(original[str(path)])
        return real_open(path, mode, *args, **kwargs)
    monkeypatch.setattr(builtins, 'open', reading)
    result = mouth_patch.create_patch(src, BOX, mask)
    assert seen == [str(src), str(mask)]
    assert result['source_sha256'] == hashlib.sha256(original[str(src)]).hexdigest()
    assert result['mask_sha256'] == hashlib.sha256(original[str(mask)]).hexdigest()


def test_same_inputs_have_same_patch_bytes_and_default_output_path(tmp_path):
    src, mask, _, _ = fixture(tmp_path)
    one = mouth_patch.create_patch(src, BOX, mask)
    two = mouth_patch.create_patch(src, BOX, mask, tmp_path / 'other.png')
    assert one['clean_patch'].endswith('/neutral-mouth-patch.png')
    assert one['clean_patch_sha256'] == two['clean_patch_sha256']


@pytest.mark.parametrize('box', [[-1, 0, 12, 10], [20, 5, 12, 10], [0, 0, 7, 10],
                                  [0., 0, 12, 10], [True, 0, 12, 10], [0, 0, 12]])
def test_invalid_boxes_fail_without_output(tmp_path, box):
    src, mask, _, _ = fixture(tmp_path)
    out = tmp_path / 'patch.png'
    with pytest.raises(ValueError, match='box'):
        mouth_patch.create_patch(src, box, mask, out)
    assert not out.exists()


@pytest.mark.parametrize('kind', ['soft', 'empty', 'four_edges', 'colour', 'wrong_size', 'palette'])
def test_invalid_masks_fail_without_output(tmp_path, kind):
    src, mask, _, _ = fixture(tmp_path)
    values = np.zeros((10, 12), dtype='uint8'); values[3:7, 4:8] = 255
    if kind == 'soft': values[3, 4] = 128
    elif kind == 'empty': values[:] = 0
    elif kind == 'four_edges': values[0, 5] = values[-1, 5] = values[5, 0] = values[5, -1] = 255
    image = Image.fromarray(values)
    if kind == 'colour':
        image = image.convert('RGB'); image.putpixel((4, 3), (255, 0, 0))
    elif kind == 'wrong_size': image = image.crop((0, 0, 11, 10))
    elif kind == 'palette': image = image.convert('P')
    image.save(mask)
    out = tmp_path / 'patch.png'
    with pytest.raises(ValueError, match='mask'):
        mouth_patch.create_patch(src, BOX, mask, out)
    assert not out.exists()


@pytest.mark.parametrize('samples', [0, 3, 4])
def test_opaque_ring_requires_at_least_four_samples(tmp_path, samples):
    src, mask, source, selected = fixture(tmp_path)
    source[..., 3] = 0
    roi = source[5:15, 4:16]
    roi[..., 3][selected] = 255
    roi[0, 1:1+samples, 3] = 255
    Image.fromarray(source).save(src)
    out = tmp_path / 'patch.png'
    if samples < 4:
        with pytest.raises(ValueError, match='four surrounding opaque'):
            mouth_patch.create_patch(src, BOX, mask, out)
        assert not out.exists()
    else:
        assert mouth_patch.create_patch(src, BOX, mask, out)['ring_samples'] == 4


def test_nonopaque_edited_pixel_rejected(tmp_path):
    src, mask, source, _ = fixture(tmp_path); source[8, 8, 3] = 254
    Image.fromarray(source).save(src)
    with pytest.raises(ValueError, match='edited source pixels'):
        mouth_patch.create_patch(src, BOX, mask)
    assert not (tmp_path / 'neutral-mouth-patch.png').exists()


@pytest.mark.parametrize('alias', ['source', 'mask', 'symlink', 'dangling', 'hardlink'])
def test_existing_outputs_and_aliases_are_never_overwritten(tmp_path, alias):
    src, mask, _, _ = fixture(tmp_path); before = src.read_bytes(), mask.read_bytes()
    out = tmp_path / 'out.png'
    if alias == 'source': out = src
    elif alias == 'mask': out = mask
    elif alias == 'symlink': out.symlink_to(src)
    elif alias == 'dangling': out.symlink_to(tmp_path / 'absent')
    else: out.hardlink_to(src)
    with pytest.raises(FileExistsError): mouth_patch.create_patch(src, BOX, mask, out)
    assert (src.read_bytes(), mask.read_bytes()) == before


def test_missing_parent_not_created(tmp_path):
    src, mask, _, _ = fixture(tmp_path)
    with pytest.raises(FileNotFoundError):
        mouth_patch.create_patch(src, BOX, mask, tmp_path / 'absent' / 'patch.png')
    assert not (tmp_path / 'absent').exists()


def test_late_output_creation_is_preserved(tmp_path, monkeypatch):
    src, mask, _, _ = fixture(tmp_path); out = tmp_path / 'out.png'
    real_save = Image.Image.save
    def save_then_create(self, *args, **kwargs):
        real_save(self, *args, **kwargs)
        out.write_bytes(b'new user file')
    monkeypatch.setattr(Image.Image, 'save', save_then_create)
    with pytest.raises(FileExistsError): mouth_patch.create_patch(src, BOX, mask, out)
    assert out.read_bytes() == b'new user file'


def test_median_half_values_round_to_even(tmp_path):
    src, mask, source, selected = fixture(tmp_path)
    source[..., 3] = 0
    roi = source[5:15, 4:16]; roi[..., 3][selected] = 255
    roi[0, 1:5] = [(0, 1, 2, 255), (0, 1, 2, 255), (1, 2, 3, 255), (1, 2, 3, 255)]
    Image.fromarray(source).save(src)
    result = mouth_patch.create_patch(src, BOX, mask)
    assert result['ring_samples'] == 4 and result['fill_rgb'] == [0, 2, 2]


def test_one_edge_mask_is_allowed_and_samples_stay_inside_box(tmp_path):
    src, mask, source, _ = fixture(tmp_path)
    selected = np.zeros((10, 12), bool); selected[0:3, 4:8] = True
    Image.fromarray(selected.astype('uint8') * 255).save(mask)
    source[:] = (250, 0, 250, 255)  # would contaminate the median if sampled outside box
    source[5:15, 4:16] = (50, 60, 70, 255)
    source[5:8, 8:12, :3] = (0, 0, 0)
    Image.fromarray(source).save(src)
    result = mouth_patch.create_patch(src, BOX, mask)
    assert result['fill_rgb'] == [50, 60, 70]


def test_input_byte_and_pixel_limits_refuse_before_output(tmp_path, monkeypatch):
    src, mask, _, _ = fixture(tmp_path)
    monkeypatch.setattr(mouth_patch, 'MAX_INPUT_BYTES', 1)
    with pytest.raises(ValueError, match='128 MiB'): mouth_patch.create_patch(src, BOX, mask)
    monkeypatch.setattr(mouth_patch, 'MAX_INPUT_BYTES', 128 * 1024 * 1024)
    monkeypatch.setattr(mouth_patch, 'MAX_PIXELS', 1)
    with pytest.raises(ValueError, match='pixel limit'): mouth_patch.create_patch(src, BOX, mask)
    assert not (tmp_path / 'neutral-mouth-patch.png').exists()
