import json

import numpy as np
import pytest
from PIL import Image, ImageDraw

from stillstage import cli
from stillstage.mouth_patch import create_patch

SKIN, LINE, HAIR = (235, 170, 135), (90, 40, 30), (10, 8, 8)
BOX = (20, 20, 60, 30)


def _scene(tmp_path):
    """A shaded skin field with a dark mouth line inside the box and dark 'hair' touching the mask's edge."""
    h, w = 80, 100
    y = np.linspace(0, 1, h)[:, None, None]
    im = (np.array(SKIN) - y * np.array([30, 30, 30])).astype(np.uint8) * np.ones((h, w, 3), np.uint8)
    img = Image.fromarray(im)
    d = ImageDraw.Draw(img)
    d.line((30, 31, 78, 31), fill=LINE, width=3)            # the old mouth, just under the hair
    d.rectangle((60, 20, 79, 28), fill=HAIR)                # hair/moustache inside the box, left unmasked
    src = tmp_path / 'face.png'
    img.save(src)
    mask = np.full((BOX[3], BOX[2]), 255, np.uint8)
    mask[0:9, 40:60] = 0                                    # exclude the hair block
    mask[:, 0] = 0                                          # not touching all four edges
    mpath = tmp_path / 'mask.png'
    Image.fromarray(mask).save(mpath)
    return src, mpath, np.asarray(img), mask > 0


def test_strokes_removes_the_line_and_keeps_other_pixels(tmp_path):
    src, mpath, before, selected = _scene(tmp_path)
    report = create_patch(src, BOX, mpath, tmp_path / 'p.png', fill='strokes')
    assert report['method'] == 'dark-stroke-telea' and report['stroke_pixels'] > 0
    patch = np.asarray(Image.open(tmp_path / 'p.png'))
    x, y, w, h = BOX
    roi = before[y:y + h, x:x + w]
    assert np.array_equal(patch[..., 3] > 0, selected)
    line_rows = patch[9:14, 12:56, :3].astype(int).sum(axis=2)
    assert line_rows.min() > sum(LINE) + 200                 # no dark mouth line left
    far = np.zeros_like(selected); far[22:, 5:55] = True     # masked skin well away from the line
    assert np.array_equal(patch[far][:, :3], roi[far])       # untouched, shading kept


def test_hair_outside_the_mask_does_not_bleed_in(tmp_path):
    src, mpath, _, _ = _scene(tmp_path)
    create_patch(src, BOX, mpath, tmp_path / 'p.png', fill='strokes')
    patch = np.asarray(Image.open(tmp_path / 'p.png')).astype(int)
    near_hair = patch[9:13, 42:58, :3].sum(axis=2)           # repainted pixels right under the hair block
    assert near_hair.min() > 300


def test_strokes_without_dark_lines_is_refused(tmp_path):
    img = Image.new('RGB', (100, 80), SKIN)
    img.save(tmp_path / 'plain.png')
    mask = np.full((BOX[3], BOX[2]), 255, np.uint8); mask[:, 0] = 0
    Image.fromarray(mask).save(tmp_path / 'm.png')
    with pytest.raises(ValueError, match='no dark strokes'):
        create_patch(tmp_path / 'plain.png', BOX, tmp_path / 'm.png', tmp_path / 'p.png', fill='strokes')
    assert not (tmp_path / 'p.png').exists()


def test_unknown_fill_is_refused(tmp_path):
    src, mpath, _, _ = _scene(tmp_path)
    with pytest.raises(ValueError, match='fill must be one of'):
        create_patch(src, BOX, mpath, tmp_path / 'p.png', fill='blur')


def test_default_fill_is_unchanged(tmp_path):
    src, mpath, _, _ = _scene(tmp_path)
    a = create_patch(src, BOX, mpath, tmp_path / 'a.png')
    assert a['method'] == 'ring-median-radius3' and 'fill_rgb' in a


def test_cli_strokes(tmp_path, capsys):
    src, mpath, _, _ = _scene(tmp_path)
    cli.main(['mouth-patch', str(src), '--box', '20,20,60,30', '--mask', str(mpath),
              '--out', str(tmp_path / 'c.png'), '--fill', 'strokes'])
    assert json.loads(capsys.readouterr().out)['method'] == 'dark-stroke-telea'


def test_transparent_context_is_refused_before_output(tmp_path):
    src, mpath, before, _ = _scene(tmp_path)
    rgba = np.dstack([before, np.full(before.shape[:2], 255, np.uint8)])
    rgba[12:16, 10:14, 3] = 0                                 # inside box+12 context, outside the box
    Image.fromarray(rgba).save(tmp_path / 'clear.png')
    with pytest.raises(ValueError, match='fully opaque source around the box'):
        create_patch(tmp_path / 'clear.png', BOX, mpath, tmp_path / 'p.png', fill='strokes')
    assert not (tmp_path / 'p.png').exists()


def test_opaque_rgba_source_gives_the_same_patch_as_rgb(tmp_path):
    src, mpath, before, _ = _scene(tmp_path)
    Image.fromarray(np.dstack([before, np.full(before.shape[:2], 255, np.uint8)])).save(tmp_path / 'o.png')
    create_patch(src, BOX, mpath, tmp_path / 'a.png', fill='strokes')
    create_patch(tmp_path / 'o.png', BOX, mpath, tmp_path / 'b.png', fill='strokes')
    assert np.array_equal(np.asarray(Image.open(tmp_path / 'a.png')), np.asarray(Image.open(tmp_path / 'b.png')))
