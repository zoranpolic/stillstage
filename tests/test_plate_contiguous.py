"""Byte equality against the former strided plate path, without encoding."""
import inspect
import textwrap

import numpy as np
from PIL import Image
import pytest
from stillstage import fast2d


@pytest.mark.parametrize('res', [540, 1080])
@pytest.mark.parametrize('actors', [False, True])
def test_contiguous_plate_matches_strided_reference(tmp_path, res, actors):
    # Replay the previous frames implementation; only plate storage differs.
    source = textwrap.dedent(inspect.getsource(fast2d.frames))
    line = '    plate_rgb = np.ascontiguousarray(plate[:, :, :3])\n'
    assert source.count(line) == 1
    source = source.replace(line, '').replace('cv2.warpAffine(plate_rgb,', 'cv2.warpAffine(plate[:, :, :3],')
    namespace = dict(fast2d.__dict__)
    exec(compile(source, '<strided-plate-reference>', 'exec'), namespace)
    rng = np.random.default_rng(47)
    plate = rng.integers(0, 256, (43, 79, 4), dtype=np.uint8)
    Image.fromarray(plate).save(tmp_path / 'plate.png')
    actor = rng.integers(0, 256, (43, 79, 4), dtype=np.uint8)
    actor[:, :, 3] = 0
    actor[0:30, 0:35, 3] = np.arange(30, dtype=np.uint8)[:, None] * 8
    Image.fromarray(actor).save(tmp_path / 'actor.png')
    Image.fromarray(np.zeros_like(actor)).save(tmp_path / 'empty.png')
    layers = [{'png': str(tmp_path / name), 'base': [2.5, 35]} for name in ['actor.png', 'empty.png']] if actors else []
    plan = {'W': 79, 'H': 43, 'res': res, 'plate': str(tmp_path / 'plate.png'),
            'actors': layers, 'camera': [[39.5, 21.5, 1], [-2.3, 45.7, 1.3]],
            'motion': [[(0, 1, 1, 0), (-3.1, .93, 1.07, -8.4)] for _ in layers]}
    for actual, expected in zip(fast2d.frames(plan), namespace['frames'](plan)):
        assert actual.shape == (res, res * 16 // 9, 3)
        np.testing.assert_array_equal(actual, expected)
