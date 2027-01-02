import pytest
from PIL import Image

from stillstage.plan import plan_dir


def _still(path):
    Image.new('RGB', (64, 36), (200, 120, 40)).save(path)


def test_unreadable_image_is_named_in_one_clear_error(tmp_path):
    _still(tmp_path / 'a.png')
    (tmp_path / 'broken.png').write_bytes(b'\x89PNG not really')
    (tmp_path / 'notes.txt').write_text('ignored')
    with pytest.raises(ValueError, match=r'cannot read 1 image file\(s\).*broken\.png'):
        plan_dir(tmp_path, tmp_path / 'out' / 'shots.json')


def test_heic_only_folder_says_how_to_convert(tmp_path):
    (tmp_path / 'IMG_0001.HEIC').write_bytes(b'not decoded')
    with pytest.raises(ValueError, match='HEIC photos are not read'):
        plan_dir(tmp_path, tmp_path / 'out' / 'shots.json')


def test_readable_folder_still_plans(tmp_path):
    _still(tmp_path / 'a.png')
    _still(tmp_path / 'b.jpg')
    spec = plan_dir(tmp_path, tmp_path / 'out' / 'shots.json')
    assert len(spec['shots']) == 2
