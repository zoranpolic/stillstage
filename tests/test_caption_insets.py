"""Neutral caption panel geometry; no encoder or model required."""
import pytest
from PIL import Image
from stillstage import assemble

@pytest.mark.parametrize('side', ['left', 'right'])
def test_inset_has_actual_panel_bounds_without_font_shrink(tmp_path, side):
    geometry = assemble.caption_geometry('Hello.', res=540, side=side)
    assert geometry['font_size'] == 540 // 15
    assert geometry['lines'] == 1
    output = tmp_path / 'panel.png'
    assemble.caption_png('Hello.', output, res=540, side=side)
    with Image.open(output) as image:
        x0,y0,x1,y1=geometry['panel']
        assert image.getchannel('A').getbbox() == (x0,y0,x1+1,y1+1)
        assert 0 <= x0 < x1 < image.width and 0 <= y0 < y1 < image.height


def test_inset_cannot_force_tiny_font():
    with pytest.raises(ValueError, match='minimum readable font'):
        assemble.caption_geometry('Unbroken' * 100, res=540, side='left')


def test_default_caption_bytes_remain_same_as_explicit_no_side(tmp_path):
    first, second = tmp_path/'default.png', tmp_path/'none.png'
    assemble.caption_png('A default caption.', first, res=540)
    assemble.caption_png('A default caption.', second, res=540, side=None)
    assert first.read_bytes() == second.read_bytes()


def test_unverified_viewport_cannot_claim_action_clearance():
    from stillstage.captions import layout_captions
    from test_caption_protection import protected
    from test_caption_layout import cap
    context = protected()
    context['viewport'] = 'per_cue_gutter_unverified'
    rows, report = layout_captions([cap()], [context], res=900)
    assert report[0]['status'] == 'unknown'
    assert report[0]['action_status'] == 'unknown'
    assert report[0]['unresolved']
    assert 'caption_side' not in rows[0]
