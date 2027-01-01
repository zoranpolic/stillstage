import json

import pytest
from PIL import Image

from stillstage.assemble import caption_geometry, caption_png
from stillstage.captions import layout_captions


def context(name, start, end, y=20, camera=None, prop=False):
    n = end - start
    actor = {'bbox': [300, y, 400, 400], 'base': [500, y + 400], 'prop': prop,
             'heads': [[300, y, 400, 100]]}
    return {'name': name, 'out_start': start, 'out_end': end,
            'plan': {'W': 1600, 'H': 900,
                     'camera': camera or [(800, 450, 1)] * n,
                     'framing_actors': [actor],
                     'framing_motion': [[(0, 1, 1, 0)] * n]}}


def cap(**kw):
    return dict(text='A caption', start=0, end=4, **kw)


def test_checks_all_shots_and_frames():
    contexts = [context('first', 0, 2, y=400), context('second', 2, 4)]
    enriched, report = layout_captions([cap()], contexts, res=900)
    assert enriched[0]['caption_pos'] == 'bottom'
    assert report[0]['checked_frames'] == 4
    assert report[0]['shots'] == ['first', 'second']
    assert report[0]['overlap']['top'] > 0
    assert report[0]['status'] == 'clear'
    json.dumps(report)


def test_last_frame_camera_collision_counts():
    camera = [(800, 450, 1)] * 3 + [(600, 650, .5)]
    _, report = layout_captions([cap()], [context('moving', 0, 4, y=430, camera=camera)], res=900)
    assert report[0]['overlap']['top'] > 0
    assert report[0]['position'] == 'bottom'


def test_both_positions_report_collision():
    ctx = context('motion', 0, 4)
    other = context('low', 4, 5, y=780)
    c = dict(text='A caption', start=0, end=5)
    _, report = layout_captions([c], [ctx, other], res=900)
    assert report[0]['unresolved']
    assert report[0]['status'] == 'collision'


@pytest.mark.parametrize('pos', ['top', 'bottom'])
def test_override_is_honored_but_checked(pos):
    enriched, report = layout_captions([cap(caption_pos=pos)], [context('shot', 0, 4)], res=900)
    assert enriched[0]['caption_pos'] == pos
    assert report[0]['status'] == ('collision' if pos == 'top' else 'clear')


def test_invalid_override_and_unknown_context():
    with pytest.raises(ValueError, match='caption_pos'):
        layout_captions([cap(caption_pos='middle')], [])
    _, report = layout_captions([cap()], [{'name': 'clip', 'out_start': 0, 'out_end': 4, 'plan': None}])
    assert report[0]['status'] == 'unknown'
    assert report[0]['unknown_frames'] == 4
    assert report[0]['position'] == 'bottom'
    _, gap = layout_captions([cap()], [context('partial', 0, 2)], res=900)
    assert gap[0]['status'] == 'unknown'
    assert gap[0]['unknown_frames'] == 2


def test_props_are_ignored_and_inputs_unchanged():
    c = cap()
    enriched, report = layout_captions([c], [context('prop', 0, 4, prop=True)], res=900)
    assert 'caption_pos' not in c
    assert enriched[0]['caption_pos'] == 'bottom'
    assert report[0]['overlap'] == {'top': 0, 'bottom': 0}
    assert report[0]['status'] == 'unknown'
    assert report[0]['checked_frames'] == 0


@pytest.mark.parametrize('pos', ['top', 'bottom'])
@pytest.mark.parametrize('text', ['A caption', 'Unbroken' * 30, 'a ' * 150])
def test_actual_png_matches_measured_panel_without_overflow(tmp_path, pos, text):
    path = tmp_path / 'caption.png'
    caption_png(text, path, res=360, position=pos)
    im = Image.open(path)
    box = im.getchannel('A').getbbox()
    panel = caption_geometry(text, res=360, position=pos)['panel']
    assert box == (panel[0], panel[1], panel[2] + 1, panel[3] + 1)
    assert 0 <= box[0] < box[2] <= im.width
    assert 0 <= box[1] < box[3] <= im.height


def test_last_frame_actor_motion_counts():
    ctx = context('breathing', 0, 4, y=400)
    ctx['plan']['framing_motion'][0][-1] = (0, 1, 2, 0)
    _, report = layout_captions([cap()], [ctx], res=900)
    assert report[0]['overlap']['top'] > 0
    assert report[0]['position'] == 'bottom'


def test_default_png_is_top(tmp_path):
    default, explicit = tmp_path / 'default.png', tmp_path / 'top.png'
    caption_png('A caption', default, res=360)
    caption_png('A caption', explicit, res=360, position='top')
    assert default.read_bytes() == explicit.read_bytes()


def test_finish_passes_resolved_position(tmp_path, monkeypatch):
    from stillstage import assemble
    calls = []
    def capture(*args, **kwargs):
        calls.append(kwargs['position'])
        return str(tmp_path / 'caption.png')
    monkeypatch.setattr(assemble, 'caption_png', capture)
    monkeypatch.setattr(assemble.subprocess, 'run', lambda *args, **kw: None)
    assemble.finish('input.mp4', 'output.mp4', 4,
                    [cap(caption_pos='bottom')], str(tmp_path))
    assert calls == ['bottom']


def test_no_detected_people_is_unknown():
    ctx = context('empty', 0, 4)
    ctx['plan']['framing_actors'] = []
    ctx['plan']['framing_motion'] = []
    _, report = layout_captions([cap()], [ctx])
    assert report[0]['status'] == 'unknown'
    assert report[0]['checked_frames'] == 0
    assert report[0]['unknown_frames'] == 4


@pytest.mark.parametrize('position', ['top', 'bottom'])
def test_unknown_override_stays_unresolved(position):
    enriched, report = layout_captions([cap(caption_pos=position)], [])
    assert enriched[0]['caption_pos'] == position
    assert report[0]['status'] == 'unknown'
    assert report[0]['unresolved'] is True


def test_partial_unknown_auto_uses_bottom_without_certifying():
    enriched, report = layout_captions([cap()], [context('partial', 0, 2)])
    assert enriched[0]['caption_pos'] == 'bottom'
    assert report[0]['status'] == 'unknown'
    assert report[0]['unresolved'] is True


def test_multiple_heads_in_group_use_all_explicit_bounds():
    ctx = context('group', 0, 4, y=300)
    actor = ctx['plan']['framing_actors'][0]
    # One merged full-height group, with heads at different vertical levels.
    actor['bbox'] = [250, 10, 800, 850]
    actor['heads'] = [[300, 20, 400, 100], [300, 780, 400, 100]]
    _, report = layout_captions([cap()], [ctx], res=900)
    assert report[0]['overlap']['top'] > 0
    assert report[0]['overlap']['bottom'] > 0
    assert report[0]['status'] == 'collision'
    assert report[0]['checked_frames'] == 4


def test_explicit_head_not_actor_bbox_top_determines_collision():
    ctx = context('different-head-position', 0, 4)
    ctx['plan']['framing_actors'][0]['heads'] = [[300, 400, 400, 100]]
    _, report = layout_captions([cap()], [ctx], res=900)
    assert report[0]['status'] == 'clear'
    assert report[0]['overlap']['top'] == 0


@pytest.mark.parametrize('heads', [None, [], 'unknown', [[1, 2, 0, 4]],
                                    [[1, 2, 3]], [[1, 2, float('nan'), 4]],
                                    [[1, 2, True, 4]]])
def test_missing_or_invalid_heads_unknown_even_with_known_actor_bbox(heads):
    ctx = context('unverified-head', 0, 4)
    actor = ctx['plan']['framing_actors'][0]
    actor.pop('heads')
    if heads is not None:
        actor['heads'] = heads
    enriched, report = layout_captions([cap()], [ctx], res=900)
    assert report[0]['status'] == 'unknown'
    assert report[0]['unknown_frames'] == 4
    assert report[0]['checked_frames'] == 0
    assert enriched[0]['caption_pos'] == 'bottom'


def test_one_unknown_actor_keeps_group_unknown():
    ctx = context('partially-known-group', 0, 4)
    ctx['plan']['framing_actors'].append({'bbox': [800, 100, 200, 600], 'base': [900, 700]})
    ctx['plan']['framing_motion'].append([(0, 1, 1, 0)] * 4)
    _, report = layout_captions([cap()], [ctx], res=900)
    assert report[0]['status'] == 'unknown'
    assert report[0]['overlap']['top'] > 0  # Retain evidence for known heads.
    assert report[0]['unknown_frames'] == 4


def test_explicit_head_motion_uses_original_actor_pivot():
    ctx = context('moving-head', 0, 4, y=400)
    actor = ctx['plan']['framing_actors'][0]
    actor['heads'] = [[300, 400, 400, 100]]
    ctx['plan']['framing_motion'][0][-1] = (0, 1, 2, 0)
    _, report = layout_captions([cap()], [ctx], res=900)
    assert report[0]['overlap']['top'] > 0
    assert report[0]['status'] == 'clear'
    assert report[0]['checked_frames'] == 4


def test_known_clear_auto_tie_prefers_bottom_with_scoped_coverage():
    enriched, report = layout_captions([cap()], [context('middle', 0, 4, y=400)], res=900)
    assert report[0]['overlap'] == {'top': 0, 'bottom': 0}
    assert enriched[0]['caption_pos'] == 'bottom'
    assert report[0]['status'] == 'clear'
    assert report[0]['coverage'] == 'detected_actor_heads_only'
    assert report[0]['plate_figures_unverified'] is True


def test_known_bottom_collision_selects_top():
    enriched, report = layout_captions([cap()], [context('low', 0, 4, y=780)], res=900)
    assert report[0]['overlap']['bottom'] > report[0]['overlap']['top']
    assert enriched[0]['caption_pos'] == 'top'


def test_unknown_report_never_claims_plate_coverage():
    enriched, report = layout_captions([cap()], [])
    assert enriched[0]['caption_pos'] == 'bottom'
    assert report[0]['status'] == 'unknown'
    assert report[0]['unresolved'] is True
    assert report[0]['coverage'] == 'detected_actor_heads_only'
    assert report[0]['plate_figures_unverified'] is True
