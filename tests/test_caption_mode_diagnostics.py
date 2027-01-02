"""Caption mode/override controls; neutral metadata, no render or source reads."""
from stillstage.caption_bindings import prepared_identity
from stillstage.caption_protection import validate,mapped_regions
from stillstage.captions import layout_captions
from test_caption_layout import cap
from test_caption_protection import protected,record
from test_caption_layer_binding import fixture


def test_existing_side_with_partial_coverage_returns_unknown():
    ctx=protected(record(coverage='partial'))
    rows,report=layout_captions([cap(caption_pos='bottom',caption_side='left')],[ctx],res=900)
    assert rows[0]['caption_side']=='left'
    assert report[0]['action_status']=='unknown' and report[0]['status']=='unknown'
    assert report[0]['side']=='left'


def test_camera_only_rejects_actor_binding_but_accepts_plate():
    rec,plan=fixture();plan['_caption_actual_mode']='camera_only_original'
    rec=validate(rec,[1600,900],rec['source_sha256'])
    boxes,unknown=mapped_regions(rec,plan,0,900)
    assert not boxes and unknown
    for zone in rec['regions']:zone['owner']='plate'
    boxes,unknown=mapped_regions(rec,plan,0,900)
    assert boxes and not unknown


def test_safe_replaced_reason_and_actual_mode_are_reported():
    rec,plan=fixture();plan['_caption_actual_mode']='camera_only_original'
    proof=prepared_identity(rec,plan)
    assert proof['status']=='unknown' and proof['reason']=='safe_replaced'
    plan['_caption_prepared_identity']=proof
    ctx={'name':'neutral','out_start':0,'out_end':4,'plan':plan,
         'actual_mode':'camera_only_original','caption_protection':rec}
    _,report=layout_captions([cap()],[ctx],res=900)
    observed=report[0]['action_sources'][0]
    assert observed['actual_mode']=='camera_only_original'
    assert observed['prepared_binding']['reason']=='safe_replaced'
