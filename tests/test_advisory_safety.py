import pytest
import numpy as np
from stillstage import backends, review
from test_safe_backend import setup_backend, low_stats

@pytest.mark.parametrize('fail_at,expected', [(2,1.0),(3,.6)])
def test_failed_damp_retains_last_scale(tmp_path,monkeypatch,fail_at,expected):
    source,calls=setup_backend(tmp_path,monkeypatch,low_stats())
    monkeypatch.setattr(backends.motion,'render_shot',lambda *args,**kw: __import__('pathlib').Path(args[2]).write_bytes(b'video'))
    count=[]
    def scan(*args,**kw):
        count.append(1)
        if len(count)==fail_at: raise RuntimeError('probe failed')
        return {'through_pct':0.,'revealed_pct':3.,'frame':0}
    monkeypatch.setattr(backends.qa,'show_through',scan)
    b=backends.LocalBackend(workers=1);b.render_stills([{'name':'x','src':str(source),'frames':24}],str(tmp_path/'out'))
    assert b.risks[0]['motion_scale']==expected
    assert b.contexts[0]['motion_scale']==expected
    assert 'probe failed' in b.risks[0]['show_through']['damping_error']

def test_damped_through_gates_safe(tmp_path,monkeypatch):
    source,calls=setup_backend(tmp_path,monkeypatch,low_stats());count=[]
    def scan(*a,**kw):
        count.append(1);return {'through_pct':0. if len(count)==1 else 2.,'revealed_pct':3.,'frame':0}
    monkeypatch.setattr(backends.qa,'show_through',scan)
    b=backends.LocalBackend(workers=1);b.render_stills([{'name':'x','src':str(source),'frames':24}],str(tmp_path/'out'))
    assert b.risks[0]['actual_mode']=='camera_only_original'
    assert 'show_through' in b.risks[0]['reasons']

def test_review_write_false_raises(tmp_path,monkeypatch):
    import cv2
    clip=tmp_path/'x.mp4';clip.write_bytes(b'video')
    monkeypatch.setattr(review.qa if hasattr(review,'qa') else backends.qa,'_frames',lambda *a:{1:np.zeros((10,10,3),np.uint8)})
    monkeypatch.setattr(cv2,'imwrite',lambda *a,**kw:False)
    with pytest.raises(OSError,match='could not write'):
        review.review_sheet({'smear_flagged':['x']},[{'name':'x','frames':2}],[str(clip)],{},str(tmp_path/'sheet.jpg'))
