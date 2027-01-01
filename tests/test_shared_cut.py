import json
from pathlib import Path
import numpy as np
import pytest
from stillstage import cut,review,shared_review
from test_safe_backend import setup_backend,low_stats


@pytest.fixture
def fixture(tmp_path,monkeypatch):
    source,_=setup_backend(tmp_path,monkeypatch,low_stats());calls=[];mode={'decode_error':False,'jpeg_error':False}
    def join(parts,out,*a,**kw):
        (tmp_path/'out/first-cut.mp4').write_bytes(b'unchanged-final-movie')
    monkeypatch.setattr(cut.assemble,'join_exact',join)
    monkeypatch.setattr(cut.assemble,'finish_command',lambda *a,**kw:['ffmpeg'])
    monkeypatch.setattr(cut,'layout_captions',lambda caps,*a:(caps,{}))
    def clock(path,expected):
        calls.append(('clock',expected));return {'encoded_frames':24,'expected_frames':expected,'clock_ok':expected==24}
    def edge(*a):calls.append(('legacy_edge',));return {'dark_top_frames':3,'dark_bottom_frames':4}
    monkeypatch.setattr(cut.qa,'clock',clock);monkeypatch.setattr(cut.qa,'dark_edge_frames',edge)
    def decode(path,caps,total,**kwargs):
        calls.append(('shared',total))
        if mode['decode_error']:raise RuntimeError('partial stream')
        return {'dark_top_frames':1,'dark_bottom_frames':2,'caption_tiles':{0:np.zeros((2,2,3),np.uint8)},
                'caption_cues':caps,'caption_mids':[0],'caption_unique_frames':[0], 'caption_count':len(caps),
                'edge_bytes':2*total,'edge_raw_sha256':'bound','owned_cleanup':{'owned_cleanup_pass':True,'remaining_members':{}},'clock_checked':False}
    def jpeg(*a):
        calls.append(('shared_jpeg',))
        if mode['jpeg_error']:raise OSError('JPEG write failed')
        return None
    def caption(*a):calls.append(('legacy_caption',));return None
    monkeypatch.setattr(shared_review,'decode_final_samples',decode);monkeypatch.setattr(shared_review,'_write_caption_sheet',jpeg)
    monkeypatch.setattr(review,'caption_sheet',caption);monkeypatch.setattr(review,'review_sheet',lambda *a:None)
    spec={'fps':24,'shots':[{'name':'one','src':str(source),'frames':24}], 'captions':[{'start':0,'end':12,'text':'Neutral'}]}
    def run():
        path=tmp_path/'shots.json';path.write_text(json.dumps(spec))
        return cut.cut(str(path),str(tmp_path/'out'),workers=1,smear=False)
    return run,calls,mode,spec,tmp_path


def test_shared_replaces_only_duplicate_decode_and_keeps_spec_clock(fixture):
    run,calls,_,spec,root=fixture;spec['expected_frames']=25
    result=run()
    assert calls==[('clock',25),('shared',24),('shared_jpeg',)]
    assert result['clock_ok'] is False and result['final_decode']['edge_bytes']==48
    assert result['dark_top_frames']==1 and result['dark_bottom_frames']==2
    assert 'caption_tiles' not in result['final_decode']
    assert (root/'out/first-cut.mp4').read_bytes()==b'unchanged-final-movie'
    saved=json.loads((root/'out/report.json').read_text());assert saved['final_decode']['mode']=='shared'


def test_caption_jpeg_failure_is_advisory_without_decode_retry(fixture):
    run,calls,mode,_,_=fixture;mode['jpeg_error']=True
    result=run()
    assert result['clock_ok'] and result['dark_top_frames']==1
    assert result['caption_sheet'] is None and 'JPEG write failed' in result['caption_sheet_error']
    assert calls==[('clock',24),('shared',24),('shared_jpeg',)]


def test_launched_shared_failure_is_fatal_never_advisory_or_legacy_retry(fixture):
    run,calls,mode,_,root=fixture;mode['decode_error']=True
    with pytest.raises(RuntimeError,match='partial stream'):run()
    assert calls==[('clock',24),('shared',24)]
    assert not(root/'out/report.json').exists()


@pytest.mark.parametrize('caps,reason',[([], 'no_valid_captions'),([{'start':.5,'end':3}], 'unsupported_caption_clock'),([{'start':-1,'end':3}], 'caption_outside_scheduled_clock')])
def test_no_or_unsupported_captions_select_legacy_before_shared_launch(fixture,caps,reason):
    run,calls,_,spec,_=fixture;spec['captions']=caps
    result=run()
    assert calls==[('clock',24),('legacy_edge',),('legacy_caption',)]
    assert result['final_decode']=={'mode':'legacy','reason':reason}
    assert result['clock_ok'] and result['dark_top_frames']==3


def test_unsupported_platform_is_prelaunch_legacy_qualification(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(shared_review,'os',SimpleNamespace(name='unsupported'))
    assert shared_review.eligible_captions([{'start':0,'end':4}],12,1080)==(False,'platform_without_posix_pipes')
