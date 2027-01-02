import copy
import numpy as np
import pytest
from stillstage import qa,fast2d
from test_reveal_policy import policy,setup


def check(plan,record,**kwargs):
    return qa.show_through(plan,'source',B=1,solid=1,min_patch=1,reveal_policy=record,**kwargs)


def compare(a,b):
    assert set(a)==set(b)
    for key in a:
        if isinstance(a[key],np.ndarray):assert np.array_equal(a[key],b[key])
        else:assert a[key]==b[key]


def test_defaults_unchanged_and_regions_match_legacy(monkeypatch):
    plan,_=setup(monkeypatch,lambda f:np.s_[2:6,4:5] if f==0 else np.s_[2:6,6:8])
    record=policy();record['regions']=[{'id':'left','owner':'plate','rect':[4,2,6,6]},
                                     {'id':'right','owner':'plate','rect':[6,2,8,6]}]
    expected=check(plan,record,want_mask=True)
    actual=check(plan,record,per_region=True,want_mask=True)
    rows=actual.pop('per_region');compare(expected,actual)
    for row,region in zip(rows,record['regions']):
        compare(row['metrics'],check(plan,dict(record,regions=[region]),want_mask=True))
    assert [r['metrics']['critical_frame'] for r in rows]==[0,1]


@pytest.mark.parametrize('coverage',['complete','partial','unknown'])
def test_missing_inactive_offscreen_region_reference(monkeypatch,coverage):
    plan,_=setup(monkeypatch)
    record=policy();record['coverage']=coverage
    record['regions']=[{'id':'known','owner':'plate','rect':[4,2,8,6]},
                       {'id':'missing','owner':'actor:missing','rect':[4,2,8,6]},
                       {'id':'inactive','owner':'plate','rect':[4,2,8,6],'frames':[8,9]}]
    actual=check(plan,record,per_region=True)
    for row,region in zip(actual['per_region'],record['regions']):
        compare(row['metrics'],check(plan,dict(record,regions=[region])))


def test_batch_native_matches_legacy_every_result(tmp_path,monkeypatch):
    from PIL import Image
    source=tmp_path/'source.png';plate=tmp_path/'plate.png';actor=tmp_path/'actor.png'
    Image.new('RGB',(64,36),'white').save(source);Image.new('RGB',(64,36),'black').save(plate)
    array=np.zeros((36,64,4),np.uint8);array[8:24,16:48]=[0,0,0,128];Image.fromarray(array).save(actor)
    meta={'png':str(actor),'base':[32,24],'bbox':[16,8,32,16]}
    plan={'W':64,'H':36,'res':36,'plate':str(plate),'actors':[meta],
          'camera':[(32,18,1)]*3,'motion':[[(0,1,1,0),(0,1,1,1),(0,1,1,-1)]],
          'framing_actors':[meta],'framing_motion':[[(0,1,1,0)]*3],'interp':'cubic'}
    record=dict(policy(),source_size=[64,36],regions=[{'id':'left','owner':'plate','rect':[16,8,32,24]},
                                                    {'id':'right','owner':'plate','rect':[32,8,48,24]}])
    before=copy.deepcopy(plan)
    legacy=qa.show_through(plan,str(source),reveal_policy=record,want_mask=True)
    calls=[];original=fast2d._load
    def load(path):calls.append(path);return original(path)
    monkeypatch.setattr(fast2d,'_load',load)
    actual=qa.show_through(plan,str(source),reveal_policy=record,want_mask=True,batch_frames=True,per_region=True)
    rows=actual.pop('per_region');compare(legacy,actual)
    # coverage still loads alpha each frame; persistent RGB compositors load actor twice.
    assert calls.count(str(plate))==1 and calls.count(str(source))==1
    for row,region in zip(rows,record['regions']):
        compare(row['metrics'],qa.show_through(plan,str(source),reveal_policy=dict(record,regions=[region]),want_mask=True))
    assert before==plan


def test_batch_early_iterator_end_unknown_and_closed(monkeypatch):
    plan,_=setup(monkeypatch);closed=[]
    def frames(one):
        try:
            if one['plate']=='source':return
            yield np.zeros((9,16,3),np.uint8)
        finally:closed.append(one['plate'])
    monkeypatch.setattr(fast2d,'frames',frames)
    actual=check(plan,policy(),batch_frames=True,per_region=True)
    assert actual['reveal_status']=='unknown'
    assert actual['per_region'][0]['metrics']['reveal_status']=='unknown'
    assert sorted(closed)==['filled','source']


def test_offscreen_and_missing_bound_proof_match_reference(monkeypatch):
    plan,_=setup(monkeypatch)
    record=policy();record['prepared_scene_sha256']='b'*64
    record['regions']=[{'id':'offscreen','owner':'plate','rect':[4,2,8,6]},
        {'id':'unverified','owner':{'actor_index':0,'layer_sha256':'c'*64,'bbox':[0,0,16,9],'base':[8,9]},'rect':[4,2,8,6]}]
    plan['camera']=[(100,100,1)]*3
    result=check(plan,record,per_region=True)
    for row,region in zip(result['per_region'],record['regions']):
        compare(row['metrics'],check(plan,dict(record,regions=[region])))
        assert row['metrics']['reveal_status']=='unknown'


def test_no_actors_early_return_reference(monkeypatch):
    plan,_=setup(monkeypatch);plan['actors']=[];plan['motion']=[]
    record=policy()
    result=check(plan,record,per_region=True,batch_frames=True)
    rows=result.pop('per_region');compare(result,check(plan,record))
    compare(rows[0]['metrics'],check(plan,record))


def test_generator_factory_failure_unknown(monkeypatch):
    plan,_=setup(monkeypatch)
    def fail(*args,**kwargs):raise ValueError('factory unavailable')
    monkeypatch.setattr(fast2d,'frames',fail)
    result=check(plan,policy(),batch_frames=True,per_region=True)
    assert result['reveal_status']=='unknown'
    assert result['per_region'][0]['metrics']['reveal_status']=='unknown'
