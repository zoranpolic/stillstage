"""Prospective opt-in reveal contract; fake renders, no file/model/codec work."""
import copy
import numpy as np
import pytest
from stillstage import qa,fast2d


def policy(**changes):
    return dict(source_size=[16,9],source_sha256='a'*64,coverage='complete',
                regions=[{'id':'edge','owner':'plate','rect':[4,2,8,6],'frames':'all'}],
                max_critical_revealed_pct=0,on_exceeded='safe_original',**changes)


def setup(monkeypatch, changed=None, covered=None):
    actor={'name':'one','bbox':[0,0,16,9],'base':[8,9]}
    plan={'W':16,'H':9,'res':9,'plate':'filled', 'actors':[actor],
          'framing_actors':[actor],'camera':[(8,4.5,1)]*3,
          'motion':[[(0,1,1,0),(0,1,1,1),(0,1,1,2)]],
          'framing_motion':[[(0,1,1,0)]*3]}
    calls=[]
    def frames(one):
        f=int(one['motion'][0][0][3]);calls.append((f,one['plate']))
        image=np.zeros((9,16,3),np.uint8)
        if one['plate']=='filled' and changed is not None:image[changed(f)]=255
        yield image
    monkeypatch.setattr(fast2d,'frames',frames)
    monkeypatch.setattr(fast2d,'coverage',lambda one,f:np.zeros((9,16)) if covered is None else covered(one))
    return plan,calls


def check(plan,**kw):
    return qa.show_through(plan,'source',B=1,solid=1,block_fill=.25,min_patch=1,**kw)


def test_optout_preserves_existing_result_dict(monkeypatch):
    plan,calls=setup(monkeypatch)
    assert check(plan)=={'through_pct':0.0,'revealed_pct':0.0,'frame':0}
    assert {f for f,_ in calls}=={0,2}


def test_policy_invisible_covered_patch_is_zero(monkeypatch):
    plan,_=setup(monkeypatch,None,lambda one:np.ones((9,16)))
    result=check(plan,reveal_policy=policy())
    assert result['critical_revealed_pct']==0
    assert result['reveal_status']=='clear'


def test_known_one_column_strip_is_quarter_of_visible_zone(monkeypatch):
    plan,_=setup(monkeypatch,lambda f:np.s_[2:6,4:5])
    result=check(plan,reveal_policy=policy())
    assert result['critical_revealed_pct']==pytest.approx(25)
    assert result['reveal_status']=='exceeded'


def test_thin_edge_is_not_removed_by_global_morphology(monkeypatch):
    plan,_=setup(monkeypatch,lambda f:np.s_[2:6,4:5])
    result=qa.show_through(plan,'source',B=1,solid=3,min_patch=99,reveal_policy=policy())
    assert result['critical_revealed_pct']==pytest.approx(25)


def test_intermediate_camera_frame_is_checked(monkeypatch):
    plan,calls=setup(monkeypatch,lambda f:np.s_[2:6,4:8] if f==1 else np.s_[0:0,0:0])
    plan['camera'][1]=(8.25,4.5,1)
    result=check(plan,reveal_policy=policy())
    assert result['critical_frame']==1
    assert result['critical_revealed_pct']>0
    assert {f for f,_ in calls}=={0,1,2}


@pytest.mark.parametrize('budget',[-1,101,float('nan'),True])
def test_bad_budget_rejected_before_render(monkeypatch,budget):
    plan,calls=setup(monkeypatch);record=policy();record['max_critical_revealed_pct']=budget
    with pytest.raises(ValueError):check(plan,reveal_policy=record)
    assert calls==[]


def test_unknown_owner_is_not_zero_clearance(monkeypatch):
    plan,_=setup(monkeypatch);record=policy();record['regions'][0]['owner']='actor:missing'
    result=check(plan,reveal_policy=record)
    assert result['reveal_status']=='unknown'
    assert result['critical_revealed_pct'] is None


def test_policy_data_is_not_mutated(monkeypatch):
    plan,_=setup(monkeypatch);record=policy();before=copy.deepcopy(record)
    check(plan,reveal_policy=record)
    assert record==before


@pytest.mark.parametrize('mutation',[{'source_size':[17,9]}, {'source_sha256':'invalid'}, {'on_exceeded':'invented'}])
def test_invalid_bound_policy_is_rejected(monkeypatch,mutation):
    plan,calls=setup(monkeypatch);record=policy();record.update(mutation)
    with pytest.raises(ValueError):check(plan,reveal_policy=record)
    assert calls==[]


def test_no_visible_zone_is_unknown(monkeypatch):
    plan,_=setup(monkeypatch);plan['camera']=[(100,100,1)]*3
    result=check(plan,reveal_policy=policy())
    assert result['reveal_status']=='unknown'
    assert result['critical_revealed_pct'] is None


def test_report_policy_measures_without_changing_plan(monkeypatch):
    plan,_=setup(monkeypatch,lambda f:np.s_[2:6,4:5]);before=copy.deepcopy(plan)
    record=policy();record['on_exceeded']='report'
    result=check(plan,reveal_policy=record)
    assert result['reveal_status']=='exceeded'
    assert plan==before


def test_intermediate_through_remains_visible_to_policy_caller(monkeypatch):
    plan,_=setup(monkeypatch,lambda f:np.s_[2:6,4:8] if f==1 else np.s_[0:0,0:0],lambda one:np.ones((9,16)))
    result=check(plan,reveal_policy=policy())
    assert result['through_pct']==0
    assert result['trajectory_through_pct']>0
    assert result['trajectory_revealed_pct']==0
    assert result['critical_revealed_pct']==0



def test_fractional_visible_fill_exceeds_even_when_global_filter_discards(monkeypatch):
    plan,_=setup(monkeypatch,lambda f:np.s_[2:6,4:8],lambda one:np.full((9,16),.5))
    original=fast2d.frames
    def translucent(one):
        for image in original(one):yield (image.astype(np.float32)*.5).astype(np.uint8)
    monkeypatch.setattr(fast2d,'frames',translucent)
    result=qa.show_through(plan,'source',B=1,solid=3,min_patch=99,reveal_policy=policy())
    assert result['trajectory_through_pct']==0
    assert result['critical_revealed_pct']==0
    assert result['critical_through_pct']==100
    assert result['critical_visible_fill_pct']==100
    assert result['reveal_status']=='exceeded'
    assert result['reveal_reasons']==['critical_show_through']


def test_nonfinite_pixel_or_coverage_is_unknown(monkeypatch):
    plan,_=setup(monkeypatch,covered=lambda one:np.full((9,16),np.nan))
    result=check(plan,reveal_policy=policy())
    assert result['reveal_status']=='unknown'
    assert result['critical_through_pct'] is None


def test_visible_fill_is_not_sum_of_unrelated_frame_maxima(monkeypatch):
    coverage=np.zeros((9,16));coverage[:,4:6]=1
    plan,_=setup(monkeypatch,lambda f:np.s_[2:6,4:6] if f==0 else np.s_[2:6,6:8],lambda one:coverage)
    result=check(plan,reveal_policy=policy())
    assert result['critical_through_pct']==50
    assert result['critical_revealed_pct']==50
    assert result['critical_visible_fill_pct']==50


def test_each_metric_reports_its_own_peak_frame(monkeypatch):
    coverage=np.zeros((9,16));coverage[:,4:6]=1
    plan,_=setup(monkeypatch,lambda f:np.s_[2:6,4:5] if f==0 else np.s_[2:6,6:8],lambda one:coverage)
    result=check(plan,reveal_policy=policy())
    assert result['critical_through_pct']==25
    assert result['critical_revealed_pct']==result['critical_visible_fill_pct']==50
    assert result['critical_through_frame']==0
    assert result['critical_frame']==result['critical_visible_fill_frame']==1
    assert result['critical_through_region']==result['critical_region']==result['critical_visible_fill_region']=='edge'
