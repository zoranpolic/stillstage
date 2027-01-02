"""Neutral source-support locating guide; no images/codec/model work."""
import copy
import numpy as np
import pytest
from stillstage.reveal_map import source_reveal_union


def fixture(states=None):
 a=np.zeros((12,20),np.uint8);a[3:9,4:10]=255
 states=states or [(0,1,1,0)]*3
 p={'W':20,'H':12,'actors':[{'base':[7,9]}],'motion':[states],'camera':[(10,6,1)]*len(states)}
 return p,a


def test_no_reveal_and_input_preserved():
 p,a=fixture();before=a.copy();plan=copy.deepcopy(p)
 r=source_reveal_union(p,[a])
 assert r['source_union_pixels']==0 and not r['mask'].any()
 assert p==plan and np.array_equal(a,before)
 assert r['scope']=='source_space_locating_guide'


def test_exact_strip_and_untransformed_rest():
 p,a=fixture([(0,1,1,2)]*3)
 r=source_reveal_union(p,[a]);expected=np.zeros_like(a,dtype=bool);expected[3:9,4:6]=True
 assert np.array_equal(r['mask'],expected)
 assert r['source_union_pixels']==12 and r['bbox']==[4,3,6,9]
 assert r['source_union_fraction']==pytest.approx(12/240)


def test_actors_combined_before_subtraction():
 p,a=fixture([(0,1,1,2)]*3);p['actors'].append({'base':[7,9]});p['motion'].append([(0,1,1,0)]*3)
 assert source_reveal_union(p,[a,a.copy()])['source_union_pixels']==0


def test_camera_does_not_change_locating_guide():
 p,a=fixture([(0,1,1,2)]*3);first=source_reveal_union(p,[a]);p['camera']=[(900,-100,.5)]*3
 assert np.array_equal(first['mask'],source_reveal_union(p,[a])['mask'])


def test_fractional_alpha_is_only_threshold_support():
 p,a=fixture([(0,1,1,2)]*3);a[a>0]=127
 assert source_reveal_union(p,[a],127)['source_union_pixels']==0
 assert source_reveal_union(p,[a],126)['source_union_pixels']==12
 assert 'fractional' in ' '.join(source_reveal_union(p,[a])['limitations'])


def test_no_layers_is_not_clear():
 p,_=fixture();p['actors']=[];p['motion']=[]
 assert source_reveal_union(p,[])['status']=='no_moving_layers'


@pytest.mark.parametrize('scale',[.5,1,1.5])
def test_finite_scales_bounded(scale):
 p,a=fixture([(0,scale,scale,0)]*3)
 r=source_reveal_union(p,[a]);assert r['mask'].shape==a.shape and 0<=r['source_union_fraction']<=1


@pytest.mark.parametrize('fault',['shape','nan','window','base','count','threshold'])
def test_invalid_data(fault):
 p,a=fixture();threshold=127
 if fault=='shape':a=a[:-1]
 if fault=='nan':p['motion'][0][1]=(float('nan'),1,1,0)
 if fault=='window':p['motion'][0]=p['motion'][0][:-1]
 if fault=='base':p['actors'][0]['base']=[True,9]
 if fault=='count':p['actors'].append({'base':[1,1]})
 if fault=='threshold':threshold=True
 with pytest.raises(ValueError):source_reveal_union(p,[a],threshold)


@pytest.mark.parametrize('fault',['motion_entry','camera_window','bbox'])
def test_malformed_geometry_is_value_error(fault):
 p,a=fixture()
 if fault=='motion_entry':p['motion']=[None]
 if fault=='camera_window':p['camera']=None
 if fault=='bbox':p['actors'][0]['bbox']=[0,0,float('nan'),2]
 with pytest.raises(ValueError):source_reveal_union(p,[a])


def test_finite_inputs_with_unrepresentable_transform_are_value_error():
 p,a=fixture([(0,1,1,10**308)]*3)
 p['actors'][0]['base']=[10**308,0]
 with pytest.raises(ValueError,match='unrepresentable actor transform'):source_reveal_union(p,[a])
