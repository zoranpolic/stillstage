"""Neutral source-space diagnostics, not semantic ownership proof."""
import copy
import numpy as np
import pytest
from stillstage.caption_zones import analyze_zones


def inputs(alphas, rect=None):
    h,w=alphas[0].shape[:2] if alphas else (2,2)
    record={'source_size':[w,h],'source_sha256':'a'*64,'prepared_scene_sha256':'b'*64,
            'coverage':'partial','regions':[{'id':'zone','rect':rect or [0,0,w,h],'frames':[1,3],'kind':'held_prop'}]}
    actors=[{'bbox':[0,0,w,h],'base':[w/2,h],'layer_sha256':format(i+1,'064x'),'prop':True} for i in range(len(alphas))]
    return record,actors,alphas


def test_solid_prop_suggests_bound_owner_without_upgrading_coverage():
    result=analyze_zones(*inputs([np.full((2,2),255,np.uint8)]),frames=4);row=result['regions'][0]
    assert row['layers'][0]['alpha_mass_fraction']==1 and row['layers'][0]['opaque_fraction']==1
    assert row['suggestion']['owner']['actor_index']==0 and row['suggestion']['needs_author_acceptance'] is True
    assert result['coverage']=='partial' and row['frames']==[1,3] and row['layers'][0]['prop'] is True


def test_fractional_alpha_support_is_not_opaque_ownership():
    row=analyze_zones(*inputs([np.full((2,2),128,np.uint8)]))['regions'][0]
    assert row['layers'][0]['alpha_mass_fraction']==pytest.approx(128/255)
    assert row['layers'][0]['support_fraction']==1 and row['layers'][0]['fractional_fraction']==1
    assert row['suggestion'] is None and 'fractional_alpha' in row['reasons']
    assert row['layers'][0]['candidate']['needs_author_acceptance'] is True
    assert row['layers'][0]['candidate']['accepted'] is False


def test_disjoint_halves_are_mixed_not_one_owner():
    a=np.array([[255,0],[255,0]],np.uint8);b=np.fliplr(a).copy()
    row=analyze_zones(*inputs([a,b]))['regions'][0]
    assert [x['support_fraction'] for x in row['layers']]==[.5,.5]
    assert row['overlap_fraction']==0 and row['uncovered_fraction']==0
    assert row['suggestion'] is None and 'mixed_support' in row['reasons'] and row['tied_top_candidates']==[0,1]


def test_duplicate_opaque_layers_are_occluded_and_tied_not_accepted():
    row=analyze_zones(*inputs([np.full((2,2),255,np.uint8)]*2))['regions'][0]
    assert row['overlap_fraction']==1 and row['layers'][0]['overlap_fraction']==1
    assert row['suggestion'] is None and 'overlapping_layers' in row['reasons']


def test_uncovered_is_only_plate_candidate():
    row=analyze_zones(*inputs([np.zeros((2,2),np.uint8)]))['regions'][0]
    assert row['plate_candidate_uncovered_fraction']==1 and row['suggestion'] is None and 'uncovered' in row['reasons']


def test_fractional_boundaries_use_pixel_intersection_area():
    row=analyze_zones(*inputs([np.array([[255,0]],np.uint8)],[.5,0,1.25,1]))['regions'][0]
    assert row['area']==.75 and row['layers'][0]['alpha_mass_fraction']==pytest.approx(2/3)
    assert row['uncovered_fraction']==pytest.approx(1/3)


def test_rgba_alpha_equivalence_merged_regions_and_input_preservation():
    a=np.full((2,2),255,np.uint8);rgba=np.zeros((2,2,4),np.uint8);rgba[:,:,3]=a
    record,actors,layers=inputs([rgba]);record['regions'].append({'id':'second','rect':[0,0,1,1],'frames':'all'})
    before=copy.deepcopy((record,actors));pixels=rgba.copy();result=analyze_zones(record,actors,layers)
    assert [r['suggestion']['owner']['actor_index'] for r in result['regions']]==[0,0]
    assert before==(record,actors) and np.array_equal(rgba,pixels)
    assert result['regions'][0]==analyze_zones(*inputs([a]))['regions'][0]


@pytest.mark.parametrize('rect',[[0,0,0,1],[-1,0,1,1],[0,0,3,1],[0,0,float('nan'),1],[False,0,1,1]])
def test_invalid_rectangles_rejected(rect):
    with pytest.raises(ValueError):analyze_zones(*inputs([np.zeros((2,2),np.uint8)],rect))


@pytest.mark.parametrize('change',['duplicate','window','size','dtype','sha','base','bbox','count'])
def test_invalid_structure_rejected(change):
    record,actors,layers=inputs([np.zeros((2,2),np.uint8)])
    if change=='duplicate':record['regions']*=2
    elif change=='window':record['regions'][0]['frames']=[0,5]
    elif change=='size':layers=[np.zeros((1,2),np.uint8)]
    elif change=='dtype':layers=[np.zeros((2,2),float)]
    elif change=='sha':actors[0]['layer_sha256']='bad'
    elif change=='base':actors[0]['base']=[float('inf'),0]
    elif change=='bbox':actors[0]['bbox']=[0,0,3,2]
    elif change=='count':actors=[]
    with pytest.raises(ValueError):analyze_zones(record,actors,layers,frames=4)


def test_unknown_coverage_and_unbounded_window_are_explicit():
    record,actors,layers=inputs([np.full((2,2),255,np.uint8)])
    del record['coverage'];record['regions'][0]['frames']=[100,200]
    result=analyze_zones(record,actors,layers)
    assert result['coverage']=='unknown' and result['frame_window_validation']=='shape_only'
    assert result['regions'][0]['frames']==[100,200]
    assert 'caller_supplied' in result['binding_scope']


def test_empty_layers_never_auto_selects_plate():
    record,_,_=inputs([]);result=analyze_zones(record,[],[])
    assert result['regions'][0]['plate_candidate_uncovered_fraction']==1
    assert result['regions'][0]['suggestion'] is None and result['regions'][0]['layers']==[]


def test_fractional_two_axes_and_noncontiguous_alpha():
    a=np.array([[255,0],[0,255]],np.uint8);view=a[::-1,::-1]
    row=analyze_zones(*inputs([view],[.5,.5,2,2]))['regions'][0]
    assert row['area']==2.25 and row['layers'][0]['support_fraction']==pytest.approx(1.25/2.25)
    assert np.array_equal(a,np.array([[255,0],[0,255]],np.uint8))


def test_unrepresentably_small_area_refused():
    with pytest.raises(ValueError,match='area'):
        analyze_zones(*inputs([np.ones((2,2),np.uint8)],[0,0,1e-300,1e-300]))


@pytest.mark.parametrize('target',['rect','bbox','base'])
def test_unrepresentable_geometry_is_consistent_value_error(target):
    record,actors,layers=inputs([np.ones((2,2),np.uint8)])
    if target=='rect':record['regions'][0]['rect']=[0,0,10**1000,1]
    else:actors[0][target][0]=10**1000
    with pytest.raises(ValueError):analyze_zones(record,actors,layers)


@pytest.mark.parametrize('kind',[float('nan'),float('inf'),3,{},[],True,''])
def test_kind_is_string_or_none_not_unreportable_metadata(kind):
    record,actors,layers=inputs([np.ones((2,2),np.uint8)]);record['regions'][0]['kind']=kind
    with pytest.raises(ValueError):analyze_zones(record,actors,layers)


@pytest.mark.parametrize('target',['size','window','frames'])
def test_portable_integer_limits_reject_without_clamping(target):
    record,actors,layers=inputs([np.ones((2,2),np.uint8)]);kwargs={}
    if target=='size':record['source_size']=[10**5000,2]
    elif target=='window':record['regions'][0]['frames']=[0,10**5000]
    else:kwargs['frames']=10**5000
    with pytest.raises(ValueError):analyze_zones(record,actors,layers,**kwargs)


def test_maximum_supported_window_is_json_reportable_and_preserved():
    import json
    record,actors,layers=inputs([np.ones((2,2),np.uint8)])
    record['regions'][0]['frames']=[0,2**31-1];record['regions'][0]['kind']=None
    result=analyze_zones(record,actors,layers)
    assert result['regions'][0]['frames']==[0,2**31-1]
    json.dumps(result,allow_nan=False)
