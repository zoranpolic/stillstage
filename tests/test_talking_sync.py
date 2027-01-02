"""Array-only advisory contracts; no sound/media generation."""
import json
import pytest
from stillstage.talking_sync import analyze_activity


def bursts():
 x=[0.]*192
 for start,length,level in [(9,7,.4),(32,13,1.),(68,9,.7),(105,16,.9),(150,11,.6)]:x[start:start+length]=[level]*length
 return x


def test_aligned():
 x=bursts();r=analyze_activity(x,x,24)
 assert r['status']=='pass' and r['lag_frames']==0 and r['correlation']==pytest.approx(1)
 assert r['loud_open_ratio']==1 and r['short_pose_runs'] is None
 json.dumps(r,allow_nan=False)


def test_delayed_six_positive():
 x=bursts();r=analyze_activity(x,[0.]*6+x[:-6],24)
 assert r['lag_frames']==6 and r['status']=='fail'


def test_trim_and_correction():
 x=bursts();assert analyze_activity(x,x[5:]+[0.]*5,24)['lag_frames']==-5
 assert analyze_activity(x,x,24)['status']=='pass'


def test_dead_mouth():
 r=analyze_activity(bursts(),[0.]*192,24)
 assert r['status']=='fail' and r['loud_open_ratio']==0
 assert r['correlation'] is None and r['lag_frames'] is None


@pytest.mark.parametrize('x',[[0.]*32,[1.]*32,[0.]*3])
def test_unmeasurable(x):
 r=analyze_activity(x,[0.]*len(x),24)
 assert r['status']=='unknown' and r['correlation'] is None


def test_periodic_ties():
 x=[0.,0.,1.,1.]*32;r=analyze_activity(x,x,24,max_lag=8)
 assert r['status']=='unknown' and 'ambiguous_lag' in r['reasons']


def test_boundary():
 x=bursts();r=analyze_activity(x,[0.]*12+x[:-12],24)
 assert r['status']=='unknown' and 'lag_search_boundary' in r['reasons']


def test_label_runs():
 x=bursts();labels=['REST']*192;labels[30]='O';labels[60:62]=['E']*2
 assert analyze_activity(x,x,24,pose_labels=labels)['short_pose_runs']==1


@pytest.mark.parametrize('kwargs',[{'fps':True},{'fps':0},{'fps':float('nan')},{'max_lag':True},{'max_lag':0},{'max_lag':1.5}])
def test_controls(kwargs):
 args={'fps':24};args.update(kwargs)
 with pytest.raises(ValueError):analyze_activity(bursts(),bursts(),**args)


@pytest.mark.parametrize('a,o',[([1,float('nan')],[0,1]),([1,float('inf')],[0,1]),([-1,1],[0,1]),([0,1],[0,1.1]),([0,1],[0])])
def test_arrays(a,o):
 with pytest.raises(ValueError):analyze_activity(a,o,24)


def test_constant_opening_unknown():
 r=analyze_activity(bursts(),[1.]*192,24)
 assert r['status']=='unknown' and r['correlation'] is None


def test_empty_arrays_unknown_and_json_finite():
 r=analyze_activity([],[],24)
 assert r['status']=='unknown'
 json.dumps(r,allow_nan=False)


@pytest.mark.parametrize('labels',[[],['REST']*191,[None]*192])
def test_labels_validation(labels):
 with pytest.raises(ValueError):analyze_activity(bursts(),bursts(),24,pose_labels=labels)


def test_large_finite_audio_does_not_overflow():
 x=bursts();r=analyze_activity([v*1e308 for v in x],x,24)
 assert r['status']=='pass'
 json.dumps(r,allow_nan=False)


def test_input_data_unchanged():
 x=bursts();before=list(x)
 analyze_activity(x,x,24)
 assert x==before


def test_unrepresentable_activity_is_value_error():
 with pytest.raises(ValueError):analyze_activity([0,10**1000]*16,[0,1]*16,24)


def test_unrepresentable_fps_is_value_error():
 with pytest.raises(ValueError):analyze_activity(bursts(),bursts(),10**1000)


def test_unreportable_max_lag_is_value_error():
 with pytest.raises(ValueError):analyze_activity(bursts(),bursts(),24,max_lag=10**5000)


def irregular(length=48):
 return [((i*17+i*i%13)%29)/29 for i in range(length)]


@pytest.mark.parametrize('open_count',[1,47])
def test_near_constant_open_fraction_is_unknown_but_keeps_measurements(open_count):
 openings=[1. if i<open_count else 0. for i in range(48)]
 r=analyze_activity(irregular(),openings,24)
 assert r['status']=='unknown' and 'low_opening_variance' in r['reasons']
 assert r['lag_frames'] is not None and r['correlation'] is not None


@pytest.mark.parametrize('open_count',[10,90])
def test_variance_guard_thresholds_are_strict(open_count):
 r=analyze_activity(irregular(100),[1.]*open_count+[0.]*(100-open_count),24)
 assert 'low_opening_variance' not in r['reasons']


@pytest.mark.parametrize('lag',[-11,11])
def test_one_step_inside_search_edge_is_unknown(lag):
 x=bursts();opening=([0.]*lag+x[:-lag]) if lag>0 else x[-lag:]+[0.]*(-lag)
 r=analyze_activity(x,opening,24)
 assert r['lag_frames']==lag and r['status']=='unknown'
 assert 'lag_search_boundary' in r['reasons']


def test_effective_support_edge_one_step_margin():
 x=irregular(16);r=analyze_activity(x,[0.]*7+x[:-7],24,max_lag=12)
 assert r['lag_frames']==7 and 'lag_support_boundary' in r['reasons']
 assert r['status']=='unknown'


def test_all_closed_special_case_precedes_variance_guard():
 r=analyze_activity(irregular(),[0.]*48,24)
 assert r['status']=='fail' and r['reasons']==['dead_mouth']
 assert r['opening_fraction']==0


def test_all_open_is_unknown_not_false_lag():
 r=analyze_activity(irregular(),[1.]*48,24)
 assert r['status']=='unknown' and 'low_opening_variance' in r['reasons']
 assert r['lag_frames'] is None and r['correlation'] is None


@pytest.mark.parametrize('lag',[-10,10])
def test_two_steps_inside_edge_retains_measurement_failure(lag):
 x=bursts();opening=([0.]*lag+x[:-lag]) if lag>0 else x[-lag:]+[0.]*(-lag)
 r=analyze_activity(x,opening,24)
 assert r['lag_frames']==lag and r['status']=='fail'
 assert 'lag_search_boundary' not in r['reasons']
 assert r['thresholds']['edge_margin_frames']==1


def decision_peak(monkeypatch,lag,correlation):
 from stillstage import talking_sync as module
 values=iter(correlation if candidate==lag else -1. for candidate in range(-12,13))
 monkeypatch.setattr(module,'_correlation',lambda *args:next(values))


@pytest.mark.parametrize('lag',[0,1,5])
def test_weak_peak_is_unknown_not_confirmed_defect(monkeypatch,lag):
 decision_peak(monkeypatch,lag,.49)
 r=analyze_activity(bursts(),bursts(),24)
 assert r['status']=='unknown' and r['lag_frames']==lag and r['correlation']==.49
 assert 'weak_correlation' in r['reasons'] and 'lag_exceeds_threshold' not in r['reasons']


@pytest.mark.parametrize('lag,status',[(1,'pass'),(2,'fail'),(-1,'pass'),(-2,'fail')])
def test_confident_exact_half_correlation_and_lag_threshold(monkeypatch,lag,status):
 decision_peak(monkeypatch,lag,.5)
 assert analyze_activity(bursts(),bursts(),24)['status']==status


@pytest.mark.parametrize('open_count,warning',[(5,True),(6,False)])
def test_loud_open_ratio_is_warning_only_at_strict_point_six(monkeypatch,open_count,warning):
 decision_peak(monkeypatch,0,.8)
 audio=[1.]*10+[0.]*30
 opening=[1.]*open_count+[0.]*(10-open_count)+[1.]*10+[0.]*20
 r=analyze_activity(audio,opening,24)
 assert r['status']=='pass' and not r['reasons']
 assert ('low_loud_open_ratio' in r['warnings']) is warning


def test_fixture_free_irregular_audio_retains_finite_unknown_measurements():
 r=analyze_activity(irregular(),[1. if i%5==0 else 0. for i in range(48)],24)
 json.dumps(r,allow_nan=False)
 assert 0 < r['correlation'] < .5 and r['lag_frames']==9
 assert r['status']=='unknown' and 'weak_correlation' in r['reasons']



def test_near_constant_priority_over_confident_lag(monkeypatch):
 decision_peak(monkeypatch,5,.9)
 r=analyze_activity(irregular(),[1.]*47+[0.],24)
 assert r['status']=='unknown' and 'low_opening_variance' in r['reasons']
 assert r['lag_frames']==5 and r['correlation']==.9


def test_edge_priority_over_confident_lag(monkeypatch):
 decision_peak(monkeypatch,11,.9)
 r=analyze_activity(bursts(),bursts(),24)
 assert r['status']=='unknown' and 'lag_search_boundary' in r['reasons']
