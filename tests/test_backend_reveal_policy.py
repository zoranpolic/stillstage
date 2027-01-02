"""Opt-in backend policy orchestration, fake QA/render only."""
import copy,hashlib,json
from pathlib import Path
import pytest
from stillstage import backends
from test_safe_backend import setup_backend,low_stats


@pytest.fixture(autouse=True)
def regular_reader(monkeypatch):
 import sys,types
 module=types.ModuleType('stillstage.caption_bindings')
 module.read_regular=lambda path:(Path(path).read_bytes(),hashlib.sha256(Path(path).read_bytes()).hexdigest())
 monkeypatch.setitem(sys.modules,'stillstage.caption_bindings',module)


def policy(action='safe_original'):
 return {'source_size':[160,90],'source_sha256':'a'*64,'coverage':'complete','regions':[],
         'max_critical_revealed_pct':1.,'on_exceeded':action}

def observation(value,through=0):return {'critical_revealed_pct':value,'trajectory_through_pct':through,'critical_through_pct':0,'reveal_status':'clear' if value<=1 else 'exceeded'}
def decision():return {'fallback':False,'reasons':[]}


def test_original_gate_has_priority_and_never_measures():
 original={'fallback':True,'reasons':['show_through']}
 result,scale,report=backends._apply_reveal_policy(original,policy(),1,lambda s:pytest.fail('revived original'))
 assert result==original and report['status']=='not_evaluated_original_fallback'


def test_ordered_nonmonotonic_measurements_not_extrapolated():
 seen=[];values={1.:2,.6:4,.35:.5}
 def measure(s):seen.append(s);return observation(values[s])
 result,scale,report=backends._apply_reveal_policy(decision(),policy(),1,measure)
 assert seen==[1,.6,.35] and scale==.35 and not result['fallback']
 assert report['motion_reduced'] and report['action_not_performed_as_requested']


def test_existing_damping_starts_there_and_only_tries_smaller():
 seen=[]
 result,scale,report=backends._apply_reveal_policy(decision(),policy(),.6,lambda s:seen.append(s) or observation(2 if s==.6 else 0))
 assert seen==[.6,.35] and scale==.35


@pytest.mark.parametrize('action',['report','safe_original'])
def test_unknown_never_passes(action):
 result,scale,report=backends._apply_reveal_policy(decision(),policy(action),1,lambda s:{'reveal_status':'unknown','critical_revealed_pct':0,'trajectory_through_pct':0})
 assert result['fallback']==(action=='safe_original') and report['status']=='unknown'


def test_report_only_leaves_original_motion_and_does_not_try_more():
 seen=[];result,scale,report=backends._apply_reveal_policy(decision(),policy('report'),.6,lambda s:seen.append(s) or observation(5))
 assert seen==[.6] and scale==.6 and not result['fallback'] and report['status']=='exceeded'


def test_trajectory_through_wins_even_with_critical_clear():
 result,scale,report=backends._apply_reveal_policy(decision(),policy('report'),1,lambda s:observation(0,5))
 assert result['fallback'] and 'show_through' in result['reasons'] and report['status']=='original_through_gate'


def test_measure_error_is_unknown_and_explicit_safe_original():
 def bad(s):raise OSError('measurement unavailable')
 result,scale,report=backends._apply_reveal_policy(decision(),policy(),1,bad)
 assert result['fallback'] and report['status']=='unknown' and all(a['measurement']['error_type']=='OSError' for a in report['attempts'])


def test_optin_bypasses_both_memos_and_binds_render_plan(tmp_path,monkeypatch):
 src,calls=setup_backend(tmp_path,monkeypatch,low_stats());p=policy('report');p['source_sha256']=hashlib.sha256(src.read_bytes()).hexdigest()
 observed=[]
 def qa(plan,source,**kw):
  observed.append(kw);return dict(through_pct=0,revealed_pct=0,frame=0,**(observation(0) if kw else {}))
 monkeypatch.setattr(backends.qa,'show_through',qa)
 monkeypatch.setattr(backends.LocalBackend,'_gate_key',lambda *a:pytest.fail('legacy gate used'))
 monkeypatch.setattr(backends.LocalBackend,'_shared_gate_key',lambda *a:pytest.fail('shared gate used'))
 be=backends.LocalBackend(workers=1);shot={'name':'neutral','src':str(src),'frames':4,'reveal_policy':p}
 be.render_stills([shot],str(tmp_path/'out'))
 assert len(observed)==2 and observed[-1]['reveal_policy']==p
 assert be.contexts[0]['reveal_policy']['record']==p and be.risks[0]['reveal_policy']['status']=='satisfied'
 assert not list((tmp_path/'out').rglob('gate-*.json'))


def test_safe_false_conflict_precedes_render(tmp_path,monkeypatch):
 src,calls=setup_backend(tmp_path,monkeypatch,low_stats());be=backends.LocalBackend(workers=1)
 with pytest.raises(ValueError,match='safe=False'):be.render_stills([{'name':'neutral','src':str(src),'frames':4,'safe':False,'reveal_policy':policy()}],str(tmp_path/'out'))
 assert not calls



def test_prepared_identity_rechecked_and_mismatch_is_unknown(tmp_path,monkeypatch):
 import sys,types
 src,_=setup_backend(tmp_path,monkeypatch,low_stats());p=policy('report');p['source_sha256']=hashlib.sha256(src.read_bytes()).hexdigest();p['regions']=[{'owner':{'actor_index':0}}]
 calls=[];module=types.ModuleType('stillstage.caption_bindings')
 def identity(record,probe):calls.append(1);return {'scene_sha256':'same' if len(calls)==1 else 'changed','actors':[]}
 module.read_regular=lambda path:(Path(path).read_bytes(),hashlib.sha256(Path(path).read_bytes()).hexdigest())
 module.prepared_identity=identity;monkeypatch.setitem(sys.modules,'stillstage.caption_bindings',module)
 def qa(plan,source,**kw):return dict(through_pct=0,revealed_pct=0,frame=0,**(observation(0) if kw else {}))
 monkeypatch.setattr(backends.qa,'show_through',qa)
 be=backends.LocalBackend(workers=1);be.render_stills([{'name':'one','src':str(src),'frames':4,'reveal_policy':p}],str(tmp_path/'out'))
 assert len(calls)==2 and be.risks[0]['reveal_policy']['status']=='unknown'


@pytest.mark.parametrize('bad',[None,{'reveal_status':'clear','critical_revealed_pct':float('nan'),'trajectory_through_pct':0}])
def test_malformed_measurement_is_json_safe_unknown(bad):
 result,_,report=backends._apply_reveal_policy(decision(),policy('report'),1,lambda s:bad)
 assert report['status']=='unknown' and not result['fallback']
 json.dumps(report,allow_nan=False)


@pytest.mark.parametrize('critical,status',[(2,'exceeded'),(None,'clear')])
def test_raw_critical_through_cannot_pass_zero_reveal_budget(critical,status):
 p=policy();p['max_critical_revealed_pct']=0
 measured=observation(0);measured.update(critical_through_pct=critical,reveal_status=status)
 result,_,report=backends._apply_reveal_policy(decision(),p,1,lambda s:measured)
 assert result['fallback'] and report['status']==('unknown' if critical is None else 'exceeded')


def test_source_regular_reader_failure_is_unknown(tmp_path,monkeypatch):
 import sys
 src,_=setup_backend(tmp_path,monkeypatch,low_stats())
 def refuse(path):raise ValueError('not regular')
 monkeypatch.setattr(sys.modules['stillstage.caption_bindings'],'read_regular',refuse)
 be=backends.LocalBackend(workers=1)
 be.render_stills([{'name':'one','src':str(src),'frames':4,'reveal_policy':policy('report')}],str(tmp_path/'out'))
 assert be.risks[0]['reveal_policy']['status']=='unknown'


def test_safe_identity_binds_policy_only_when_present(tmp_path,monkeypatch):
 src,_=setup_backend(tmp_path,monkeypatch,low_stats());be=backends.LocalBackend(workers=1)
 shot={'name':'one','src':str(src),'frames':4}
 be.render_stills([shot],str(tmp_path/'out'));directory=be.layer_dirs[0]
 initial=be._safe_identity(shot,directory,24,1080)
 assert initial==be._safe_identity(dict(shot,reveal_policy=None),directory,24,1080)
 first=be._safe_identity(dict(shot,reveal_policy=policy()),directory,24,1080)
 second=be._safe_identity(dict(shot,reveal_policy=policy('report')),directory,24,1080)
 assert len({initial,first,second})==3


def test_draft_measurement_uses_final_linear_interp(tmp_path,monkeypatch):
 src,_=setup_backend(tmp_path,monkeypatch,low_stats());p=policy('report');p['source_sha256']=hashlib.sha256(src.read_bytes()).hexdigest()
 seen=[]
 def qa(plan,source,**kw):
  if kw:seen.append(plan.get('interp'))
  return dict(through_pct=0,revealed_pct=0,frame=0,**(observation(0) if kw else {}))
 monkeypatch.setattr(backends.qa,'show_through',qa)
 monkeypatch.setattr(backends.motion,'render_shot',lambda d,n,out,*a,**kw:Path(out).write_bytes(b'video'))
 be=backends.LocalBackend(workers=1);be.draft=True
 be.render_stills([{'name':'one','src':str(src),'frames':4,'reveal_policy':p}],str(tmp_path/'out'))
 assert seen==['linear'] and be.contexts[0]['interp']=='linear'


@pytest.mark.parametrize('target',['actor.png','plate.png','scene.json'])
def test_measurement_to_stamp_mutation_never_publishes_receipt(tmp_path,monkeypatch,target):
 src,_=setup_backend(tmp_path,monkeypatch,low_stats());p=policy('report');p['source_sha256']=hashlib.sha256(src.read_bytes()).hexdigest()
 monkeypatch.setattr(backends.qa,'show_through',lambda plan,source,**kw:dict(through_pct=0,revealed_pct=0,frame=0,**(observation(0) if kw else {})))
 original=backends.motion.build_plan;calls=[]
 def build(*args,**kwargs):
  plan=original(*args,**kwargs);calls.append(1)
  if len(calls)==3:
   path=Path(args[1])/target;path.write_bytes(path.read_bytes()+b' ')
  return plan
 monkeypatch.setattr(backends.motion,'build_plan',build)
 be=backends.LocalBackend(workers=1)
 with pytest.raises(RuntimeError,match='measured reveal render inputs changed'):
  be.render_stills([{'name':'one','src':str(src),'frames':4,'reveal_policy':p}],str(tmp_path/'out'))
 assert not list((tmp_path/'out').rglob('*.cache.json'))
