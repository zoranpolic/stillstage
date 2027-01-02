import hashlib
import json
import pytest
from stillstage import caption_bindings, motion
from stillstage.reveal_map_io import capture_reveal_inputs, reveal_map_diagnostic
from test_reveal_map_io import fixture


def with_policy(tmp_path, owner='plate'):
    spec,layers=fixture(tmp_path)
    (layers/'plate.png').write_bytes((tmp_path/'source.png').read_bytes())
    obj=json.loads(spec.read_bytes());scene=json.loads((layers/'scene.json').read_bytes())
    policy={'source_size':[4,4],'source_sha256':hashlib.sha256((tmp_path/'source.png').read_bytes()).hexdigest(),
            'coverage':'complete','max_critical_revealed_pct':0,'on_exceeded':'report',
            'regions':[{'id':'center','owner':owner,'rect':[0,0,4,4]}]}
    if owner=='bound':
        policy['prepared_scene_sha256']=hashlib.sha256((layers/'scene.json').read_bytes()).hexdigest()
        policy['regions'][0]['owner']={'actor_index':0,'layer_sha256':hashlib.sha256((layers/'actor.png').read_bytes()).hexdigest(),
                                      'bbox':[0,0,4,4],'base':[2,4]}
    obj['shots'][0]['reveal_policy']=policy;spec.write_text(json.dumps(obj))
    return spec,layers,policy,scene


def test_bounded_reader_default_compatibility(tmp_path):
    spec,layers,policy,scene=with_policy(tmp_path,'bound');capsule=capture_reveal_inputs(spec,'tiny',layers=layers)
    plan=motion.build_plan(scene,str(layers),2,str(tmp_path/'unused'),preset='pushR')
    from stillstage.reveal_map_io import _proof_reader
    assert caption_bindings.prepared_identity(policy,plan)==caption_bindings.prepared_identity(policy,plan,reader=_proof_reader(capsule))


def test_reader_refuses_unbound_and_growth(tmp_path):
    spec,layers,_,_=with_policy(tmp_path,'bound');capsule=capture_reveal_inputs(spec,'tiny',layers=layers)
    from stillstage.reveal_map_io import _proof_reader
    reader=_proof_reader(capsule)
    with pytest.raises(ValueError):reader(str(tmp_path/'unbound'))
    (layers/'actor.png').write_bytes(b'x'*4096)
    with pytest.raises(ValueError):reader(str(layers/'actor.png'))


def test_actual_native_transport_preserves_sources(tmp_path):
    spec,layers,_,_=with_policy(tmp_path,'bound')
    before={str(p):p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    png,report=reveal_map_diagnostic(capture_reveal_inputs(spec,'tiny',layers=layers),scale=0,res=36)
    assert png.startswith(b'\x89PNG')
    assert report['steps'][0]['critical']['reveal_status']=='clear'
    assert report['steps'][0]['prepared_binding']['status']=='verified'
    assert report['qa_output_size']==[64,36]
    assert before=={str(p):p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}


def test_missing_policy_never_calls_qa(tmp_path,monkeypatch):
    from stillstage import qa
    spec,layers=fixture(tmp_path)
    monkeypatch.setattr(qa,'show_through',lambda *a,**k:pytest.fail('QA called without policy'))
    _,report=reveal_map_diagnostic(capture_reveal_inputs(spec,'tiny',layers=layers),scale=0,res=18)
    assert report['steps'][0]['critical']['status']=='unavailable'


def test_output_work_before_plan(tmp_path,monkeypatch):
    import stillstage.reveal_map_io as module
    spec,layers,_,_=with_policy(tmp_path);capsule=capture_reveal_inputs(spec,'tiny',layers=layers)
    monkeypatch.setattr(module,'MAX_QA_WORK',1)
    monkeypatch.setattr(motion,'build_plan',lambda *a,**k:pytest.fail('plan allocated'))
    with pytest.raises(ValueError):reveal_map_diagnostic(capsule,scale=0,res=1080)


def test_bridge_refuses_motion_change(tmp_path):
    from stillstage.reveal_map_io import _transport_plan, _verify_bridge, _StagedInputs
    spec,layers,_,scene=with_policy(tmp_path);capsule=capture_reveal_inputs(spec,'tiny',layers=layers)
    original=motion.build_plan(scene,str(layers),2,str(tmp_path/'unused'),preset='pushR',res=18);original['interp']='cubic'
    with _StagedInputs(capsule) as stage:
        copied=_transport_plan(original,capsule,stage);_verify_bridge(original,copied,capsule,stage)
        copied['camera'][0]=(1,1,1)
        with pytest.raises(ValueError):_verify_bridge(original,copied,capsule,stage)


def test_native_fractional_through_is_not_guide_fraction(tmp_path):
    from PIL import Image
    spec,layers,_,_=with_policy(tmp_path)
    Image.new('RGB',(4,4),'black').save(layers/'plate.png')
    Image.new('RGBA',(4,4),(0,0,0,128)).save(layers/'actor.png')
    _,report=reveal_map_diagnostic(capture_reveal_inputs(spec,'tiny',layers=layers),scale=0,res=36)
    assert report['steps'][0]['source_union_fraction']==0
    assert report['steps'][0]['critical']['critical_through_pct']>0
    assert report['steps'][0]['critical']['reveal_status']=='exceeded'


def test_unknown_owner_not_verified(tmp_path):
    spec,layers,_,_=with_policy(tmp_path,'bound')
    obj=json.loads(spec.read_bytes());obj['shots'][0]['reveal_policy']['regions'][0]['owner']['base']=[1,4]
    spec.write_text(json.dumps(obj))
    _,report=reveal_map_diagnostic(capture_reveal_inputs(spec,'tiny',layers=layers),scale=0,res=36)
    assert report['steps'][0]['prepared_binding']['status']=='unknown'
    assert report['steps'][0]['critical']['reveal_status']=='unknown'


def test_per_region_preserves_policy_and_independent_witnesses(tmp_path,monkeypatch):
    from stillstage import qa
    spec,layers,_,_=with_policy(tmp_path)
    obj=json.loads(spec.read_bytes());policy=obj['shots'][0]['reveal_policy'];policy['coverage']='partial'
    policy['regions']=[{'id':'left','owner':'plate','rect':[0,0,2,4]}, {'id':'right','owner':'plate','rect':[2,0,4,4]}]
    spec.write_text(json.dumps(obj));calls=[]
    def check(plan,source,**kwargs):
        assert kwargs['batch_frames'] is True and kwargs['per_region'] is True
        p=kwargs['reveal_policy'];calls.append(p);ids=[r['id'] for r in p['regions']]
        return {'reveal_status':'unknown','critical_frame':0,
                'critical_region':ids[-1],'critical_through_pct':0.,'critical_revealed_pct':None,
                'per_region':[{'id':name,'metrics':{'reveal_status':'unknown','critical_frame':i}} for i,name in enumerate(ids)]}
    monkeypatch.setattr(qa,'show_through',check)
    _,report=reveal_map_diagnostic(capture_reveal_inputs(spec,'tiny',layers=layers),scale=0,res=36)
    assert len(calls)==1 and all(p['coverage']=='partial' and p['on_exceeded']=='report' for p in calls)
    assert [r['metrics']['critical_frame'] for r in report['steps'][0]['per_region']]==[0,1]
    assert report['steps'][0]['critical']['reveal_status']=='unknown'


def test_too_short_qa_output_refused_without_hidden_upscale(tmp_path):
    spec,layers,_,_=with_policy(tmp_path)
    with pytest.raises(ValueError,match='at least32'):
        reveal_map_diagnostic(capture_reveal_inputs(spec,'tiny',layers=layers),scale=0,res=18)


def test_growth_during_proof_read_is_capped(tmp_path,monkeypatch):
    import os
    from stillstage.reveal_map_io import _proof_reader
    spec,layers,_,_=with_policy(tmp_path,'bound');capsule=capture_reveal_inputs(spec,'tiny',layers=layers)
    target=layers/'actor.png';size=target.stat().st_size;original=os.fdopen;calls=[]
    class GrowingStream:
        def __init__(self,stream):self.stream=stream
        def __enter__(self):return self
        def __exit__(self,*args):return self.stream.__exit__(*args)
        def fileno(self):return self.stream.fileno()
        def read(self,limit):
            calls.append(limit)
            with target.open('ab') as out:out.write(b'x'*128)
            return self.stream.read(limit)
    monkeypatch.setattr(os,'fdopen',lambda fd,*a,**k:GrowingStream(original(fd,*a,**k)))
    with pytest.raises(ValueError):_proof_reader(capsule)(str(target))
    assert calls==[size+1]


def test_stage_mutation_and_cleanup(tmp_path):
    from stillstage.reveal_map_io import _StagedInputs
    spec,layers,_,_=with_policy(tmp_path);capsule=capture_reveal_inputs(spec,'tiny',layers=layers)
    with _StagedInputs(capsule) as stage:
        directory=stage.directory
        with open(stage.paths['plate'],'ab') as out:out.write(b'extra')
        with pytest.raises(ValueError):stage.verify()
    import os
    assert not os.path.exists(directory)


def test_native_without_processes(tmp_path,monkeypatch):
    import subprocess
    spec,layers,_,_=with_policy(tmp_path)
    monkeypatch.setattr(subprocess,'Popen',lambda *a,**k:pytest.fail('process forbidden'))
    _,report=reveal_map_diagnostic(capture_reveal_inputs(spec,'tiny',layers=layers),scale=0,res=36)
    assert report['steps'][0]['critical']['reveal_status']=='clear'


def test_native_camera_changes_metrics_not_source_guide(tmp_path,monkeypatch):
    from PIL import Image
    spec,layers,_,_=with_policy(tmp_path)
    Image.new('RGB',(4,4),'black').save(layers/'plate.png')
    capsule=capture_reveal_inputs(spec,'tiny',layers=layers)
    original=motion.build_plan
    mode=[False]
    def plan(*a,**k):
        result=original(*a,**k)
        if mode[0]:result['camera']=[(100.,100.,1.)]*len(result['camera'])
        return result
    monkeypatch.setattr(motion,'build_plan',plan)
    _,first=reveal_map_diagnostic(capsule,scale=0,res=36)
    mode[0]=True
    _,second=reveal_map_diagnostic(capsule,scale=0,res=36)
    assert first['raw_union_sha256']==second['raw_union_sha256']
    assert second['steps'][0]['critical']['reveal_status']=='unknown'


def test_region_multiplier_rejected_before_plan(tmp_path,monkeypatch):
    import stillstage.reveal_map_io as module
    spec,layers,_,_=with_policy(tmp_path)
    obj=json.loads(spec.read_bytes());p=obj['shots'][0]['reveal_policy']
    p['regions'].append(dict(p['regions'][0],id='second'))
    spec.write_text(json.dumps(obj));capsule=capture_reveal_inputs(spec,'tiny',layers=layers)
    # One region costs55296; two cost82944 for this64x36/two-frame/one-actor profile.
    monkeypatch.setattr(module,'MAX_QA_WORK',60000)
    monkeypatch.setattr(motion,'build_plan',lambda *a,**k:pytest.fail('plan before work admission'))
    with pytest.raises(ValueError):reveal_map_diagnostic(capsule,scale=0,res=36)


def test_stage_replacement_directory_is_retained(tmp_path):
    import os
    from pathlib import Path
    from stillstage.reveal_map_io import _StagedInputs
    spec,layers,_,_=with_policy(tmp_path);capsule=capture_reveal_inputs(spec,'tiny',layers=layers)
    with pytest.raises(ValueError,match='cleanup failed'):
        with _StagedInputs(capsule) as stage:
            path=Path(stage.directory);retained=path.with_name(path.name+'-retained')
            path.rename(retained);path.mkdir();(path/'sentinel').write_text('foreign')
    assert (path/'sentinel').read_text()=='foreign'
    # Test owns both paths and removes its fixtures after proving replacement preservation.
    import shutil
    shutil.rmtree(path);shutil.rmtree(retained)


def test_original_mutation_after_qa_refuses_result(tmp_path,monkeypatch):
    from stillstage import qa
    spec,layers,_,_=with_policy(tmp_path)
    capsule=capture_reveal_inputs(spec,'tiny',layers=layers)
    def altered(*args,**kwargs):
        with open(tmp_path/'source.png','ab') as stream:stream.write(b'changed')
        return {'reveal_status':'clear'}
    monkeypatch.setattr(qa,'show_through',altered)
    with pytest.raises(ValueError):reveal_map_diagnostic(capsule,scale=0,res=36)


def test_fd_anchored_create_never_writes_replacement_directory(tmp_path,monkeypatch):
    import os,tempfile
    from pathlib import Path
    from stillstage.reveal_map_io import _StagedInputs
    spec,layers,_,_=with_policy(tmp_path);capsule=capture_reveal_inputs(spec,'tiny',layers=layers)
    directory=tmp_path/'owned-stage';directory.mkdir();retained=tmp_path/'retained-stage'
    monkeypatch.setattr(tempfile,'mkdtemp',lambda **kw:str(directory))
    original=os.open;swapped=[]
    def swap(name,*args,**kwargs):
        if name=='source.png' and kwargs.get('dir_fd') is not None and not swapped:
            directory.rename(retained);directory.mkdir();(directory/'foreign').write_text('keep');swapped.append(True)
        return original(name,*args,**kwargs)
    monkeypatch.setattr(os,'open',swap)
    with pytest.raises(ValueError) as error:
        with _StagedInputs(capsule):pass
    assert swapped and sorted(p.name for p in directory.iterdir())==['foreign']
    assert not list(retained.iterdir())
    assert error.value.cleanup_faults


def test_partial_first_write_is_registered_and_removed(tmp_path,monkeypatch):
    import os,tempfile
    from stillstage.reveal_map_io import _StagedInputs
    spec,layers,_,_=with_policy(tmp_path);capsule=capture_reveal_inputs(spec,'tiny',layers=layers)
    directory=tmp_path/'owned-stage';directory.mkdir()
    monkeypatch.setattr(tempfile,'mkdtemp',lambda **kw:str(directory));original=os.fdopen
    class Broken:
        def __init__(self,stream):self.stream=stream
        def __enter__(self):return self
        def __exit__(self,*args):self.stream.close()
        def write(self,payload):self.stream.write(payload[:1]);self.stream.flush();raise OSError('primary partial write')
    monkeypatch.setattr(os,'fdopen',lambda *a,**kw:Broken(original(*a,**kw)))
    with pytest.raises(OSError,match='primary partial write'):
        with _StagedInputs(capsule):pass
    assert not directory.exists()


def test_cleanup_fault_is_structured_without_add_note(tmp_path,monkeypatch):
    import os
    from stillstage.reveal_map_io import _StagedInputs
    spec,layers,_,_=with_policy(tmp_path);capsule=capture_reveal_inputs(spec,'tiny',layers=layers)
    class PrimaryError(OSError):add_note=None
    error=PrimaryError('primary remains')
    original=os.unlink
    with pytest.raises(PrimaryError) as caught:
        with _StagedInputs(capsule) as stage:
            monkeypatch.setattr(os,'unlink',lambda *a,**k:(_ for _ in ()).throw(PermissionError('cleanup denied')))
            raise error
    assert caught.value is error and error.cleanup_faults
    assert any(row['phase']=='owned_file_cleanup' for row in error.cleanup_faults)
    monkeypatch.setattr(os,'unlink',original)
    import shutil
    shutil.rmtree(stage.directory)


def test_actor_premultiplied_memory_rejected_without_allocations(monkeypatch):
    from stillstage import reveal_map_io as module
    monkeypatch.setattr(module,'WORKING_BYTES',512*1024**2)
    from stillstage.reveal_map_io import _admit,_qa_admit,WORKING_BYTES
    scene={'W':1500,'H':1000,'actors':[{'bbox':[0,0,1500,1000],'base':[750,1000],'area':1500000} for _ in range(32)]}
    assert 1500*1000*32*16>WORKING_BYTES
    with pytest.raises(ValueError):_admit(scene,{'frames':1},1,0)
    with pytest.raises(ValueError):_qa_admit(scene,{'frames':1},(1.,),36,1,0)
