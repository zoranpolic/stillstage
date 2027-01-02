import hashlib
import io
import json
from dataclasses import FrozenInstanceError
import pytest
from PIL import Image
from stillstage.reveal_map_io import capture_reveal_inputs, reveal_map_guide


def fixture(tmp_path, actors=True):
    layers = tmp_path/'layers'; layers.mkdir()
    source = tmp_path/'source.png'
    Image.new('RGB',(4,4),'white').save(source)
    Image.new('RGB',(4,4),'gray').save(layers/'plate.png')
    rows=[]
    if actors:
        Image.new('RGBA',(4,4),(0,0,0,255)).save(layers/'actor.png')
        rows=[{'png':str(layers/'actor.png'),'bbox':[0,0,4,4],'base':[2,4],'area':16}]
    (layers/'scene.json').write_text(json.dumps({'W':4,'H':4,'source':str(source),'actors':rows}))
    spec=tmp_path/'spec.json'
    spec.write_text(json.dumps({'fps':24,'shots':[{'name':'tiny','src':'source.png','frames':2,'preset':'pushR'}]}))
    return spec,layers


def test_capsule_and_finite_guide(tmp_path):
    spec,layers=fixture(tmp_path)
    before={str(p):p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    capsule=capture_reveal_inputs(spec,'tiny',layers=layers)
    with pytest.raises(FrozenInstanceError):capsule.source_bytes=b'changed'
    png,report=reveal_map_guide(capsule,scale=0)
    assert Image.open(io.BytesIO(png)).size==(4,4)
    assert report['candidate_scope']=='candidate_plan_not_verified_final_cut'
    assert report['steps'][0]['scale']==0
    assert report['critical_metrics']['status']=='unavailable'
    assert report['png_sha256']==hashlib.sha256(png).hexdigest()
    json.dumps(report,allow_nan=False)
    assert before=={str(p):p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}


@pytest.mark.parametrize('scale',[True,float('nan'),float('inf'),-1,1.1])
def test_invalid_scale_before_plan(tmp_path,monkeypatch,scale):
    spec,layers=fixture(tmp_path)
    capsule=capture_reveal_inputs(spec,'tiny',layers=layers)
    import stillstage.motion as motion
    monkeypatch.setattr(motion,'build_plan',lambda *a,**k:pytest.fail('plan allocated'))
    with pytest.raises(ValueError):reveal_map_guide(capsule,scale=scale)


def test_no_actors_not_clear_and_existing_scales(tmp_path):
    spec,layers=fixture(tmp_path,False)
    _,report=reveal_map_guide(capture_reveal_inputs(spec,'tiny',layers=layers))
    assert [s['scale'] for s in report['steps']]==[1,.6,.35]
    assert all(s['status']=='no_moving_layers' for s in report['steps'])


def test_source_mutation_refused(tmp_path):
    spec,layers=fixture(tmp_path)
    capsule=capture_reveal_inputs(spec,'tiny',layers=layers)
    Image.new('RGB',(4,4),'black').save(tmp_path/'source.png')
    with pytest.raises(ValueError):reveal_map_guide(capsule,scale=1)


def test_work_bound_before_plan(tmp_path,monkeypatch):
    spec,layers=fixture(tmp_path)
    capsule=capture_reveal_inputs(spec,'tiny',layers=layers)
    import stillstage.reveal_map_io as module
    monkeypatch.setattr(module,'MAX_WARP_WORK',1)
    import stillstage.motion as motion
    monkeypatch.setattr(motion,'build_plan',lambda *a,**k:pytest.fail('plan allocated'))
    with pytest.raises(ValueError):reveal_map_guide(capsule)


def test_replaced_capsule_bytes_not_authenticated(tmp_path):
    from dataclasses import replace
    spec,layers=fixture(tmp_path)
    capsule=capture_reveal_inputs(spec,'tiny',layers=layers)
    with pytest.raises(ValueError):reveal_map_guide(replace(capsule,source_bytes=b'not captured'),scale=0)


def test_no_processes_or_preparation(tmp_path,monkeypatch):
    import subprocess
    spec,layers=fixture(tmp_path)
    def deny(*args,**kwargs):pytest.fail('process forbidden')
    monkeypatch.setattr(subprocess,'Popen',deny)
    png,report=reveal_map_guide(capture_reveal_inputs(spec,'tiny',layers=layers),scale=1)
    assert png.startswith(b'\x89PNG')
    assert report['critical_metrics']['status']=='unavailable'


def test_replacement_layers_directory_refused(tmp_path):
    import os
    spec,layers=fixture(tmp_path)
    capsule=capture_reveal_inputs(spec,'tiny',layers=layers)
    retained=tmp_path/'retained'
    layers.rename(retained); layers.mkdir()
    for p in retained.iterdir():os.link(p,layers/p.name)
    with pytest.raises(ValueError,match='directory changed'):
        reveal_map_guide(capsule,scale=0)


def test_huge_scale_controlled_refusal(tmp_path):
    spec,layers=fixture(tmp_path)
    capsule=capture_reveal_inputs(spec,'tiny',layers=layers)
    with pytest.raises(ValueError):reveal_map_guide(capsule,scale=10**1000)


def test_huge_spec_fps_controlled_refusal(tmp_path):
    spec,layers=fixture(tmp_path)
    obj=json.loads(spec.read_bytes());obj['fps']=10**1000
    spec.write_text(json.dumps(obj))
    capsule=capture_reveal_inputs(spec,'tiny',layers=layers)
    with pytest.raises(ValueError):reveal_map_guide(capsule,scale=0)
