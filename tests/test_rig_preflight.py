"""Read-only rig source preflight; no renderer, model, media or external art."""
import copy
import importlib
import json
from pathlib import Path
import pytest
from stillstage import util
from rig_fixtures import make_rig, make_track, make_placement

module = importlib.import_module('stillstage.rig.render')

@pytest.fixture
def source(tmp_path):
    manifest=make_rig(tmp_path/'rig')
    poses=make_track(tmp_path/'poses.json',blink=[False,True,False,True,False,True])
    placement=make_placement(tmp_path/'placement.json',tmp_path/'plate.png')
    shot={'kind':'rig','manifest':str(manifest),'poses':str(poses),'placement':str(placement),
          'frames':3,'poses_offset':2,'samples':4}
    return shot,tmp_path


def test_preflight_is_read_only_and_returns_selected_normalized_inputs(source,monkeypatch):
    shot,root=source;original=copy.deepcopy(shot)
    before={p.relative_to(root):p.read_bytes() for p in root.rglob('*') if p.is_file()}
    def forbidden(*a,**kw):pytest.fail('preflight wrote or looked up/launched renderer')
    with monkeypatch.context() as patch:
        for name in ('pack_rig',):patch.setattr(module,name,forbidden)
        patch.setattr(module.shutil,'copy2',forbidden);patch.setattr(module.subprocess,'run',forbidden)
        patch.setattr(util,'find_blender',forbidden)
        patch.setattr(Path,'mkdir',forbidden);patch.setattr(Path,'write_text',forbidden);patch.setattr(Path,'write_bytes',forbidden)
        result=module.preflight_shot(shot,res=540)
    assert shot==original
    assert before=={p.relative_to(root):p.read_bytes() for p in root.rglob('*') if p.is_file()}
    assert result['track']=={'fps':24,'frames':3,'poses':['AI','O','MBP'],'blink':[False,True,False]}
    assert result['source_pose_frames']==6 and result['frames']==3 and result['poses_offset']==2
    assert result['samples']==4 and result['resolution_height']==540
    assert result['placement']['plate']==root/'plate.png'
    assert result['placement']['origin']==[560.,50.] and result['placement']['scale']==1.5
    assert result['plate_size']==[320,180] and result['plate_rect']==[0.,0.,1920.,1080.]
    assert result['background_color']==[210/255,225/255,235/255]


def test_placement_file_and_inline_keep_their_distinct_relative_bases(source,monkeypatch):
    shot,root=source;file=Path(shot['placement']);data=json.loads(file.read_text());data['plate']='plate.png';file.write_text(json.dumps(data))
    elsewhere=root/'elsewhere';elsewhere.mkdir();monkeypatch.chdir(elsewhere)
    assert module.preflight_shot(shot)['placement']['plate']==root/'plate.png'
    # Inline placement resolves from the direct caller's cwd, not the manifest/poses path.
    (elsewhere/'plate.png').write_bytes((root/'plate.png').read_bytes())
    inline=dict(shot,placement=data)
    assert module.preflight_shot(inline)['placement']['plate']==elsewhere/'plate.png'
    assert data['plate']=='plate.png'  # caller's inline object is not rewritten

@pytest.mark.parametrize('change',[{'idle':{'unknown':1}},{'idle':{'head_degrees':6}},
                                  {'background_color':[1,0]},{'background_color':[1,-.1,0]},
                                  {'camera':{'zoom_start':2}}])
def test_all_stage_scene_options_validate_without_output(source,change,monkeypatch):
    shot,root=source;data=json.loads(Path(shot['placement']).read_text());data.update(change)
    shot=dict(shot,placement=data)
    monkeypatch.setattr(util,'find_blender',lambda:pytest.fail('lookup'))
    with pytest.raises(ValueError):module.preflight_shot(shot)
    assert not list(root.glob('*.rig-work'))

@pytest.mark.parametrize('change',[{'poses_offset':5},{'frames':True},{'samples':3}])
def test_shot_window_and_samples_validation_is_shared(source,change):
    shot,root=source
    with pytest.raises(ValueError):module.preflight_shot(dict(shot,**change))


def test_asset_hash_failure_stops_preflight(source):
    shot,root=source;asset=root/'rig/head.png';asset.write_bytes(asset.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='hash mismatch'):module.preflight_shot(shot)


def test_explicit_gestures_idle_background_and_camera_are_normalized(source):
    shot,root=source;data=json.loads(Path(shot['placement']).read_text())
    data.update(idle={'period_s':4},background_color=[.2,.3,.4],camera={'zoom_start':1.1})
    shot=dict(shot,placement=data,gestures=[{'preset':'head_nod','node':'head','start_frame':0,'end_frame':3,'amplitude_degrees':3}])
    result=module.preflight_shot(shot)
    assert result['gesture_tracks']['head']==[0,3,0]
    assert result['idle']=={'head_degrees':2.,'tail_degrees':5.,'period_s':4.}
    assert result['background_color']==[.2,.3,.4]
    assert result['placement']['camera']=={'zoom_start':1.1,'zoom_end':1.1,'anchor':[.5,.5]}
    assert data.get('gestures') is None


def test_preflight_scene_values_match_staged_config(source,tmp_path):
    shot,root=source;shot=dict(shot,frames=6,poses_offset=0)
    data=module.preflight_shot(shot)
    job=module.stage_job(shot['manifest'],shot['poses'],shot['placement'],tmp_path/'job',samples=shot['samples'])
    config=json.loads((job/'inputs/config.json').read_text())
    assert config['actors'][0]['track']==data['track']
    assert config['plate']['size']==data['plate_size'] and config['plate']['rect']==data['plate_rect']
    assert config['background_color']==data['background_color'] and config['idle']==data['idle']


def test_inline_track_and_gesture_conflict_preserve_input_objects(source):
    shot,root=source;raw=json.loads(Path(shot['poses']).read_text());place=json.loads(Path(shot['placement']).read_text())
    inline=dict(shot,poses=raw,placement=place);original=copy.deepcopy(inline)
    result=module.preflight_shot(inline);result['track']['poses'][0]='REST'
    assert inline==original
    conflict=dict(inline,gestures=[]);conflict['placement']=dict(place,gestures=[])
    with pytest.raises(ValueError,match='not both'):module.preflight_shot(conflict)
