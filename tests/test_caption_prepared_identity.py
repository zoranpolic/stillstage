"""Finite prepared-layer binding controls using neutral temporary file bytes."""
import copy
import hashlib
import json
from stillstage.caption_bindings import prepared_identity
from stillstage.caption_protection import mapped_regions, validate


def fixture(tmp_path):
    source = tmp_path / 'source.png'; source.write_bytes(b'neutral-source')
    layer = tmp_path / 'actor.png'; layer.write_bytes(b'neutral-layer')
    actor = {'png': str(layer), 'bbox': [0,0,16,9], 'base': [8,9]}
    scene = {'W':16,'H':9,'source':str(source),'actors':[actor]}
    path = tmp_path / 'scene.json'; path.write_text(json.dumps(scene))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    record = {'source_size':[16,9], 'source_sha256':sha(source), 'prepared_scene_sha256':sha(path),
              'coverage':'complete', 'regions':[{'id':'hands','rect':[1,1,3,3], 'frames':'all',
              'owner':{'actor_index':0,'layer_sha256':sha(layer),'bbox':actor['bbox'],'base':actor['base']}}]}
    plan = {'W':16,'H':9,'plate':str(tmp_path/'plate.png'), 'actors':[{'png':str(layer),'base':[8,9]}],
            'framing_actors':[copy.deepcopy(actor)],'framing_motion':[[(0,1,1,0)]], 'camera':[(8,4.5,1)]}
    return validate(record,[16,9],sha(source)), plan, layer, path


def test_actual_bound_files_allow_projection_without_mutating_plan(tmp_path):
    record,plan,_,_=fixture(tmp_path); old=copy.deepcopy(plan)
    proof=prepared_identity(record,plan)
    assert proof['status']=='verified' and plan==old
    boxes,unknown=mapped_regions(record,dict(plan,_caption_prepared_identity=proof),0,90)
    assert boxes and not unknown


def test_changed_layer_is_unknown_despite_same_geometry(tmp_path):
    record,plan,layer,_=fixture(tmp_path);layer.write_bytes(b'changed-layer')
    proof=prepared_identity(record,plan)
    boxes,unknown=mapped_regions(record,dict(plan,_caption_prepared_identity=proof),0,90)
    assert not boxes and unknown==['hands']


def test_changed_scene_refuses_old_binding(tmp_path):
    record,plan,_,path=fixture(tmp_path);path.write_text(path.read_text()+' ')
    assert prepared_identity(record,plan)['reason']=='scene_mismatch'


def test_different_rendered_layer_is_not_the_bound_actor(tmp_path):
    record,plan,_,_=fixture(tmp_path)
    other=tmp_path/'other.png';other.write_bytes(b'other')
    plan['actors'][0]['png']=str(other)
    assert prepared_identity(record,plan)['reason']=='rendered_layer_mismatch'


def test_safe_original_without_bound_actor_is_unknown(tmp_path):
    record,plan,_,_=fixture(tmp_path);plan['actors']=[]
    assert prepared_identity(record,plan)['status']=='unknown'


def test_uppercase_hash_is_canonicalized(tmp_path):
    record,plan,_,_=fixture(tmp_path)
    record['prepared_scene_sha256']=record['prepared_scene_sha256'].upper()
    record=validate(record,[16,9],record['source_sha256'])
    assert prepared_identity(record,plan)['status']=='verified'


def test_framing_layer_bytes_must_match_even_with_same_geometry(tmp_path):
    record,plan,_,_=fixture(tmp_path)
    other=tmp_path/'framing-other.png';other.write_bytes(b'different-framing-layer')
    plan['framing_actors'][0]['png']=str(other)
    assert prepared_identity(record,plan)['reason']=='framing_layer_mismatch'
