# SPDX-License-Identifier: GPL-3.0-or-later
"""Neutral gesture data tests; no renderer, external art or private fixtures."""
import json
import pytest
from stillstage.rig.gestures import compile_gestures, validate_compiled
from stillstage.rig.render import stage_job
from rig_fixtures import make_rig, make_track, make_placement

NODES = [{'id': 'body'}, {'id': 'head', 'parent': 'body'}, {'id': 'left_arm', 'parent': 'body'}]

def event(**kw):
    return dict(preset='head_nod', node='head', start_frame=1, end_frame=6, amplitude_degrees=5, **kw)

def compile_one(e):
    return compile_gestures([e], NODES, {'head', 'body', 'left_arm'}, 8)

def test_exact_window_and_endpoints():
    values = compile_one(event())['head']
    assert values == [None, 0, pytest.approx(2.5), 5, pytest.approx(2.5), 0, None, None]
    assert compile_gestures([], NODES, {'head'}, 8) == {}

@pytest.mark.parametrize('key,value', [('preset','unknown'), ('node','missing'), ('node','body'), ('start_frame',True), ('start_frame',1.5), ('start_frame',-1), ('end_frame',9), ('end_frame',3), ('amplitude_degrees',float('nan')), ('amplitude_degrees',float('inf')), ('amplitude_degrees',True), ('amplitude_degrees',9), ('amplitude_degrees',0)])
def test_invalid(key, value):
    e = event(); e[key] = value
    with pytest.raises(ValueError): compile_one(e)

def test_no_missing_arm_or_torso_fallback():
    e = event(); e.update(preset='arm_wave', node='body')
    with pytest.raises(ValueError, match='arm'): compile_one(e)
    e['node'] = 'left_arm'
    with pytest.raises(ValueError, match='own'): compile_gestures([e], NODES, {'head'}, 8)
    assert any(v < 0 for v in compile_one(e)['left_arm'] if v is not None)
    with pytest.raises(ValueError, match='body/head'):
        compile_gestures([e], NODES + [{'id':'torso', 'parent':'left_arm'}], {'left_arm'}, 8)

def test_overlap_rejected_adjacent_accepted():
    e = event()
    with pytest.raises(ValueError, match='overlapping'): compile_gestures([e,e], NODES, {'head'}, 8)
    b = dict(e, start_frame=5, end_frame=8)
    a = dict(e, start_frame=0, end_frame=5)
    assert len(compile_gestures([a,b], NODES, {'head'}, 8)['head']) == 8

@pytest.mark.parametrize('data', [{'unknown':[0]*8}, {'head':[0]}, {'head':[float('nan')]*8}, {'head':[True]*8}, {'head':[26]*8}])
def test_compiled_boundary(data):
    with pytest.raises(ValueError): validate_compiled(data, {'head'}, 8)

def test_staging_opt_in_and_default(tmp_path):
    rig = make_rig(tmp_path/'rig')
    track = make_track(tmp_path/'poses.json')
    place = make_placement(tmp_path/'placement.json',tmp_path/'plate.png')
    default = stage_job(rig, track, place, tmp_path/'default')
    assert 'gesture_tracks' not in json.loads((default/'inputs/config.json').read_text())
    assert not (default/'inputs/gestures.py').exists()
    data = json.loads(place.read_text()); data['gestures'] = [event()]
    place.write_text(json.dumps(data))
    job = stage_job(rig, track, place, tmp_path/'gesture')
    cfg = json.loads((job/'inputs/config.json').read_text())
    name = cfg['actors'][0]['actor_id'] + '__head'
    assert len(cfg['gesture_tracks'][name]) == 6
    assert (job/'inputs/gestures.py').is_file()

def test_shot_forwards_local_window_and_rejects_conflict(tmp_path, monkeypatch):
    import importlib
    from pathlib import Path
    from stillstage import util
    module = importlib.import_module('stillstage.rig.render')
    rig = make_rig(tmp_path/'rig')
    poses = make_track(tmp_path/'poses.json', poses=['REST'] * 12)
    place = make_placement(tmp_path/'placement.json', tmp_path/'plate.png')
    shot = dict(kind='rig', manifest=str(rig), poses=str(poses), placement=str(place),
                frames=6, poses_offset=6, gestures=[event()])
    seen = []
    def fake_render(manifest, poses, placement, outdir, **kw):
        seen.append(json.loads(Path(placement).read_text()))
        result = Path(outdir)/'out/render.mp4'
        result.parent.mkdir(parents=True); result.write_bytes(b'neutral')
        return result
    monkeypatch.setattr(module, 'render', fake_render)
    monkeypatch.setattr(util, 'find_blender', lambda:'unused')
    monkeypatch.setattr(util, 'count_frames', lambda p:6)
    module.render_shot(shot, tmp_path/'result.mp4')
    assert seen[0]['gestures'] == [event()]
    assert seen[0]['gestures'][0]['start_frame'] == 1  # local, not source offset7
    data = json.loads(place.read_text()); data['gestures'] = []
    place.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='not both'):
        module.render_shot(shot, tmp_path/'conflict.mp4')
    assert not (tmp_path/'conflict.mp4.rig-work').exists()

def test_tilt_holds_while_nod_pulses():
    e = dict(event(), start_frame=0, end_frame=9)
    nod = compile_gestures([e], NODES, {'head'}, 9)['head']
    tilt = compile_gestures([dict(e, preset='head_tilt')], NODES, {'head'}, 9)['head']
    assert nod[0] == tilt[0] == nod[-1] == tilt[-1] == 0
    assert tilt[2:7] == [5] * 5
    assert 0 < nod[2] < tilt[2]
    assert tilt[1] == pytest.approx(tilt[-2])
    assert max(tilt) == 5

@pytest.mark.parametrize('nodes', [
    [{'id':'head'}, {'id':'head'}],
    [{'id':'head', 'parent':'absent'}],
    [{'id':'head', 'parent':'head'}],
    [{'id':'head', 'parent':'arm'}, {'id':'arm', 'parent':'head'}],
    [{'id':'head', 'parent':[]}],
])
def test_invalid_parent_graph_terminates(nodes):
    with pytest.raises(ValueError):
        compile_gestures([], nodes, {'head'}, 8)
