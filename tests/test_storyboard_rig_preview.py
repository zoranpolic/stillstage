"""Neutral rig preview integration; no cutout models."""
import hashlib, io, json, shutil
from pathlib import Path
import pytest
from PIL import Image
from stillstage import cut, storyboard_rigs, util
from rig_fixtures import make_rig, make_track, make_placement

def shot(p):
 return dict(name='shape',kind='rig',manifest=str(make_rig(p/'rig')),poses=str(make_track(p/'poses.json')),placement=str(make_placement(p/'placement.json',p/'plate.png')),frames=6)

def test_no_rigs():
 assert storyboard_rigs.prepare([{'kind':'still'}],24,540)=={}

def test_rest_static_no_source_changes(tmp_path):
 s=shot(tmp_path);before={p:p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
 row=storyboard_rigs.prepare([s],24,540)[0]
 assert row['mode']=='static_rest' and row['frames']==6
 assert Image.open(io.BytesIO(row['png'])).size==(1920,1080)
 assert hashlib.sha256(row['png']).hexdigest()==row['preview_sha256']
 assert 'png' not in storyboard_rigs.report({0:row},[s])[0]
 assert before=={p:p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}

def test_override_hash_and_capture(tmp_path):
 s=shot(tmp_path);p=Path(s['placement']);d=json.loads(p.read_text());d['plate_fit']='cover';p.write_text(json.dumps(d))
 with pytest.raises(ValueError,match='storyboard_preview'):storyboard_rigs.prepare([s],24,540)
 preview=tmp_path/'approved.png';Image.new('RGB',(160,90),(10,80,140)).save(preview)
 s['storyboard_preview']={'src':str(preview),'sha256':'0'*64}
 with pytest.raises(ValueError,match='hash mismatch'):storyboard_rigs.prepare([s],24,540)
 s['storyboard_preview']['sha256']=hashlib.sha256(preview.read_bytes()).hexdigest()
 row=storyboard_rigs.prepare([s],24,540)[0];preview.write_bytes(b'changed')
 assert row['mode']=='explicit_preview'
 assert Image.open(io.BytesIO(row['png'])).getpixel((0,0))[:3]==(10,80,140)

def test_invalid_before_output(tmp_path):
 s=shot(tmp_path);s['frames']=7;p=tmp_path/'shots.json';p.write_text(json.dumps({'fps':24,'shots':[s]}))
 out=tmp_path/'not-created'
 with pytest.raises(ValueError):cut.cut(str(p),str(out),storyboard=True)
 assert not out.exists()

@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'),reason='needs media tools')
def test_rig_clock(tmp_path,monkeypatch):
 s=shot(tmp_path);monkeypatch.setattr(util,'find_blender',lambda:pytest.fail('Blender'))
 im=tmp_path/'still.png';Image.new('RGB',(321,181),(100,140,180)).save(im)
 p=tmp_path/'shots.json';p.write_text(json.dumps({'fps':24,'title':{'text':'Preview','frames':2},'shots':[{'name':'left','src':str(im),'frames':3},s,{'name':'right','src':str(im),'frames':4}],'captions':[{'start':5,'end':11,'text':'Static rig / Миран лик'}]}))
 r=cut.cut(str(p),str(tmp_path/'out'),storyboard=True)
 assert r['frames']==15 and r['clock_ok'] and r['mode']=='storyboard'
 assert r['storyboard_rigs'][0]['mode']=='static_rest'

def test_plate_inside_output_is_preserved_and_refused(tmp_path):
 s=shot(tmp_path);out=tmp_path/'out';parts=out/'storyboard-clips';parts.mkdir(parents=True)
 plate=parts/'000-shape-rig.png';Image.new('RGB',(32,18),(20,50,90)).save(plate)
 p=Path(s['placement']);d=json.loads(p.read_text());d['plate']=str(plate);p.write_text(json.dumps(d))
 spec=tmp_path/'shots.json';spec.write_text(json.dumps({'fps':24,'shots':[s]}))
 before={p:p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
 with pytest.raises(ValueError,match='outside the output'):cut.cut(str(spec),str(out),storyboard=True)
 assert before=={p:p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}

@pytest.mark.parametrize('name',['../escape','a/b','a\\b','..',''])
def test_rig_names_are_single_components(tmp_path,name):
 s=shot(tmp_path);s['name']=name
 with pytest.raises(ValueError,match='single filename component'):storyboard_rigs.prepare([s],24,540)

def test_resolved_input_alias_inside_output_is_refused(tmp_path):
 out=tmp_path/'out';out.mkdir();p=out/'input.png';p.write_bytes(b'input')
 alias=tmp_path/'alias.png';alias.symlink_to(p)
 with pytest.raises(ValueError,match='outside the output'):storyboard_rigs._outside_output([alias],out)

def test_redirected_parts_directory_cannot_replace_source(tmp_path):
 s=shot(tmp_path);out=tmp_path/'out';out.mkdir();external=tmp_path/'external';external.mkdir()
 (out/'storyboard-clips').symlink_to(external,target_is_directory=True)
 plate=external/'000-shape.mp4';Image.new('RGB',(32,18)).save(plate,format='PNG')
 p=Path(s['placement']);d=json.loads(p.read_text());d['plate']=str(plate);p.write_text(json.dumps(d))
 spec=tmp_path/'shots.json';spec.write_text(json.dumps({'fps':24,'shots':[s]}));original=plate.read_bytes()
 with pytest.raises(ValueError,match='must not redirect'):cut.cut(str(spec),str(out),storyboard=True)
 assert plate.read_bytes()==original and list(external.iterdir())==[plate]

def test_environment_font_input_inside_output_is_not_replaced(tmp_path,monkeypatch):
 s=shot(tmp_path);out=tmp_path/'out';parts=out/'storyboard-clips';parts.mkdir(parents=True)
 font=parts/'000-shape.mp4';font.write_bytes(b'font input sentinel');monkeypatch.setenv('STILLSTAGE_FONT',str(font))
 p=tmp_path/'shots.json';p.write_text(json.dumps({'fps':24,'shots':[s]}))
 with pytest.raises(ValueError,match='outside the output'):cut.cut(str(p),str(out),storyboard=True)
 assert font.read_bytes()==b'font input sentinel'

def test_clean_patch_of_other_shot_inside_output_is_preserved(tmp_path):
 s=shot(tmp_path);out=tmp_path/'out';parts=out/'storyboard-clips';parts.mkdir(parents=True)
 face=tmp_path/'face.png';Image.new('RGB',(32,18),(180,140,100)).save(face)
 patch=parts/'000-face.png';Image.new('RGBA',(8,8),(180,140,100,255)).save(patch)
 original=patch.read_bytes()
 t=dict(kind='talking',name='face',src=str(face),poses=s['poses'],frames=6,mouth_box=[12,10,8,8],
        mouth_mode='drawn',clean_patch=str(patch),clean_patch_sha256=hashlib.sha256(original).hexdigest(),
        source_sha256=hashlib.sha256(face.read_bytes()).hexdigest())
 spec=tmp_path/'shots.json';spec.write_text(json.dumps({'fps':24,'shots':[t,s]}))
 with pytest.raises(ValueError,match='outside the output'):cut.cut(str(spec),str(out),storyboard=True)
 assert patch.read_bytes()==original and not (out/'first-cut.mp4').exists()
