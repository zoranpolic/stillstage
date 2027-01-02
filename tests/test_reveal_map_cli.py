import json
from types import SimpleNamespace
import pytest
from stillstage import cli, reveal_map_io, helper_publication


def stubs(monkeypatch):
    calls=[]
    capsule=SimpleNamespace(protected_paths=('spec.json','source.png','layers'))
    def capture(*args,**kwargs):calls.append(('capture',args,kwargs));return capsule
    def diagnostic(*args,**kwargs):calls.append(('diagnostic',args,kwargs));return b'PNG',{'candidate':True}
    def publish(*args,**kwargs):calls.append(('publish',args,kwargs));return {'pair_atomic':False,'png':'guide.png'}
    monkeypatch.setattr(reveal_map_io,'capture_reveal_inputs',capture)
    monkeypatch.setattr(reveal_map_io,'reveal_map_diagnostic',diagnostic,raising=False)
    monkeypatch.setattr(helper_publication,'publish_reveal_map',publish)
    return calls,capsule


def test_explicit_command_dispatch(monkeypatch,capsys):
    calls,capsule=stubs(monkeypatch)
    assert cli.main(['reveal-map','spec.json','--shot','scene','--layers','layers','--scale','.6','--out','guide.png'])==0
    assert calls[0]==('capture',('spec.json','scene'),{'layers':'layers'})
    assert calls[1]==('diagnostic',(capsule,),{'scale':.6})
    assert calls[2]==('publish',(b'PNG',{'candidate':True},'guide.png'),{'protected_inputs':capsule.protected_paths})
    assert json.loads(capsys.readouterr().out)['pair_atomic'] is False


def test_missing_out_before_any_capture(monkeypatch):
    calls,_=stubs(monkeypatch)
    with pytest.raises(SystemExit):cli.main(['reveal-map','spec.json','--shot','scene','--layers','layers'])
    assert calls==[]


@pytest.mark.parametrize('value',['nan','inf','-1','2'])
def test_bad_scale_before_capture(monkeypatch,value):
    calls,_=stubs(monkeypatch)
    with pytest.raises(SystemExit):cli.main(['reveal-map','spec.json','--shot','scene','--layers','layers','--scale',value,'--out','guide.png'])
    assert calls==[]


def test_diagnostic_failure_never_publishes(monkeypatch,capsys):
    calls,_=stubs(monkeypatch)
    def reject(*args,**kwargs):raise ValueError('input changed')
    monkeypatch.setattr(reveal_map_io,'reveal_map_diagnostic',reject,raising=False)
    with pytest.raises(SystemExit):cli.main(['reveal-map','spec.json','--shot','scene','--layers','layers','--out','guide.png'])
    assert all(call[0]!='publish' for call in calls)
    assert capsys.readouterr().out==''


def test_real_tiny_native_command_preserves_sources(tmp_path,capsys):
    import hashlib
    from pathlib import Path
    from PIL import Image,ImageDraw
    layers=tmp_path/'layers';layers.mkdir()
    source=tmp_path/'source.png';Image.new('RGB',(64,36),'white').save(source)
    Image.new('RGB',(64,36),'gray').save(layers/'plate.png')
    actor=Image.new('RGBA',(64,36),(0,0,0,0))
    ImageDraw.Draw(actor).rectangle((24,14,39,29),fill=(0,0,0,255))
    actor.save(layers/'actor.png')
    scene={'W':64,'H':36,'source':str(source),'actors':[{'png':str(layers/'actor.png'),
        'bbox':[24,14,16,16],'base':[32,30],'area':256,'prop':False}]}
    (layers/'scene.json').write_text(json.dumps(scene))
    spec=tmp_path/'spec.json'
    policy={'source_size':[64,36],'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'coverage':'complete','regions':[{'id':'region','rect':[0,0,64,36],'owner':'plate'}],
        'max_critical_revealed_pct':100,'on_exceeded':'report'}
    spec.write_text(json.dumps({'fps':24,'res':36,'shots':[{'name':'neutral','src':'source.png',
        'frames':2,'reveal_policy':policy}]}))
    before={str(p):p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    out=tmp_path/'guide-output.png'
    assert cli.main(['reveal-map',str(spec),'--shot','neutral','--layers',str(layers),'--scale','1','--out',str(out)])==0
    result=json.loads(capsys.readouterr().out)
    assert result['pair_atomic'] is False
    assert result['diagnostics']['qa_output_size']==[64,36]
    assert result['diagnostics']['steps'][0]['per_region'][0]['id']=='region'
    assert all(Path(p).read_bytes()==payload for p,payload in before.items())
    sidecar=json.loads(out.with_name(out.name+'.json').read_bytes())
    assert sidecar['png_sha256']==hashlib.sha256(out.read_bytes()).hexdigest()
    assert set(str(p) for p in tmp_path.rglob('*') if p.is_file())==set(before)|{str(out),str(out)+'.json'}


@pytest.mark.parametrize('where',['diagnostic','publication'])
def test_cleanup_faults_visible_with_primary_error(monkeypatch,capsys,where):
    stubs(monkeypatch)
    def reject(*args,**kwargs):
        error=OSError('primary operation failed')
        error.cleanup_faults=[{'operation':'owned_file_cleanup','reason':'replacement retained'}]
        raise error
    if where=='diagnostic':monkeypatch.setattr(reveal_map_io,'reveal_map_diagnostic',reject)
    else:monkeypatch.setattr(helper_publication,'publish_reveal_map',reject)
    with pytest.raises(SystemExit):cli.main(['reveal-map','spec.json','--shot','scene','--layers','layers','--out','guide.png'])
    output=capsys.readouterr()
    assert output.out==''
    assert 'primary operation failed' in output.err
    assert 'owned_file_cleanup' in output.err and 'replacement retained' in output.err
