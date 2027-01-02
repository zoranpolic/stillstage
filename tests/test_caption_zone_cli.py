import json
import pytest
from stillstage import cli, caption_zone_io


def test_explicit_layers_dispatch_and_finite_json(monkeypatch,capsys):
    calls=[]
    def inspect(*args,**kwargs):
        calls.append((args,kwargs))
        return {'selection_scope':'author_selected_layers_not_verified_final_cut','accepted':False}
    monkeypatch.setattr(caption_zone_io,'analyze_caption_zones',inspect)
    assert cli.main(['caption-zones','spec.json','--shot','scene','--layers','prepared','--regions','regions.json'])==0
    assert calls==[(('spec.json','scene'),{'layers':'prepared','regions_path':'regions.json'})]
    assert json.loads(capsys.readouterr().out)['accepted'] is False


@pytest.mark.parametrize('missing',[[],['--shot','scene'],['--layers','prepared']])
def test_required_selection_never_runs_helper(monkeypatch,missing):
    monkeypatch.setattr(caption_zone_io,'analyze_caption_zones',lambda *a,**k:pytest.fail('helper must not run'))
    with pytest.raises(SystemExit) as error:cli.main(['caption-zones','spec.json']+missing)
    assert error.value.code==2


def test_refusal_no_json_on_stdout(monkeypatch,capsys):
    def reject(*args,**kwargs):raise ValueError('source mismatch')
    monkeypatch.setattr(caption_zone_io,'analyze_caption_zones',reject)
    with pytest.raises(SystemExit) as error:cli.main(['caption-zones','spec.json','--shot','scene','--layers','prepared'])
    out=capsys.readouterr()
    assert error.value.code==2 and out.out=='' and 'source mismatch' in out.err


def test_nonfinite_report_not_published(monkeypatch,capsys):
    monkeypatch.setattr(caption_zone_io,'analyze_caption_zones',lambda *a,**k:{'bad':float('nan')})
    with pytest.raises(SystemExit):cli.main(['caption-zones','spec.json','--shot','scene','--layers','prepared'])
    assert capsys.readouterr().out==''


def test_real_neutral_command_preserves_inputs(tmp_path,capsys):
    from PIL import Image
    prepared=tmp_path/'prepared';prepared.mkdir()
    source=tmp_path/'source.png';actor=prepared/'actor.png'
    Image.new('RGB',(2,2),'white').save(source)
    Image.new('RGB',(2,2),'gray').save(prepared/'plate.png')
    Image.new('RGBA',(2,2),(0,0,0,255)).save(actor)
    (prepared/'scene.json').write_text(json.dumps({'W':2,'H':2,'source':str(source),
        'actors':[{'png':str(actor),'bbox':[0,0,2,2],'base':[1,2]}]}))
    spec=tmp_path/'spec.json'
    spec.write_text(json.dumps({'shots':[{'name':'neutral','src':'source.png','frames':2,
        'caption_protection':{'regions':[{'id':'zone','rect':[0,0,1,1]}]}}]}))
    before={str(p):p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    assert cli.main(['caption-zones',str(spec),'--shot','neutral','--layers',str(prepared)])==0
    report=json.loads(capsys.readouterr().out)
    assert report['diagnostics']['regions'][0]['suggestion']['accepted'] is False
    assert report['diagnostics']['coverage']=='unknown'
    assert before=={str(p):p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
