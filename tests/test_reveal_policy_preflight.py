"""Opt-in validation must fail before output/backend work; neutral PNG only."""
import hashlib
import json
import pytest
from PIL import Image
from stillstage import cut


def fixture(tmp_path):
    source=tmp_path/'neutral.png';Image.new('RGB',(32,18),(30,60,90)).save(source)
    record={'source_size':[32,18],'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'coverage':'complete','regions':[{'id':'rail','owner':'plate','rect':[5,5,10,10],'frames':'all'}],
            'max_critical_revealed_pct':0,'on_exceeded':'safe_original'}
    return {'shots':[{'name':'neutral','kind':'still','src':str(source),'frames':3,'reveal_policy':record}]}


@pytest.mark.parametrize('fault',['bool','nan','range','action','source','window','safe','clip','storyboard'])
def test_bad_policy_refused_before_output_or_backend(tmp_path,monkeypatch,fault):
    spec=fixture(tmp_path);shot=spec['shots'][0];record=shot['reveal_policy']
    if fault=='bool':record['max_critical_revealed_pct']=True
    elif fault=='nan':record['max_critical_revealed_pct']=float('nan')
    elif fault=='range':record['max_critical_revealed_pct']=101
    elif fault=='action':record['on_exceeded']='invented'
    elif fault=='source':record['source_sha256']='a'*64
    elif fault=='window':record['regions'][0]['frames']=[0,4]
    elif fault=='safe':shot['safe']=False
    elif fault=='clip':shot['kind']='clip'
    calls=[]
    monkeypatch.setattr(cut.backends,'load',lambda *a,**k:calls.append(True))
    path=tmp_path/'shots.json';path.write_text(json.dumps(spec));out=tmp_path/'output'
    with pytest.raises(ValueError):cut.cut(str(path),str(out),smear=False,storyboard=(fault=='storyboard'))
    assert not calls and not out.exists()
