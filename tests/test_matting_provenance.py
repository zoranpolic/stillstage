import sys
import types
import numpy as np
import pytest
from PIL import Image
from stillstage import prep

@pytest.mark.parametrize('mode',['default','tuple'])
def test_prepare_resolves_sessions_for_calls_and_provenance(tmp_path,monkeypatch,mode):
    one=types.SimpleNamespace(model_name='neutral-one')
    two=types.SimpleNamespace(model_name='neutral-two')
    models=[one,two];calls=[];starts=[]
    def start():
        starts.append(1);return models
    monkeypatch.setattr(prep,'_session',start)
    def remove(img,session=None):
        assert session is one or session is two
        calls.append(session)
        a=np.zeros((img.height,img.width),np.uint8);a[20:80,20:80]=255
        return Image.fromarray(np.dstack([np.array(img),a]))
    monkeypatch.setitem(sys.modules,'rembg',types.SimpleNamespace(remove=remove))
    original=prep.best_alpha;seen=[]
    def best(src,sessions,*a,**kw):
        seen.extend(sessions);return original(src,sessions,*a,**kw)
    monkeypatch.setattr(prep,'best_alpha',best)
    src=tmp_path/'neutral-source.png';Image.new('RGB',(160,120),'blue').save(src)
    kw={} if mode=='default' else {'session':tuple(models)}
    scene=prep.prepare(str(src),str(tmp_path/'out'),**kw)
    assert calls==seen==models
    assert len(starts)==(1 if mode=='default' else 0)
    assert scene['matting']['models']==['neutral-one','neutral-two']
    assert prep.matting_provenance(tuple(models))['models']==['neutral-one','neutral-two']
