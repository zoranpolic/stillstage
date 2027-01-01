from pathlib import Path
import types,sys
import numpy as np
from PIL import Image
import pytest
from stillstage import prep

@pytest.mark.parametrize('edge',['firm','soft'])
def test_synthetic_soft_edges_preserve_framing_extent(tmp_path,monkeypatch,edge):
    fixtures=Path(__file__).parent/'fixtures/matting'
    sessions=[types.SimpleNamespace(model_name=n) for n in ['main','alternate']]
    calls=[]
    def remove(src,session=None):
        calls.append(session.model_name)
        alpha=Image.open(fixtures/('main.png' if session is sessions[0] else edge+'.png'))
        return Image.fromarray(np.dstack([np.array(src),np.array(alpha)]))
    monkeypatch.setitem(sys.modules,'rembg',types.SimpleNamespace(remove=remove))
    scores=iter([0.,1.]);monkeypatch.setattr(prep,'cutout_score',lambda *a:next(scores))
    scene=prep.prepare(str(fixtures/'scene.png'),str(tmp_path/'out'),session=sessions)
    assert calls==['main','alternate'] and scene['risk']['cutout_choice']==0
    assert len(scene['framing_extra'])==1
    x,y,w,h=scene['framing_extra'][0]['bbox']
    assert 113<=x<=117 and 18<=y<=22 and x+w>=139 and y+h>=108
    assert scene['matting']['models']==['main','alternate']
