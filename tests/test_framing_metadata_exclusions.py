"""Metadata-only exclusions preserve foreground pixels, plate and risk."""
import sys
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from stillstage import prep


@pytest.mark.parametrize('boxes',[None,{},[[1,2,3]],[[True,0,4,4]],[[0.,0,4,4]],
                                  [[-1,0,4,4]],[[0,0,0,4]],[[0,0,4,-1]],[[190,0,20,4]],[[0,115,4,10]]])
def test_rejects_invalid_rectangles(boxes):
    with pytest.raises(ValueError,match='framing_exclude_boxes'):
        prep.framing_exclusion_mask(boxes,(200,120))


def test_removes_beam_but_retains_soft_seeded_head():
    alpha=np.zeros((120,200),np.uint8)
    alpha[10:55,105:140]=60;alpha[30:50,110:130]=255
    alpha[5:110,155:175]=255
    keep=np.zeros_like(alpha);excl=np.zeros_like(alpha,dtype=bool)
    before=prep.framing_extras([alpha],keep,excl)
    after=prep.framing_extras([alpha],keep,excl|prep.framing_exclusion_mask([[150,0,30,120]],(200,120)))
    assert len(before)==2 and len(after)==1
    assert after[0]['bbox']==[105,10,35,45] and after[0]['heads']


def test_metadata_override_preserves_actor_plate_risk_and_cutout_exclusions(tmp_path,monkeypatch):
    source=tmp_path/'source.png'
    rgb=np.random.default_rng(1).integers(0,255,(120,200,3),dtype=np.uint8)
    Image.fromarray(rgb).save(source)
    def remove(image,session=None):
        alpha=np.zeros((120,200),np.uint8)
        if session=='main':alpha[60:110,20:60]=255
        else:
            alpha[10:55,105:140]=60;alpha[30:50,110:130]=255;alpha[5:110,155:175]=255
        return Image.fromarray(np.dstack([rgb,alpha]))
    monkeypatch.setitem(sys.modules,'rembg',SimpleNamespace(remove=remove))
    def run(name,extra):
        return prep.prepare(str(source),str(tmp_path/name),session=['main','other'],
                            overrides={'exclude_boxes':[[25,75,8,8]],**extra})
    default=run('default',{})
    empty=run('empty',{'framing_exclude_boxes':[]})
    filtered=run('filtered',{'framing_exclude_boxes':[[150,0,30,120]]})
    assert default['framing_extra']==empty['framing_extra']
    assert len(default['framing_extra'])==2 and len(filtered['framing_extra'])==1
    for scene,name in [(empty,'empty'),(filtered,'filtered')]:
        assert scene['risk']==default['risk'] and scene['alpha_stats']==default['alpha_stats']
        assert np.array_equal(Image.open(tmp_path/name/'plate.png'),Image.open(tmp_path/'default/plate.png'))
        assert len(scene['actors'])==len(default['actors'])
        for a,b in zip(scene['actors'],default['actors']):
            assert Path(a['png']).read_bytes()==Path(b['png']).read_bytes()
            assert not np.asarray(Image.open(a['png']))[75:83,25:33,3].any()
        assert np.array_equal(np.asarray(Image.open(tmp_path/name/'plate.png').convert('RGB'))[75:83,25:33],rgb[75:83,25:33])
