"""Known-ground-truth 2D composites; no encoder, model or production source."""
import hashlib
import numpy as np
from PIL import Image
import pytest
from stillstage import qa


def known_scene(tmp_path,alpha,dx):
    source=tmp_path/'source.png';Image.new('RGB',(64,36),(0,0,0)).save(source)
    plate=np.zeros((36,64,3),np.uint8);plate[8:16,8:16]=255
    filled=tmp_path/'filled.png';Image.fromarray(plate).save(filled)
    actor=np.zeros((36,64,4),np.uint8);actor[8:16,8:16]=[255,0,0,alpha]
    layer=tmp_path/'actor.png';Image.fromarray(actor).save(layer)
    meta={'png':str(layer),'bbox':[8,8,8,8],'base':[12,16],'name':'neutral'}
    states=[(0,1,1,x) for x in dx]
    plan={'W':64,'H':36,'res':36,'plate':str(filled),'actors':[meta],
          'camera':[(32,18,1)]*len(dx),'motion':[states],
          'framing_actors':[meta],'framing_motion':[states]}
    policy={'source_size':[64,36],'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'coverage':'complete','regions':[{'id':'structure','owner':'plate','rect':[8,8,16,16],'frames':'all'}],
            'max_critical_revealed_pct':0,'on_exceeded':'safe_original'}
    return plan,str(source),policy


def test_opaque_stationary_patch_is_actually_invisible(tmp_path):
    plan,source,policy=known_scene(tmp_path,255,[0,0])
    result=qa.show_through(plan,source,B=1,solid=1,min_patch=1,reveal_policy=policy)
    assert result['critical_visible_fill_pct']==0 and result['reveal_status']=='clear'


def test_one_pixel_shift_reveals_exact_known_strip(tmp_path):
    plan,source,policy=known_scene(tmp_path,255,[0,1])
    result=qa.show_through(plan,source,B=1,solid=1,min_patch=1,reveal_policy=policy)
    assert result['critical_revealed_pct']==pytest.approx(12.5)
    assert result['critical_through_pct']==0 and result['reveal_status']=='exceeded'
    assert result['critical_frame']==1


def test_fractional_alpha_exposes_real_fill_even_if_blocks_discard_it(tmp_path):
    plan,source,policy=known_scene(tmp_path,128,[0,0])
    result=qa.show_through(plan,source,B=1,solid=9,min_patch=99,reveal_policy=policy)
    assert result['through_pct']==0
    assert result['critical_through_pct']==pytest.approx(100)
    assert result['critical_visible_fill_pct']==pytest.approx(100)
    assert result['reveal_status']=='exceeded'


@pytest.mark.parametrize('expose',[False,True])
def test_backend_uses_real_pixel_measurement_with_fake_encoder(tmp_path,monkeypatch,expose):
    from stillstage import backends
    from test_safe_backend import setup_backend,low_stats
    source,calls=setup_backend(tmp_path,monkeypatch,low_stats())
    original=backends.prep.prepare
    def prepare(src,directory,*args,**kwargs):
        original(src,directory,*args,**kwargs)
        if expose:
            from pathlib import Path
            path=Path(directory)/'plate.png'
            with Image.open(path) as image: data=np.array(image.convert('RGB'))
            data[30:38,50:58]=255
            Image.fromarray(data).save(path)
    monkeypatch.setattr(backends.prep,'prepare',prepare)
    policy={'source_size':[160,90],'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'coverage':'complete','regions':[{'id':'rail','owner':'plate','rect':[50,30,58,38],'frames':'all'}],
            'max_critical_revealed_pct':0,'on_exceeded':'safe_original'}
    be=backends.LocalBackend(workers=1)
    be.render_stills([{'name':'neutral','src':str(source),'frames':3,'reveal_policy':policy}],str(tmp_path/'out'),res=90)
    report=be.risks[0]['reveal_policy']
    if expose:
        assert report['status']=='exceeded' and report['motion_reduced']
        assert be.risks[0]['actual_mode']=='camera_only_original'
        assert calls[-1]==(3,0)
    else:
        assert report['status']=='satisfied' and not report['motion_reduced']
        assert be.risks[0]['actual_mode']=='cutout_motion'
        assert calls[-1]==(3,1)
