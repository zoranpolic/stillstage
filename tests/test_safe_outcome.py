from stillstage import backends
from test_safe_backend import setup_backend,low_stats


def test_confirmed_retry_reused_by_fresh_backend(tmp_path,monkeypatch):
    source,calls=setup_backend(tmp_path,monkeypatch,low_stats())
    shots=[{'name':'neutral','src':str(source),'frames':24}];out=str(tmp_path/'out')
    def backend():
        b=backends.LocalBackend(workers=1);b.changed=True;return b
    b=backend();b.render_stills(shots,out);b.rerender_safe(0,shots,out,24,1080)
    b.confirm_safe(0,shots,out,24,1080,True);assert len(calls)==2
    fresh=backend();fresh.render_stills(shots,out)
    assert len(calls)==2 and fresh.risks[0]['actual_mode']=='camera_only_original'
    assert fresh.contexts[0]['actors']==[]
    shots[0]['frames']=48;backend().render_stills(shots,out)
    assert len(calls)==3


def test_failed_or_corrupt_outcome_not_reused(tmp_path,monkeypatch):
    source,calls=setup_backend(tmp_path,monkeypatch,low_stats())
    shots=[{'name':'neutral','src':str(source),'frames':24}];out=str(tmp_path/'out')
    b=backends.LocalBackend(workers=1);b.changed=True
    b.render_stills(shots,out);b.rerender_safe(0,shots,out,24,1080)
    b.confirm_safe(0,shots,out,24,1080,False)
    b.render_stills(shots,out);assert len(calls)==3
    b.rerender_safe(0,shots,out,24,1080);b.confirm_safe(0,shots,out,24,1080,True)
    from pathlib import Path
    Path(b._safe_receipt(0,shots[0],out)).write_text('{bad')
    b.render_stills(shots,out);assert len(calls)==5


def test_identity_invalidates_picture_inputs_and_renderer(tmp_path,monkeypatch):
    from PIL import Image
    source,calls=setup_backend(tmp_path,monkeypatch,low_stats())
    shot={'name':'neutral','src':str(source),'frames':24};out=str(tmp_path/'out')
    b=backends.LocalBackend(workers=1);b.changed=True
    b.render_stills([shot],out);b.rerender_safe(0,[shot],out,24,1080);b.confirm_safe(0,[shot],out,24,1080,True)
    directory=b.layer_dirs[0]
    assert b._proven_safe(0,shot,directory,out,24,1080)
    for changed in ({**shot,'preset':'pull'},{**shot,'frames':48},{**shot,'overrides':{'props':[0]}}):
        assert not b._proven_safe(0,changed,directory,out,24,1080)
    assert not b._proven_safe(0,shot,directory,out,25,1080)
    assert not b._proven_safe(0,shot,directory,out,24,720)
    b.renderer='blender';assert not b._proven_safe(0,shot,directory,out,24,1080);b.renderer='fast2d'
    Image.new('RGB',(160,90),'red').save(source)
    assert not b._proven_safe(0,shot,directory,out,24,1080)


def test_qa_identity_change_invalidates_using_private_copy(tmp_path,monkeypatch):
    from pathlib import Path
    source,calls=setup_backend(tmp_path,monkeypatch,low_stats())
    private=tmp_path/'qa-private.py';private.write_bytes(Path(backends.qa.__file__).read_bytes())
    monkeypatch.setattr(backends.qa,'__file__',str(private))
    shot={'name':'neutral','src':str(source),'frames':24};out=str(tmp_path/'out')
    b=backends.LocalBackend(workers=1);b.changed=True
    b.render_stills([shot],out);b.rerender_safe(0,[shot],out,24,1080);b.confirm_safe(0,[shot],out,24,1080,True)
    assert b._proven_safe(0,shot,b.layer_dirs[0],out,24,1080)
    private.write_bytes(private.read_bytes()+b'\n# private fixture QA change\n')
    assert not b._proven_safe(0,shot,b.layer_dirs[0],out,24,1080)


import pytest


@pytest.mark.parametrize('safe_passes',[True,False])
def test_cut_only_persists_successful_post_retry_qa(tmp_path,monkeypatch,safe_passes):
    import json
    from pathlib import Path
    from stillstage import cut, review
    monkeypatch.setattr(review,'review_sheet',lambda *a:None)
    monkeypatch.setattr(review,'_build_review_sheet',lambda *a:(None, {'complete': True, 'issues': []}))
    monkeypatch.setattr(review,'caption_sheet',lambda *a:None)
    source,calls=setup_backend(tmp_path,monkeypatch,low_stats())
    spec=tmp_path/'shots.json';spec.write_text(json.dumps({'fps':24,'shots':[{'name':'neutral','src':str(source),'frames':24}]}))
    scans=[]
    def smear(shots,paths,out):
        scans.append(out)
        flag=True if len(scans)==1 else not safe_passes
        return {'threshold_pct':.6,'flagged':['neutral'] if flag else [],'shots':[{'shot':'neutral','flag':flag}]}
    monkeypatch.setattr(cut.qa,'smearscan',smear)
    monkeypatch.setattr(cut.assemble,'join_exact',lambda parts,out,*a,**k:out)
    monkeypatch.setattr(cut.assemble,'finish',lambda raw,out,*a,**k:out)
    monkeypatch.setattr(cut,'layout_captions',lambda *a,**k:([],{}))
    monkeypatch.setattr(cut.qa,'clock',lambda *a:{'clock_ok':True})
    monkeypatch.setattr(cut.qa,'dark_edge_frames',lambda *a:{'dark_top_frames':[],'dark_bottom_frames':[]})
    out=tmp_path/'out';report=cut.cut(str(spec),str(out),workers=1,changed=True)
    assert len(calls)==2 and len(scans)==2
    assert (out/'clips/000-neutral.safe-outcome.json').exists()==safe_passes
    b=backends.LocalBackend(workers=1);b.changed=True
    b.render_stills(json.loads(spec.read_text())['shots'],str(out))
    assert len(calls)==(2 if safe_passes else 3)
