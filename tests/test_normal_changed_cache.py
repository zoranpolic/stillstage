"""Fresh normal provenance supports a later one-shot changed cut."""
import json
from pathlib import Path
import pytest
from stillstage import backends
from test_safe_backend import setup_backend, low_stats


def test_normal_then_changed_reuses_five_clips(tmp_path,monkeypatch):
    source,calls=setup_backend(tmp_path,monkeypatch,low_stats())
    shots=[{'name':str(i),'src':str(source),'frames':96} for i in range(6)]
    backend=backends.LocalBackend(workers=1);out=str(tmp_path/'out')
    paths=backend.render_stills(shots,out)
    before=[Path(p).read_bytes() for p in paths]
    assert len(calls)==6
    backend.changed=True;shots[2]['preset']='pull'
    backend.render_stills(shots,out)
    assert len(calls)==7
    assert [r['render_cache_hit'] for r in backend.timing_report()]==[True,True,False,True,True,True]
    assert all(Path(p).read_bytes()==before[i] for i,p in enumerate(paths) if i!=2)


def test_legacy_weak_hit_is_never_promoted(tmp_path,monkeypatch):
    source,calls=setup_backend(tmp_path,monkeypatch,low_stats())
    backend=backends.LocalBackend(workers=1);out=str(tmp_path/'out')
    shots=[{'name':'one','src':str(source),'frames':24}]
    output=backend.render_stills(shots,out)[0];plan=backend.contexts[0]
    directory=backend.layer_dirs[0]
    weak=backends.sha16_str({'plan':plan,'scene':backends.sha16(str(Path(directory)/'scene.json')),
        'plate':backends.sha16(plan['plate']),
        'renderer':['fast2d',backends.sha16(backends.motion.renderer_file('fast2d'))],
        'planner':backends.sha16(backends.motion.__file__)})
    receipt=Path(output+'.cache.json');legacy={'stamp':weak,'video':backends.sha16(output)}
    receipt.write_text(json.dumps(legacy));before=receipt.read_bytes()
    backend.render_stills(shots,out)
    assert len(calls)==1 and receipt.read_bytes()==before
    backend.changed=True;backend.render_stills(shots,out)
    assert len(calls)==2 and json.loads(receipt.read_text())['stamp']!=weak


@pytest.mark.parametrize('mutation',['actor','source','runtime','mask'])
def test_unstable_render_does_not_publish_proof(tmp_path,monkeypatch,mutation):
    source,calls=setup_backend(tmp_path,monkeypatch,low_stats())
    mask=tmp_path/'mask.png';mask.write_bytes(b'mask')
    shots=[{'name':'one','src':str(source),'frames':24,
            'overrides':{'retain_background_mask':str(mask)}}]
    backend=backends.LocalBackend(workers=1)
    original=backends.motion.render_shot;real_sha=backends.sha16;changed=[]
    def sha(path):
        if mutation=='runtime' and changed and path==backends.qa.__file__:return 'changed-runtime'
        return real_sha(path)
    monkeypatch.setattr(backends,'sha16',sha)
    def render(directory,frames,output,*args,**kw):
        original(directory,frames,output,*args,**kw)
        if mutation=='actor':Path(directory,'actor.png').write_bytes(b'changed')
        elif mutation=='source':source.write_bytes(b'changed')
        elif mutation=='mask':mask.write_bytes(b'changed')
        changed.append(True)
    monkeypatch.setattr(backends.motion,'render_shot',render)
    with pytest.raises(RuntimeError,match='inputs changed'):
        backend.render_stills(shots,str(tmp_path/'out'))
    assert not list((tmp_path/'out/clips').glob('*.cache.json'))


def test_normal_successful_safe_retry_is_reusable_by_changed(tmp_path,monkeypatch):
    source,calls=setup_backend(tmp_path,monkeypatch,low_stats())
    shots=[{'name':'one','src':str(source),'frames':24}];out=str(tmp_path/'out')
    normal=backends.LocalBackend(workers=1)
    normal.render_stills(shots,out);normal.rerender_safe(0,shots,out,24,1080)
    normal.confirm_safe(0,shots,out,24,1080,True)
    assert len(calls)==2
    changed=backends.LocalBackend(workers=1);changed.changed=True
    changed.render_stills(shots,out)
    assert len(calls)==2 and changed.risks[0]['actual_mode']=='camera_only_original'
