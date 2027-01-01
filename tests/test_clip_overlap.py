"""Local speculative clip scheduling must not race custom backend ownership."""
import json
import threading
from pathlib import Path
import pytest
from stillstage import backends,cut,review


@pytest.fixture
def isolated_cut(tmp_path,monkeypatch):
    source=tmp_path/'clip.mp4';source.write_bytes(b'source')
    spec=tmp_path/'shots.json'
    spec.write_text(json.dumps({'shots':[{'name':'x','kind':'clip','src':str(source),'frames':24}]}))
    observed=[]
    def join(parts,out,*args,**kwargs):
        observed.append(Path(parts[0]).read_bytes());return out
    monkeypatch.setattr(cut.assemble,'join_exact',join)
    monkeypatch.setattr(cut.assemble,'finish',lambda raw,out,*a,**kw:out)
    monkeypatch.setattr(cut.qa,'clock',lambda *a:{'clock_ok':True})
    monkeypatch.setattr(cut.qa,'dark_edge_frames',lambda *a:{})
    monkeypatch.setattr(review,'caption_sheet',lambda *a:None)
    monkeypatch.setattr(review,'review_sheet',lambda *a:None)
    return spec,tmp_path/'out',observed


def test_custom_local_subclass_retains_nonstill_output_ownership(isolated_cut,monkeypatch):
    spec,out,observed=isolated_cut
    class Custom(backends.LocalBackend):
        def render_stills(self,shots,directory,fps,res):
            path=Path(directory)/'clips/000-x.mp4';path.write_bytes(b'custom-backend')
            return [str(path)]
    monkeypatch.setattr(backends,'load',lambda *a,**kw:Custom())
    monkeypatch.setattr(cut.clips,'render_clip',lambda *a:pytest.fail('custom clip rendered twice'))
    cut.cut(str(spec),str(out),smear=False)
    assert observed==[b'custom-backend']


def test_builtin_local_still_work_overlaps_clip(isolated_cut,monkeypatch):
    spec,out,observed=isolated_cut;started=threading.Event()
    backend=backends.LocalBackend()
    def stills(*args):
        assert started.wait(2),'clip waited for still barrier'
        return [None]
    def clip(shot,path,*args):
        started.set();Path(path).write_bytes(b'local-clip');return path
    monkeypatch.setattr(backend,'render_stills',stills)
    monkeypatch.setattr(backends,'load',lambda *a,**kw:backend)
    monkeypatch.setattr(cut.clips,'render_clip',clip)
    cut.cut(str(spec),str(out),smear=False)
    assert observed==[b'local-clip']
