"""Invocation spies only: no model inference, video encode or affine render."""
from pathlib import Path
import numpy as np
import pytest
from stillstage import backends, fast2d, qa
from test_safe_backend import setup_backend, low_stats


@pytest.mark.parametrize('draft,res', [(True,540),(False,1080)])
def test_initial_and_damped_backend_probes_keep_effective_resolution(tmp_path,monkeypatch,draft,res):
    source,_=setup_backend(tmp_path,monkeypatch,low_stats())
    monkeypatch.setattr(backends.motion,'render_shot',lambda *a,**kw:Path(a[2]).write_bytes(b'mocked-video'))
    observed=[]
    def probe(plan,*args,**kwargs):
        observed.append((plan['res'],plan.get('motion_scale',1.)))
        return {'through_pct':0.,'revealed_pct':qa.REVEALED_PCT+1 if len(observed)==1 else 0.,'frame':0}
    monkeypatch.setattr(backends.qa,'show_through',probe)
    backend=backends.LocalBackend(workers=1);backend.draft=draft
    backend.render_stills([{'name':'one','src':str(source),'frames':24}],str(tmp_path/'out'),24,res)
    assert observed == [(res,1.),(res,qa.MOTION_SCALES[0])]
    assert backend.risks[0]['motion_scale']==qa.MOTION_SCALES[0]
    assert not backend.risks[0]['fallback']


@pytest.mark.parametrize('res',[540,1080])
def test_actual_show_through_passes_resolution_to_frames_and_coverage(monkeypatch,res):
    seen=[]
    def frames(plan):
        seen.append(('frames',plan['res'],len(plan['camera']),len(plan['motion'][0])))
        # Tiny synthetic values stand in for pixels: this tests invocation plumbing,
        # not the renderer's output dimensions or resolution-equivalent heuristics.
        yield np.zeros((64,64,3),np.uint8)
    def coverage(plan,frame):
        seen.append(('coverage',plan['res'],frame))
        return np.zeros((64,64),np.float32)
    monkeypatch.setattr(fast2d,'frames',frames);monkeypatch.setattr(fast2d,'coverage',coverage)
    plan={'res':res,'actors':[{}],'motion':[[(0,1,1,0),(1,1,1,0)]],
          'camera':[(0,0,1),(0,0,1)],'plate':'unused'}
    result=qa.show_through(plan,'source-unused')
    assert result=={'through_pct':0.,'revealed_pct':0.,'frame':0}
    assert seen==[('frames',res,1,1),('frames',res,1,1),('coverage',res,0)]*2
    assert plan['res']==res and len(plan['camera'])==2
