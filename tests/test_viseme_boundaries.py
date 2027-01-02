import numpy as np
import pytest
from stillstage import visemes as v

def test_exact_clocks_and_tail():
 assert v.audio_frame_boundaries(6001,48000,24)==[0,2000,4000,6000]
 assert v.audio_frame_boundaries(1837,44100,24)==[0]
 assert v.audio_frame_boundaries(1838,44100,24)==[0,1837]
 assert v.audio_frame_boundaries(3675,44100,24)==[0,1837,3675]
 b=v.audio_frame_boundaries(9261000,44100,24)
 assert len(b)==5041 and b[-1]==9261000
 assert v.audio_frame_boundaries(100000,44100,29.97)[-1]==int((len(v.audio_frame_boundaries(100000,44100,29.97))-1)*44100*100/2997)

@pytest.mark.parametrize('sr,fps',[(True,24),(0,24),(1.5,1),(48000,True),(48000,float('nan')),(10,11)])
def test_bad_clock(sr,fps):
 with pytest.raises(ValueError):v.states_from_audio([],sr,fps)

@pytest.mark.parametrize('x',[np.array(1),np.zeros((2,0)),np.zeros((2,2,2)),[float('nan')],[float('inf')]])
def test_bad_audio(x):
 with pytest.raises(ValueError):v.states_from_audio(x,48000)

def test_empty_short_and_work_bounds():
 assert v.states_from_audio([],44100)==[]
 assert v.states_from_audio(np.zeros(1837),44100)==[]
 with pytest.raises(ValueError):v.audio_frame_boundaries(10**100,48000,24)

def test_variable_reference(monkeypatch):
 x=np.concatenate([np.zeros(1837),np.ones(1838),np.zeros(1837),np.ones(1838)])
 assert len(v.states_from_audio(x,44100))==4
 lengths=[];original=np.hanning
 monkeypatch.setattr(np,'hanning',lambda n:lengths.append(n) or original(n))
 v.states_from_audio(x,44100)
 assert set(lengths)=={1837,1838}

def test_divisible_matches_frozen_algorithm():
 x=np.random.default_rng(7).normal(size=24001)
 assert v.states_from_audio(x,48000)==_legacy_states(x,48000)


# Frozen divisible-window reference; no repository-history dependency.
def _legacy_states(x, sr, fps=24.0, quiet=0.12, soft=0.35, open_=0.65, round_ratio=0.55):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(1)
    hop = int(sr / fps)
    n = len(x) // hop
    if n == 0:
        return []
    seg = x[:n * hop].reshape(n, hop)
    rms = np.sqrt((seg ** 2).mean(1))
    ref = np.percentile(rms[rms > 0], 95) if (rms > 0).any() else 1.0
    lv = rms / ref
    win = np.hanning(hop)
    sp = np.abs(np.fft.rfft(seg * win, axis=1))
    f = np.fft.rfftfreq(hop, 1 / sr)
    low = sp[:, (f > 150) & (f < 900)].sum(1) / (sp[:, (f > 150) & (f < 4000)].sum(1) + 1e-9)
    st = np.where(lv < quiet, 0, np.where(lv < soft, 1, np.where(lv < open_, 2, np.where(low > round_ratio, 3, 2)))).tolist()
    for i in range(1, n - 1):  # no single-frame flicker
        if st[i] != st[i - 1] and st[i] != st[i + 1]:
            st[i] = st[i - 1]
    return st




@pytest.mark.parametrize('x',[np.array([1+2j]),np.array([1+2j],dtype=object),np.zeros((2,2),dtype=complex)])
def test_complex_audio_is_rejected_without_projection(x):
 with pytest.raises(ValueError):v.states_from_audio(x,48000)
