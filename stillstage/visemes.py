"""Vocals -> per-frame mouth states, and mouth states -> rig poses.

Works on a separated vocal stem (for example from Demucs) or any clean voice recording. No phoneme recognition:
states come from loudness and how much of the energy sits in the low band (round vowels).
  0 silent, 1 soft, 2 open, 3 round/wide
"""
import json, random
import numpy as np

POSE_FOR_STATE = {0: 'REST', 1: 'E', 2: 'AI', 3: 'O'}


# Explicit per-call limits; no process/global numeric limits are changed.
MAX_AUDIO_VALUES = 32_000_000
MAX_AUDIO_FRAMES = 100_000
MAX_AUDIO_WINDOW = 262_144


def audio_frame_boundaries(samples, sr, fps=24.0):
    """Full-time frames only, floor(N*fps/sr); decimal float FPS is not snapped.

    Bound input samples to32million, output states to100000 and each analysis
    window to262144 samples. Partial final frame time is discarded.
    """
    import math
    from numbers import Integral, Real
    from fractions import Fraction
    if not isinstance(sr, Integral) or isinstance(sr, (bool, np.bool_)) or sr <= 0:
        raise ValueError('sample rate must be a positive integer')
    if not isinstance(fps, Real) or isinstance(fps, (bool, np.bool_)):
        raise ValueError('fps must be a finite positive number')
    try:
        value=float(fps)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError('fps must be representable') from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError('fps must be finite and positive')
    rate=Fraction(str(value)); numerator,denominator=rate.numerator,rate.denominator
    if numerator > int(sr)*denominator:
        raise ValueError('fps cannot exceed sample rate')
    if type(samples) is not int or not 0 <= samples <= MAX_AUDIO_VALUES:
        raise ValueError('audio sample work limit')
    span=int(sr)*denominator
    if (span+numerator-1)//numerator > MAX_AUDIO_WINDOW:
        raise ValueError('audio window work limit')
    count=samples*numerator//span
    if count > MAX_AUDIO_FRAMES:
        raise ValueError('audio frame work limit')
    return [k*span//numerator for k in range(count+1)]


def states_from_audio(x, sr, fps=24.0, quiet=0.12, soft=0.35, open_=0.65, round_ratio=0.55):
    x = np.asarray(x)
    if x.ndim not in (1,2) or (x.ndim==2 and x.shape[1]==0) or x.size > MAX_AUDIO_VALUES:
        raise ValueError('audio must be bounded mono or samples-by-channels')
    if np.iscomplexobj(x):
        raise ValueError('audio samples must be real')
    boundaries=audio_frame_boundaries(len(x),sr,fps)
    try:
        x=x.astype(np.float64)
    except (ValueError,TypeError,OverflowError) as exc:
        raise ValueError('audio samples must be finite numeric values') from exc
    if not np.isfinite(x).all():
        raise ValueError('audio samples must be finite')
    if x.ndim > 1:
        x = x.mean(1)
    n = len(boundaries)-1
    hop = boundaries[1] if n else 0
    if n == 0:
        return []
    if any(boundaries[i+1]-boundaries[i]!=hop for i in range(n)):
        segments=[x[a:b] for a,b in zip(boundaries,boundaries[1:])]
        rms=np.array([np.sqrt((segment ** 2).mean()) for segment in segments])
        ref=np.percentile(rms[rms>0],95) if (rms>0).any() else 1.0
        lv=rms/ref
        low=[]
        for segment in segments:
            length=len(segment)
            spectrum=np.abs(np.fft.rfft(segment*np.hanning(length)))
            frequencies=np.fft.rfftfreq(length,1/sr)
            low.append(spectrum[(frequencies>150)&(frequencies<900)].sum() /
                       (spectrum[(frequencies>150)&(frequencies<4000)].sum()+1e-9))
        low=np.asarray(low)
        return _classify(lv,low,n,quiet,soft,open_,round_ratio)
    seg = x[:n * hop].reshape(n, hop)
    rms = np.sqrt((seg ** 2).mean(1))
    ref = np.percentile(rms[rms > 0], 95) if (rms > 0).any() else 1.0
    lv = rms / ref
    win = np.hanning(hop)
    sp = np.abs(np.fft.rfft(seg * win, axis=1))
    f = np.fft.rfftfreq(hop, 1 / sr)
    low = sp[:, (f > 150) & (f < 900)].sum(1) / (sp[:, (f > 150) & (f < 4000)].sum(1) + 1e-9)
    return _classify(lv,low,n,quiet,soft,open_,round_ratio)


def _classify(lv,low,n,quiet,soft,open_,round_ratio):
    if not np.isfinite(lv).all() or not np.isfinite(low).all():
        raise ValueError('audio analysis is not representable')
    st = np.where(lv < quiet, 0, np.where(lv < soft, 1, np.where(lv < open_, 2, np.where(low > round_ratio, 3, 2)))).tolist()
    for i in range(1, n - 1):  # no single-frame flicker
        if st[i] != st[i - 1] and st[i] != st[i + 1]:
            st[i] = st[i - 1]
    return st


def states_from_wav(path, fps=24.0):
    import soundfile as sf
    x, sr = sf.read(path)
    return states_from_audio(x, sr, fps)


def poses_from_states(states, fps=24, seed=7):
    """Map states to rig poses REST/E/AI/O. A 1-2 frame silence between voiced frames becomes MBP (lips close
    between syllables). Adds seeded 3-frame blinks every 2.5-4.5 s, never on a wide-open frame."""
    poses = [POSE_FOR_STATE[s] for s in states]
    n = len(states)
    for i in range(1, n - 1):
        for w in (1, 2):
            if i + w < n and states[i - 1] > 0 and all(states[j] == 0 for j in range(i, i + w)) and states[i + w] > 0:
                for j in range(i, i + w):
                    poses[j] = 'MBP'
    rnd = random.Random(seed)
    blink = [False] * n
    f = int(fps * rnd.uniform(1.5, 3))
    while f < n - 3:
        if all(states[j] != 3 for j in range(f, f + 3)):
            for j in range(f, f + 3):
                blink[j] = True
            f += int(fps * rnd.uniform(2.5, 4.5))
        else:
            f += 2
    return {'fps': fps, 'poses': poses, 'blink': blink}
