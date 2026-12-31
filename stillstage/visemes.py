"""Vocals -> per-frame mouth states, and mouth states -> rig poses.

Works on a separated vocal stem (for example from Demucs) or any clean voice recording. No phoneme recognition:
states come from loudness and how much of the energy sits in the low band (round vowels).
  0 silent, 1 soft, 2 open, 3 round/wide
"""
import json, random
import numpy as np

POSE_FOR_STATE = {0: 'REST', 1: 'E', 2: 'AI', 3: 'O'}


def states_from_audio(x, sr, fps=24.0, quiet=0.12, soft=0.35, open_=0.65, round_ratio=0.55):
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
