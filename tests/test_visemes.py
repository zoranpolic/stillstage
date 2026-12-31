import numpy as np
from stillstage.visemes import states_from_audio, poses_from_states


def tone(seconds, sr=16000, f=220, amp=0.5):
    t = np.arange(int(seconds * sr)) / sr
    return amp * np.sin(2 * np.pi * f * t)


def test_silence_then_voice():
    sr = 16000
    x = np.concatenate([np.zeros(sr), tone(1, sr)])
    st = states_from_audio(x, sr, 24)
    assert len(st) == 48
    assert set(st[:20]) == {0}
    assert all(s > 0 for s in st[30:])


def test_low_vowel_is_round():
    st = states_from_audio(tone(1, f=300), 16000, 24)
    assert st.count(3) > len(st) // 2


def test_short_gap_closes_lips():
    track = poses_from_states([2, 2, 0, 2, 2, 0, 0, 2, 0, 0, 0, 0], fps=24)
    assert track['poses'][2] == 'MBP' and track['poses'][5:7] == ['MBP', 'MBP']
    assert track['poses'][8:] == ['REST'] * 4
    assert len(track['blink']) == 12


def test_blinks_avoid_wide_mouth():
    states = [3] * 240 + [1] * 240
    tr = poses_from_states(states, fps=24, seed=1)
    assert not any(tr['blink'][:240])
    assert any(tr['blink'][240:])
