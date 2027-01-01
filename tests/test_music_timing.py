"""Only nonmusical constant and impulse signal fixtures; no music assets."""
import wave

import numpy as np
import pytest

from stillstage.cli import main
from stillstage.music_timing import detect_onset_frames, snap_boundaries
from stillstage.plan import plan_csv


def pcm(path, *, width=2, channels=1, frames=100, pulses=(21, 59), constant=False):
    # 1000 samples/sec, 10 samples/video frame; impulses occupy whole bins.
    values = np.full((frames * 10, channels), 0.25 if constant else 0.0)
    for frame in pulses if not constant else ():
        values[frame * 10:(frame + 1) * 10] = 0.75
    if channels == 2:
        values[:, 1] *= -1
    ints = (values * 2 ** (8 * width - 1)).astype(np.int64).reshape(-1)
    if width == 1:
        raw = (ints + 128).astype(np.uint8).tobytes()
    elif width == 3:
        raw = np.column_stack([ints & 255, (ints >> 8) & 255, (ints >> 16) & 255]).astype(np.uint8).tobytes()
    else:
        raw = ints.astype(f'<i{width}').tobytes()
    with wave.open(str(path), 'wb') as stream:
        stream.setparams((channels, width, 1000, 0, 'NONE', 'not compressed'))
        stream.writeframes(raw)
    return path


@pytest.mark.parametrize('width', [1, 2, 3, 4])
@pytest.mark.parametrize('channels', [1, 2])
def test_integer_pcm_and_opposite_phase_stereo(tmp_path, width, channels):
    path = pcm(tmp_path / 'signal.wav', width=width, channels=channels)
    before = path.read_bytes()
    assert detect_onset_frames(path, 100) == [21, 59]
    assert detect_onset_frames(path, 100) == [21, 59]
    assert path.read_bytes() == before


@pytest.mark.parametrize('constant', [False, True])
def test_silence_and_constant_have_no_onsets(tmp_path, constant):
    assert detect_onset_frames(pcm(tmp_path / 'signal.wav', pulses=(), constant=constant), 100) == []


def test_ties_collisions_and_tolerance():
    assert snap_boundaries([0, 20, 40, 60], [18, 22, 39, 41], 3)[0] == [0, 18, 39, 60]
    snapped, report = snap_boundaries([0, 10, 11, 12, 30], [11], 3)
    assert snapped == [0, 10, 11, 12, 30]
    assert all(row['shift_frames'] == 0 for row in report)
    assert snap_boundaries([0, 10, 20], [14], 3)[0] == [0, 10, 20]
    assert snap_boundaries([0, 10, 20], [9], 0)[0] == [0, 10, 20]


@pytest.mark.parametrize('bad', [-1, True, 1.2])
def test_invalid_tolerance(bad):
    with pytest.raises(ValueError, match='snap_frames'):
        snap_boundaries([0, 20], [], bad)


@pytest.mark.parametrize('frames', [0, 1, 99])
def test_empty_short_or_insufficient(tmp_path, frames):
    with pytest.raises(ValueError, match='too short'):
        detect_onset_frames(pcm(tmp_path / 'short.wav', frames=frames, pulses=()), 100, required_frames=100)


def test_malformed_truncated_and_float_wav(tmp_path):
    path = tmp_path / 'bad.wav'
    path.write_bytes(b'not a WAV')
    with pytest.raises(ValueError, match='malformed'):
        detect_onset_frames(path, 100)
    pcm(path)
    raw = path.read_bytes()
    path.write_bytes(raw[:-10])
    with pytest.raises(ValueError, match='truncated'):
        detect_onset_frames(path, 100)
    # IEEE float format (including nonfinite payloads) is unsupported outright.
    raw = bytearray(raw)
    raw[20:22] = (3).to_bytes(2, 'little')
    path.write_bytes(raw)
    with pytest.raises(ValueError, match='malformed'):
        detect_onset_frames(path, 100)


def setup_plan(tmp_path):
    (tmp_path / 'art.png').write_bytes(b'test placeholder')
    source = tmp_path / 'input.csv'
    source.write_text('image,frames,caption,name\nart.png,20,one,A\nart.png,40,,B\nart.png,40,three,C\n')
    return source, tmp_path / 'shots.json', pcm(tmp_path / 'signal.wav')


def test_plan_rebases_captions_without_changing_order_total_or_source(tmp_path):
    source, out, audio = setup_plan(tmp_path)
    original = audio.read_bytes()
    spec = plan_csv(source, out, fps=100, music=audio, snap_frames=2)
    assert [s['frames'] for s in spec['shots']] == [21, 38, 41]
    assert [s['name'] for s in spec['shots']] == ['A', 'B', 'C']
    assert spec['captions'] == [{'text': 'one', 'start': 0, 'end': 21}, {'text': 'three', 'start': 59, 'end': 100}]
    assert [r['shift_frames'] for r in spec['music_timing']['boundary_shifts']] == [1, -1]
    assert spec['music_timing']['onset_frames'] == [21, 59]
    assert audio.read_bytes() == original
    assert str(audio) not in out.read_text()


def test_default_and_no_onsets_unchanged(tmp_path):
    source, out, audio = setup_plan(tmp_path)
    base = plan_csv(source, out, fps=100)
    assert 'music_timing' not in base
    pcm(audio, pulses=())
    aligned = plan_csv(source, out, fps=100, music=audio, overwrite=True)
    aligned.pop('music_timing')
    assert aligned == base


def test_cli_reports_and_rejects_orphan_flag(tmp_path, capsys):
    source, out, audio = setup_plan(tmp_path)
    assert main(['plan', str(source), str(out), '--fps', '100', '--music', str(audio)]) == 0
    assert 'onset_frames' in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(['plan', str(source), str(out), '--snap-frames', '2'])


@pytest.mark.parametrize('hardlink', [False, True])
def test_output_cannot_replace_audio(tmp_path, hardlink):
    source, out, audio = setup_plan(tmp_path)
    if hardlink:
        out.hardlink_to(audio)
    else:
        out = audio
    before = audio.read_bytes()
    with pytest.raises(ValueError, match='input music'):
        plan_csv(source, out, fps=100, music=audio, overwrite=True)
    assert audio.read_bytes() == before


def test_invalid_music_preserves_existing_output(tmp_path):
    source, out, audio = setup_plan(tmp_path)
    out.write_text('keep')
    audio.write_bytes(b'invalid')
    with pytest.raises(ValueError):
        plan_csv(source, out, fps=100, music=audio, overwrite=True)
    assert out.read_text() == 'keep'


def test_many_adjacent_boundaries_preserve_invariants():
    rng = np.random.default_rng(7)
    for _ in range(100):
        original = [0] + np.cumsum(rng.integers(1, 8, 30)).tolist()
        onsets = rng.integers(0, original[-1] + 1, 80).tolist()
        snapped, shifts = snap_boundaries(original, onsets, 4)
        assert len(snapped) == len(original)
        assert snapped[0] == 0 and snapped[-1] == original[-1]
        assert all(b > a for a, b in zip(snapped, snapped[1:]))
        assert all(abs(a - b) <= 4 for a, b in zip(original, snapped))
        assert all(row['snapped_frame'] == snapped[row['boundary']] for row in shifts)


@pytest.mark.parametrize('channels', [3, 4])
def test_unsupported_channels(tmp_path, channels):
    path = pcm(tmp_path / 'signal.wav', channels=channels)
    with pytest.raises(ValueError, match='mono/stereo'):
        detect_onset_frames(path, 100)


@pytest.mark.parametrize('fps', [0, -1, 1.5, True])
def test_invalid_detector_fps(tmp_path, fps):
    with pytest.raises(ValueError, match='fps'):
        detect_onset_frames(tmp_path / 'unused.wav', fps)


@pytest.mark.parametrize('extensible', [False, True])
def test_explicit_float_format_rejected_before_wave_decodes(tmp_path, monkeypatch, extensible):
    import struct
    import stillstage.music_timing as timing
    path = tmp_path / 'float.wav'
    fmt = struct.pack('<HHIIHH', 0xfffe if extensible else 3, 1, 1000, 4000, 4, 32)
    if extensible:
        fmt += struct.pack('<HHI', 22, 32, 0) + bytes.fromhex('0300000000001000800000aa00389b71')
    # Nonfinite float bytes must never be reinterpreted as signed PCM integers.
    payload = struct.pack('<fff', float('nan'), float('inf'), -float('inf')) * 100
    body = b'WAVEfmt ' + struct.pack('<I', len(fmt)) + fmt + b'data' + struct.pack('<I', len(payload)) + payload
    path.write_bytes(b'RIFF' + struct.pack('<I', len(body)) + body)
    monkeypatch.setattr(timing.wave, 'open', lambda *a, **k: pytest.fail('float reached wave decoder'))
    with pytest.raises(ValueError, match='integer PCM'):
        detect_onset_frames(path, 100)


def test_extensible_pcm_format_guard_accepts_integer_guid():
    import io
    import struct
    from stillstage.music_timing import _require_integer_pcm
    fmt = struct.pack('<HHIIHHHHI', 0xfffe, 1, 1000, 2000, 2, 16, 22, 16, 0)
    fmt += bytes.fromhex('0100000000001000800000aa00389b71')
    body = b'WAVEfmt ' + struct.pack('<I', len(fmt)) + fmt
    _require_integer_pcm(io.BytesIO(b'RIFF' + struct.pack('<I', len(body)) + body))
