"""Conservative onset suggestions from supplied PCM WAV; never edits audio."""
import wave
from pathlib import Path

import numpy as np


def _positive_int(value, label, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f'{label} must be an integer >= {minimum}')


def _require_integer_pcm(stream):
    """Check the actual RIFF format, independently of wave's version support."""
    header = stream.read(12)
    if len(header) != 12 or header[:4] != b'RIFF' or header[8:] != b'WAVE':
        raise ValueError('malformed or unsupported PCM WAV')
    limit = int.from_bytes(header[4:8], 'little') + 8
    while stream.tell() + 8 <= limit:
        chunk = stream.read(8)
        if len(chunk) != 8:
            break
        size = int.from_bytes(chunk[4:], 'little')
        if stream.tell() + size > limit:
            break
        if chunk[:4] == b'fmt ':
            fmt = stream.read(min(size, 40))
            if len(fmt) < 16:
                break
            tag = int.from_bytes(fmt[:2], 'little')
            if tag == 1:
                return
            # WAVE_FORMAT_EXTENSIBLE must explicitly identify integer PCM.
            pcm_guid = bytes.fromhex('0100000000001000800000aa00389b71')
            if (tag == 0xfffe and len(fmt) >= 40
                    and int.from_bytes(fmt[16:18], 'little') >= 22
                    and fmt[24:40] == pcm_guid):
                return
            raise ValueError('malformed or unsupported PCM WAV: integer PCM required')
        stream.seek(size + (size & 1), 1)
    raise ValueError('malformed or unsupported PCM WAV: missing format chunk')


def detect_onset_frames(path, fps, *, required_frames=2):
    """Return frame-bin energy rises, not estimated beats or phoneme timings.

    Supports uncompressed integer PCM WAV, 8/16/24/32 bits, mono or stereo.
    Stereo uses channel energy (opposite phases do not cancel). Frame zero is
    ignored because there is no preceding audio to establish an onset.
    """
    _positive_int(fps, 'fps')
    _positive_int(required_frames, 'required_frames')
    try:
        with Path(path).open('rb') as source:
            _require_integer_pcm(source)
            source.seek(0)
            return _detect_from_pcm(source, fps, required_frames)
    except (wave.Error, EOFError) as exc:
        raise ValueError('malformed or unsupported PCM WAV') from exc


def _detect_from_pcm(source, fps, required_frames):
    try:
        with wave.open(source, 'rb') as stream:
            channels, width, rate, count = (stream.getnchannels(), stream.getsampwidth(),
                                            stream.getframerate(), stream.getnframes())
            if stream.getcomptype() != 'NONE' or channels not in (1, 2) or width not in (1, 2, 3, 4):
                raise ValueError('music needs uncompressed 8/16/24/32-bit mono/stereo PCM WAV')
            if rate < fps or count * fps < max(2, required_frames) * rate:
                raise ValueError('music WAV is too short for the plan (at least two video frames required)')
            raw = stream.readframes(count)
    except (wave.Error, EOFError) as exc:
        raise ValueError('malformed or unsupported PCM WAV') from exc
    if len(raw) != count * channels * width:
        raise ValueError('truncated PCM WAV sample data')
    if width == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128) / 128
    elif width == 3:
        octets = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        integers = octets[:, 0] | (octets[:, 1] << 8) | (octets[:, 2] << 16)
        integers = (integers ^ 0x800000) - 0x800000
        samples = integers.astype(np.float64) / 8388608
    else:
        samples = np.frombuffer(raw, dtype=f'<i{width}').astype(np.float64) / (2 ** (width * 8 - 1))
    if not np.isfinite(samples).all():
        raise ValueError('music WAV contains nonfinite samples')
    power = np.mean(samples.reshape(-1, channels) ** 2, axis=1)
    # Only complete video frames participate; bins use exact integer boundaries.
    nframes = count * fps // rate
    edges = np.arange(nframes + 1, dtype=np.int64) * rate // fps
    totals = np.concatenate(([0.0], np.cumsum(power)))
    energy = np.sqrt((totals[edges[1:]] - totals[edges[:-1]]) / np.diff(edges))
    rises = np.maximum(0, np.diff(energy, prepend=energy[0]))
    peak = float(np.max(rises))
    if peak <= 1e-8:
        return []
    # Relative threshold avoids treating low numerical noise as a transient.
    threshold = max(1e-8, peak * 0.25, float(np.median(rises)) * 3)
    candidates = np.flatnonzero(rises >= threshold)
    # A plateau represents one transient. Keep its strongest bin, then earliest.
    onsets = []
    for group in np.split(candidates, np.flatnonzero(np.diff(candidates) > 1) + 1):
        if group.size:
            onsets.append(int(max(group, key=lambda frame: (rises[frame], -frame))))
    return onsets


def snap_boundaries(boundaries, onsets, tolerance, *, min_frames=1):
    """Snap interior boundaries, preserving endpoints and positive shot lengths.

    Process left to right. Each choice must leave room before the next original
    boundary; infeasible onsets are skipped. Nearest onset wins, ties go earlier.
    Original boundaries are retained when no feasible onset is in tolerance.
    """
    _positive_int(tolerance, 'snap_frames', 0)
    _positive_int(min_frames, 'min_frames')
    boundaries = list(boundaries)
    if len(boundaries) < 2 or boundaries[0] != 0:
        raise ValueError('boundaries must start at zero and contain an endpoint')
    for value in boundaries:
        _positive_int(value, 'boundary', 0)
    if any(b - a < min_frames for a, b in zip(boundaries, boundaries[1:])):
        raise ValueError('shot lengths must meet min_frames')
    onsets = sorted(set(onsets))
    for value in onsets:
        _positive_int(value, 'onset', 0)
    snapped = [0]
    shifts = []
    for index, original in enumerate(boundaries[1:-1], 1):
        lower = snapped[-1] + min_frames
        upper = boundaries[index + 1] - min_frames
        feasible = [frame for frame in onsets if lower <= frame <= upper and abs(frame - original) <= tolerance]
        chosen = min(feasible, key=lambda frame: (abs(frame - original), frame)) if feasible else original
        snapped.append(chosen)
        shifts.append({'boundary': index, 'original_frame': original,
                       'snapped_frame': chosen, 'shift_frames': chosen - original})
    snapped.append(boundaries[-1])
    return snapped, shifts
