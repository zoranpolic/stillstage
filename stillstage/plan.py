"""Build a frame-exact still shot list from an explicit CSV plan."""
import csv
import json
import os
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
import re

from .presets import PRESETS


_COLUMNS = {'image', 'seconds', 'frames', 'caption', 'preset', 'name'}
_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]*\Z')
_SECONDS = re.compile(r'(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)\Z')


def _frames(row, fps):
    seconds, frames = row.get('seconds', '').strip(), row.get('frames', '').strip()
    if bool(seconds) == bool(frames):
        raise ValueError('provide exactly one of seconds or frames')
    if frames:
        if not re.fullmatch(r'[0-9]+', frames) or int(frames) < 1:
            raise ValueError('frames must be a positive whole number')
        return int(frames)
    if not _SECONDS.fullmatch(seconds):
        raise ValueError('seconds must be a positive decimal number')
    # Fraction preserves every Decimal digit, without context rounding or float drift.
    count = Fraction(Decimal(seconds)) * fps
    if count <= 0 or count.denominator != 1:
        raise ValueError('seconds must give a positive whole frame count at this fps')
    return count.numerator


def plan_csv(csv_path, output_path, fps=24, *, overwrite=False, music=None, snap_frames=3):
    """Validate a UTF-8 CSV, write a shot-list JSON, and return its spec.

    Image paths resolve against the CSV; emitted paths resolve against the JSON.
    Captions use half-open frame windows on the cumulative shot clock.
    """
    if isinstance(fps, bool) or not isinstance(fps, int) or fps < 1:
        raise ValueError('fps must be a positive integer')
    source, output = Path(csv_path).resolve(), Path(output_path).resolve()
    if music is not None:
        music_path = Path(music).resolve()
        if music_path == output or (output.exists() and music_path.exists() and output.samefile(music_path)):
            raise ValueError('output must not replace the input music WAV')
    elif snap_frames != 3:
        raise ValueError('snap_frames requires music')
    if source == output or (output.exists() and output.samefile(source)):
        raise ValueError('output must not replace the input CSV')
    if output.exists() and not overwrite:
        raise FileExistsError(f'output already exists: {output}; use --overwrite to replace it')
    spec = {'fps': fps, 'shots': [], 'captions': []}
    names, cursor = set(), 0
    with source.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, strict=True)
        columns = reader.fieldnames or []
        if (len(columns) != len(set(columns)) or set(columns) - _COLUMNS
                or 'image' not in columns or not {'seconds', 'frames'}.intersection(columns)):
            raise ValueError('CSV needs image and seconds or frames headers; optional: caption, preset, name; no duplicate or unknown headers')
        try:
            for index, row in enumerate(reader, 1):
                try:
                    if None in row or any(value is None for value in row.values()):
                        raise ValueError('row has a different number of fields than the header')
                    frames = _frames(row, fps)
                    name = row.get('name', '').strip() or f'S{index:03d}'
                    if not _NAME.fullmatch(name) or name.casefold() in names:
                        raise ValueError('name must be unique (case-insensitive), using letters, digits, underscores or hyphens')
                    names.add(name.casefold())
                    preset = row.get('preset', '').strip() or 'push'
                    if preset not in PRESETS:
                        raise ValueError(f'unknown preset {preset!r}; choose from {sorted(PRESETS)}')
                    image = row['image'].strip()
                    image_path = (source.parent / image).resolve()
                    if not image or not image_path.is_file():
                        raise ValueError(f'image file does not exist: {image!r}')
                    if image_path == output or (output.exists() and output.samefile(image_path)):
                        raise ValueError('output must not replace an input image')
                    spec['shots'].append({'name': name, 'kind': 'still',
                                          'src': os.path.relpath(image_path, output.parent),
                                          'frames': frames, 'preset': preset})
                    caption = row.get('caption', '')
                    if caption.strip():
                        spec['captions'].append({'text': caption, 'start': cursor, 'end': cursor + frames})
                    cursor += frames
                except ValueError as exc:
                    raise ValueError(f'CSV row {index} (line {reader.line_num}): {exc}') from exc
        except csv.Error as exc:
            raise ValueError(f'invalid CSV near line {reader.line_num}: {exc}') from exc
    if not spec['shots']:
        raise ValueError('CSV must contain at least one shot')
    if music is not None:
        from .music_timing import detect_onset_frames, snap_boundaries
        boundaries = [0]
        for shot in spec['shots']:
            boundaries.append(boundaries[-1] + shot['frames'])
        onsets = detect_onset_frames(music_path, fps, required_frames=cursor)
        snapped, shifts = snap_boundaries(boundaries, onsets, snap_frames)
        mapping = dict(zip(boundaries, snapped))
        for index, shot in enumerate(spec['shots']):
            shot['frames'] = snapped[index + 1] - snapped[index]
        for caption in spec['captions']:
            caption['start'], caption['end'] = mapping[caption['start']], mapping[caption['end']]
        spec['music_timing'] = {'method': 'frame_energy_rise', 'onset_frames': onsets,
                                'snap_frames': snap_frames, 'boundary_shifts': shifts}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w' if overwrite else 'x', encoding='utf-8', newline='\n') as stream:
        json.dump(spec, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    return spec
