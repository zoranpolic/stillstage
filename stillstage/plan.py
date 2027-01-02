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
                    preset = row.get('preset', '').strip() or None   # empty: chosen from the picture at render
                    if preset is not None and preset not in PRESETS:
                        raise ValueError(f'unknown preset {preset!r}; choose from {sorted(PRESETS)}')
                    image = row['image'].strip()
                    image_path = (source.parent / image).resolve()
                    if not image or not image_path.is_file():
                        raise ValueError(f'image file does not exist: {image!r}')
                    if image_path == output or (output.exists() and output.samefile(image_path)):
                        raise ValueError('output must not replace an input image')
                    shot = {'name': name, 'kind': 'still', 'src': os.path.relpath(image_path, output.parent),
                            'frames': frames}
                    if preset is not None:
                        shot['preset'] = preset
                    spec['shots'].append(shot)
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


IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.webp'}


def plan_dir(directory, output_path, fps=24, *, seconds=4.0, total=None, overwrite=False, music=None,
             snap_frames=3):
    """Shot list from a folder of stills, in name order: each still gets `seconds`, or `total` seconds are
    split evenly (exact frames; earlier shots take the remainder). Camera moves are left to the picture.
    With music and no total, the WAV's length is split. Other files are ignored."""
    import csv as _csv
    import tempfile
    import wave
    folder = Path(directory).resolve()
    images = sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
                     and not p.name.startswith('.')), key=lambda p: p.name.casefold())
    if not images:
        heic = any(p.suffix.lower() in ('.heic', '.heif') for p in folder.iterdir())
        hint = '; HEIC photos are not read: export them as JPEG or PNG first' if heic else ''
        raise ValueError(f'no still images ({", ".join(sorted(IMAGE_SUFFIXES))}) in {folder}{hint}')
    from PIL import Image, UnidentifiedImageError
    unreadable = []
    for path in images:   # one clear line naming every unreadable file, instead of a traceback mid-render
        try:
            with Image.open(path) as image:
                image.verify()
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
            unreadable.append(path.name)
    if unreadable:
        raise ValueError(f'cannot read {len(unreadable)} image file(s) in {folder}: {", ".join(unreadable)}; '
                         'fix or remove them')
    if total is None and music is not None:
        with wave.open(str(music)) as w:
            total = w.getnframes() / w.getframerate()
    if total is not None:
        whole = int(round(float(total) * fps))
        if whole < len(images):
            raise ValueError('total is shorter than one frame per still')
        base, extra = divmod(whole, len(images))
        frames = [base + (1 if i < extra else 0) for i in range(len(images))]
    else:
        if not float(seconds) > 0:
            raise ValueError('seconds must be positive')
        frames = [max(1, int(round(float(seconds) * fps)))] * len(images)
    final = Path(output_path).resolve()
    if final.exists() and not overwrite:
        raise FileExistsError(f'output already exists: {final}; use --overwrite to replace it')
    with tempfile.TemporaryDirectory() as tmp:
        table = Path(tmp) / 'folder-plan.csv'
        with table.open('w', encoding='utf-8', newline='') as f:
            writer = _csv.writer(f)
            writer.writerow(['image', 'frames', 'name'])
            for path, n in zip(images, frames):
                writer.writerow([str(path), n, ''])
        staged = Path(tmp) / 'shots.json'   # written whole, then moved into place: never half a plan
        spec = plan_csv(table, staged, fps, music=music, snap_frames=snap_frames)
        if music is not None:   # the song is the soundtrack too
            spec['audio'] = os.path.relpath(Path(music).resolve(), final.parent)
        for shot in spec['shots']:
            shot['src'] = os.path.relpath((staged.parent / shot['src']).resolve(), final.parent)
        final.parent.mkdir(parents=True, exist_ok=True)
        fd, partial = tempfile.mkstemp(prefix='.shots-', suffix='.json', dir=final.parent)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as stream:
                json.dump(spec, stream, ensure_ascii=False, indent=2)
                stream.write('\n')
            os.replace(partial, final)   # same folder: the plan appears whole or not at all
        except BaseException:
            if os.path.exists(partial):
                os.unlink(partial)
            raise
    return spec
