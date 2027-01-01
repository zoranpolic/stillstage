"""Export explicit rendered clips for editors without rendering or editing media."""
import json
import subprocess
from fractions import Fraction
from pathlib import Path


def _integer(value, label, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f'{label} must be an integer >= {minimum}')
    return value


def _probe(path):
    try:
        result = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                             '-count_frames', '-show_entries',
                             'stream=avg_frame_rate,nb_read_frames', '-of', 'json', str(path)],
                                check=True, capture_output=True, text=True, timeout=120)
    except (subprocess.SubprocessError, OSError) as exc:
        raise ValueError(f'cannot probe rendered clip: {path}') from exc
    try:
        stream = json.loads(result.stdout)['streams'][0]
        return int(stream['nb_read_frames']), Fraction(stream['avg_frame_rate'])
    except (KeyError, IndexError, ValueError, ZeroDivisionError, TypeError) as exc:
        raise ValueError('clip needs a readable video frame count and frame rate') from exc


def _tc(frame, fps):
    seconds, frames = divmod(frame, fps)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f'{hours:02}:{minutes:02}:{seconds:02}:{frames:02}'


def _srt_time(frame, fps):
    # Round exact rational frame boundaries to nearest millisecond, ties upward.
    millis = (frame * 1000 * 2 + fps) // (2 * fps)
    seconds, millis = divmod(millis, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f'{hours:02}:{minutes:02}:{seconds:02},{millis:03}'


def _otio_document(timeline):
    try:
        import opentimelineio as otio
    except ImportError:
        return None
    result = otio.schema.Timeline(name='stillstage first cut')
    track = otio.schema.Track(name='Video', kind=otio.schema.TrackKind.Video)
    result.tracks.append(track)
    fps = timeline['fps']
    for item in timeline['clips']:
        source = otio.opentime.TimeRange(otio.opentime.RationalTime(0, fps),
                                        otio.opentime.RationalTime(item['frames'], fps))
        track.append(otio.schema.Clip(name=item['name'],
                     media_reference=otio.schema.ExternalReference(target_url=item['url'], available_range=source),
                     source_range=source))
    return otio.adapters.write_to_string(result, adapter_name='otio_json')


def export_editor(spec, clip_paths, output_dir):
    """Export a new directory; explicit clip order includes a title clip if any.

    Only integer 24/25 fps straight-cut timelines are supported. Actual clip
    frame counts and rates must match exactly; no trims or missing paths guessed.
    Export is video-only: separate score and captions are not burned into clips.
    """
    if not isinstance(spec, dict):
        raise ValueError('shot list must be an object')
    fps = _integer(spec.get('fps', 24), 'fps')
    if fps not in (24, 25):
        raise ValueError('editor export supports integer 24 or 25 fps NDF only')
    shots = spec.get('shots')
    if not isinstance(shots, list) or not shots:
        raise ValueError('export needs a nonempty shots list')
    entries = []
    title = spec.get('title')
    if title:
        if not isinstance(title, dict):
            raise ValueError('title must be an object')
        entries.append(('Title', _integer(title.get('frames'), 'title frames')))
    for shot in shots:
        if not isinstance(shot, dict):
            raise ValueError('each shot must be an object')
        transition = shot.get('transition')
        if transition not in (None, 'cut') and transition != {'type': 'cut'}:
            raise ValueError('export requires straight cuts; incoming transitions are not baked into per-shot clips')
        name = shot.get('name')
        if not isinstance(name, str) or not name.strip() or any(ord(c) < 32 or ord(c) > 126 for c in name):
            raise ValueError('shot names must be nonempty printable ASCII for EDL comments')
        entries.append((name, _integer(shot.get('frames'), 'shot frames')))
    if len(entries) > 999:
        raise ValueError('CMX3600 export supports at most 999 events')
    if not isinstance(clip_paths, list) or len(clip_paths) != len(entries):
        raise ValueError('provide one explicit rendered clip per shot, plus title clip first if present')
    clips, cursor = [], 0
    for (name, frames), supplied in zip(entries, clip_paths):
        path = Path(supplied).resolve()
        if any(ord(c) < 32 or ord(c) == 127 for c in path.name):
            raise ValueError('rendered clip basename must not contain control characters')
        if not path.is_file():
            raise ValueError(f'rendered clip is missing: {path}')
        actual_frames, actual_fps = _probe(path)
        if actual_frames != frames or actual_fps != fps:
            raise ValueError(f'rendered clip frame count/fps does not match shot {name}')
        clips.append({'name': name, 'media_basename': path.name, 'url': path.as_uri(), 'frames': frames,
                      'record_start': cursor, 'record_end': cursor + frames})
        cursor += frames
    if cursor >= fps * 86400:
        raise ValueError('CMX3600 timeline must be shorter than 24 hours')
    captions = spec.get('captions', [])
    if not isinstance(captions, list) or not all(isinstance(c, dict) for c in captions):
        raise ValueError('captions must be a list of objects')
    srt = []
    previous = 0
    for index, caption in enumerate(captions, 1):
        start = _integer(caption.get('start'), 'caption start', 0)
        end = _integer(caption.get('end'), 'caption end')
        text = caption.get('text')
        if end <= start or end > cursor or start < previous:
            raise ValueError('caption windows must be ordered, positive and within the timeline')
        if not isinstance(text, str) or not text.strip() or '\x00' in text:
            raise ValueError('captions need nonempty text without NUL')
        # Preserve readable multiline text without blank lines splitting SRT cues.
        text = '\n'.join(line for line in text.replace('\r\n', '\n').replace('\r', '\n').split('\n') if line.strip())
        srt.append(f'{index}\n{_srt_time(start, fps)} --> {_srt_time(end, fps)}\n{text}\n')
        previous = start
    timeline = {'format': 'stillstage-editor-timeline-v1', 'fps': fps, 'frames': cursor,
                'clips': clips, 'limitations': ['video only; attach score separately',
                                               'captions provided as separate SRT', 'straight cuts only']}
    edl = ['TITLE: STILLSTAGE FIRST CUT', 'FCM: NON-DROP FRAME', '']
    for index, item in enumerate(clips, 1):
        # Stable eight-character reels; original clip URL travels in a comment.
        reel = f'R{index:07d}'
        edl.extend([f'{index:03d}  {reel} V     C        {_tc(0, fps)} {_tc(item["frames"], fps)} {_tc(item["record_start"], fps)} {_tc(item["record_end"], fps)}',
                    f'* FROM CLIP NAME: {item["media_basename"]}',
                    f'* COMMENT: SHOT NAME: {item["name"]}', f'* SOURCE FILE: {item["url"]}', ''])
    otio = _otio_document(timeline)
    target = Path(output_dir)
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    target.mkdir(parents=True)
    (target / 'timeline.edl').write_text('\n'.join(edl) + '\n', encoding='utf-8')
    (target / 'captions.srt').write_text('\n'.join(srt), encoding='utf-8')
    filename = 'timeline.otio' if otio is not None else 'timeline.json'
    (target / filename).write_text(otio if otio is not None else json.dumps(timeline, indent=2) + '\n', encoding='utf-8')
    return {'timeline': filename, 'edl': 'timeline.edl', 'captions': 'captions.srt',
            'frames': cursor, 'fps': fps, 'limitations': timeline['limitations']}
