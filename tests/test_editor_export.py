"""Neutral clip fixtures only; no film or music material."""
import json
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

from stillstage import editor_export as export
from stillstage.cli import main

_REAL_OTIO_DOCUMENT = export._otio_document


@pytest.fixture
def setup(tmp_path, monkeypatch):
    paths = []
    for i in range(3):
        path = tmp_path / f'clip {i}.mp4'
        path.write_bytes(b'neutral probe placeholder')
        paths.append(path)
    monkeypatch.setattr(export, '_probe', lambda p: (25, Fraction(25)))
    monkeypatch.setattr(export, '_otio_document', lambda timeline: None)
    spec = {'fps': 25, 'shots': [{'name': f'S{i}', 'frames': 25} for i in range(3)],
            'captions': [{'text': 'First\nline', 'start': 0, 'end': 25},
                         {'text': 'Second', 'start': 25, 'end': 75}]}
    return spec, paths, tmp_path / 'out'


@pytest.mark.parametrize('fps', [24, 25])
def test_frame_exact_timeline_edl_srt(setup, monkeypatch, fps):
    spec, paths, output = setup
    spec['fps'] = fps
    for shot in spec['shots']:
        shot['frames'] = fps
    spec['captions'] = [{'text': 'First', 'start': 0, 'end': fps},
                        {'text': 'Second', 'start': fps, 'end': 3 * fps}]
    monkeypatch.setattr(export, '_probe', lambda p: (fps, Fraction(fps)))
    report = export.export_editor(spec, paths, output)
    assert report['frames'] == 3 * fps
    timeline = json.loads((output / 'timeline.json').read_text())
    assert [c['record_start'] for c in timeline['clips']] == [0, fps, 2 * fps]
    assert [c['record_end'] for c in timeline['clips']] == [fps, 2 * fps, 3 * fps]
    assert timeline['clips'][0]['url'] == paths[0].as_uri()
    assert not (output / 'timeline.otio').exists()
    edl = (output / 'timeline.edl').read_text()
    assert 'NON-DROP FRAME' in edl
    assert '003  R0000003 V     C        00:00:00:00 00:00:01:00 00:00:02:00 00:00:03:00' in edl
    srt = (output / 'captions.srt').read_text()
    assert '00:00:00,000 --> 00:00:01,000' in srt
    assert '00:00:01,000 --> 00:00:03,000' in srt


def test_subframe_srt_rounding():
    assert export._srt_time(1, 24) == '00:00:00,042'
    assert export._srt_time(2, 24) == '00:00:00,083'
    assert export._srt_time(1, 25) == '00:00:00,040'


def test_title_requires_explicit_clip(setup):
    spec, paths, output = setup
    spec['title'] = {'frames': 25}
    with pytest.raises(ValueError, match='explicit'):
        export.export_editor(spec, paths, output)
    report = export.export_editor(spec, [paths[0]] + paths, output)
    assert report['frames'] == 100
    assert json.loads((output / 'timeline.json').read_text())['clips'][0]['name'] == 'Title'


@pytest.mark.parametrize('mutation', ['missing', 'count', 'fps', 'transition', 'caption', 'floatfps', 'name'])
def test_rejects_invalid_before_creating_output(setup, monkeypatch, mutation):
    spec, paths, output = setup
    if mutation == 'missing': paths[0].unlink()
    if mutation == 'count': monkeypatch.setattr(export, '_probe', lambda p: (24, Fraction(25)))
    if mutation == 'fps': monkeypatch.setattr(export, '_probe', lambda p: (25, Fraction(24000, 1001)))
    if mutation == 'transition': spec['shots'][0]['transition'] = {'type': 'dissolve', 'frames': 8}
    if mutation == 'caption': spec['captions'][0]['end'] = 1000
    if mutation == 'floatfps': spec['fps'] = 23.976
    if mutation == 'name': spec['shots'][0]['name'] = 'bad\ncomment'
    with pytest.raises(ValueError):
        export.export_editor(spec, paths, output)
    assert not output.exists()


def test_refuses_existing_output(setup):
    spec, paths, output = setup
    output.mkdir()
    (output / 'keep').write_text('keep')
    with pytest.raises(FileExistsError): export.export_editor(spec, paths, output)
    assert (output / 'keep').read_text() == 'keep'


def test_cli_explicit_relative_manifest(setup, capsys):
    spec, paths, output = setup
    source = output.parent / 'shots.json'
    source.write_text(json.dumps(spec))
    manifest = output.parent / 'clips.json'
    manifest.write_text(json.dumps([p.name for p in paths]))
    assert main(['export', str(source), str(manifest), str(output)]) == 0
    assert json.loads(capsys.readouterr().out)['timeline'] == 'timeline.json'


def test_missing_optional_otio_uses_json(monkeypatch):
    monkeypatch.setitem(sys.modules, 'opentimelineio', None)
    # Use original implementation rather than the setup fixture's test stub.
    assert export._otio_document({'fps': 25, 'clips': []}) is None


def test_real_neutral_clip_probe_and_export(tmp_path, monkeypatch):
    import shutil
    import subprocess
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        pytest.skip('ffmpeg and ffprobe required for actual neutral clip smoke')
    path = tmp_path / 'neutral.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=c=blue:s=64x64:r=24',
                    '-frames:v', '24', '-an', '-c:v', 'libx264', str(path)], check=True)
    assert export._probe(path) == (24, Fraction(24))
    monkeypatch.setattr(export, '_otio_document', lambda timeline: None)
    report = export.export_editor({'fps': 24, 'shots': [{'name': 'Neutral', 'frames': 24}]}, [path], tmp_path / 'out')
    assert report['frames'] == 24


def test_optional_otio_uses_rational_frame_ranges(setup, monkeypatch):
    # Exercise adapter construction without installing the optional dependency.
    spec, paths, output = setup
    records = []
    class Timeline:
        def __init__(self, **kw): self.tracks = []
    class Track(list):
        def __init__(self, **kw): super().__init__()
    def clip(**kw):
        records.append(kw)
        return kw
    fake = SimpleNamespace(
        schema=SimpleNamespace(Timeline=Timeline, Track=Track, TrackKind=SimpleNamespace(Video='Video'),
                               Clip=clip, ExternalReference=lambda **kw: kw),
        opentime=SimpleNamespace(RationalTime=lambda value, rate: (value, rate),
                                 TimeRange=lambda start, duration: (start, duration)),
        adapters=SimpleNamespace(write_to_string=lambda obj, **kw: '{"OTIO_SCHEMA":"Timeline.1"}'))
    monkeypatch.setitem(sys.modules, 'opentimelineio', fake)
    monkeypatch.setattr(export, '_otio_document', _REAL_OTIO_DOCUMENT)
    report = export.export_editor(spec, paths, output)
    assert report['timeline'] == 'timeline.otio'
    assert not (output / 'timeline.json').exists()
    assert len(records) == 3
    assert all(c['source_range'] == ((0, 25), (25, 25)) for c in records)
    assert records[0]['media_reference']['target_url'] == paths[0].as_uri()


def test_edl_relink_name_is_media_basename_not_logical_shot(setup):
    spec, paths, output = setup
    spec['shots'][0]['name'] = 'LogicalOpening'
    export.export_editor(spec, paths, output)
    edl = (output / 'timeline.edl').read_text()
    assert '* FROM CLIP NAME: clip 0.mp4\n' in edl
    assert '* COMMENT: SHOT NAME: LogicalOpening\n' in edl
    assert '* FROM CLIP NAME: LogicalOpening' not in edl


@pytest.mark.parametrize('control', ['\n', '\r', '\t', '\x01', '\x7f'])
def test_rejects_control_characters_in_media_basename(setup, control):
    spec, paths, output = setup
    path = paths[0].parent / f'bad{control}name.mp4'
    path.write_bytes(b'neutral probe placeholder')
    paths[0] = path
    with pytest.raises(ValueError, match='basename'):
        export.export_editor(spec, paths, output)
    assert not output.exists()
