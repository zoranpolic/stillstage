import json
import sys

import pytest

from stillstage.cli import main
from stillstage.plan import plan_csv


@pytest.fixture
def plan_files(tmp_path):
    inputs = tmp_path / 'inputs'
    inputs.mkdir()
    (inputs / 'art,雪.png').write_bytes(b'public test placeholder')
    source = inputs / 'plan.csv'
    output_dir = tmp_path / 'output'
    output_dir.mkdir()
    return source, output_dir / 'shots.json'


def write_plan(source, rows, header='image,seconds,frames,caption,preset,name'):
    source.write_text(header + '\n' + rows, encoding='utf-8-sig')


def test_unicode_quoted_csv_paths_and_cumulative_captions(plan_files, tmp_path, monkeypatch):
    source, output = plan_files
    write_plan(source, '"art,雪.png",1.25,,"Hello, 世界\nAgain",panL,First\n'
                      '"art,雪.png",,7,,hold,\n'
                      '"art,雪.png",0.5,,Last,,\n')
    monkeypatch.chdir(tmp_path.parent)
    spec = plan_csv(source, output)
    assert spec == json.loads(output.read_text(encoding='utf-8'))
    assert [s['frames'] for s in spec['shots']] == [30, 7, 12]
    assert [s['name'] for s in spec['shots']] == ['First', 'S002', 'S003']
    assert all(s['src'] == '../inputs/art,雪.png' for s in spec['shots'])
    assert (output.parent / spec['shots'][0]['src']).resolve().is_file()
    assert spec['captions'] == [{'text': 'Hello, 世界\nAgain', 'start': 0, 'end': 30},
                                {'text': 'Last', 'start': 37, 'end': 49}]
    assert 'preset' not in spec['shots'][2]   # empty preset: chosen from the picture at render


@pytest.mark.parametrize('timing', ['0,', '-1,', 'NaN,', 'Infinity,', '1e2,', '0.1,',
                                   '1.0000000000000000000000000000000001,',
                                   ',0', ',-1', ',1.5', ',1e2', ',', '1,24'])
def test_invalid_timing_never_writes(plan_files, timing):
    source, output = plan_files
    write_plan(source, f'"art,雪.png",{timing},,,\n')
    with pytest.raises(ValueError, match='CSV row 1'):
        plan_csv(source, output)
    assert not output.exists()


@pytest.mark.parametrize('fps', [0, -1, 1.5, True, '24'])
def test_invalid_fps(plan_files, fps):
    with pytest.raises(ValueError, match='fps'):
        plan_csv(*plan_files, fps=fps)


@pytest.mark.parametrize('rows,match', [
    ('"art,雪.png",1,,,,../unsafe\n', 'name'),
    ('"art,雪.png",1,,,,A\n"art,雪.png",1,,,,a\n', 'unique'),
    ('"art,雪.png",1,,,spin,\n', 'preset'),
    ('missing.png,1,,,,\n', 'image file'),
    ('.,1,,,,\n', 'image file'),
    ('"art,雪.png",1,,,,,extra\n', 'fields'),
    ('"art,雪.png",1\n', 'fields'),
])
def test_bad_rows_preserve_existing_output(plan_files, rows, match):
    source, output = plan_files
    write_plan(source, rows)
    output.write_text('keep')
    with pytest.raises(ValueError, match=match):
        plan_csv(source, output, overwrite=True)
    assert output.read_text() == 'keep'


@pytest.mark.parametrize('header', ['image', 'image,seconds,seconds', 'image,frames,typo', 'seconds'])
def test_bad_headers(plan_files, header):
    source, output = plan_files
    write_plan(source, '', header)
    with pytest.raises(ValueError, match='headers'):
        plan_csv(source, output)
    assert not output.exists()


def test_empty_plan(plan_files):
    source, output = plan_files
    write_plan(source, '')
    with pytest.raises(ValueError, match='at least one'):
        plan_csv(source, output)


def test_refuses_overwrite_and_supports_explicit_overwrite(plan_files):
    source, output = plan_files
    write_plan(source, '"art,雪.png",24\n', 'image,frames')
    output.write_text('keep')
    with pytest.raises(FileExistsError):
        plan_csv(source, output)
    assert output.read_text() == 'keep'
    assert plan_csv(source, output, overwrite=True)['shots'][0]['frames'] == 24


def test_protects_source_and_image(plan_files):
    source, output = plan_files
    write_plan(source, '"art,雪.png",24\n', 'image,frames')
    with pytest.raises(ValueError, match='input CSV'):
        plan_csv(source, source, overwrite=True)
    with pytest.raises(ValueError, match='input image'):
        plan_csv(source, source.parent / 'art,雪.png', overwrite=True)


def test_cli_plan_does_not_import_render_stack(plan_files, capsys):
    source, output = plan_files
    write_plan(source, '"art,雪.png",0.5\n', 'image,seconds')
    before = set(sys.modules)
    assert main(['plan', str(source), str(output), '--fps', '30']) == 0
    assert '1 shots, 15 frames' in capsys.readouterr().out
    assert not ({'stillstage.cut', 'stillstage.prep', 'rembg'} & (set(sys.modules) - before))
    with pytest.raises(SystemExit) as exc:
        main(['plan', str(source), str(output)])
    assert exc.value.code == 2
    assert main(['plan', str(source), str(output), '--overwrite']) == 0


@pytest.mark.parametrize('input_kind', ['csv', 'image'])
@pytest.mark.parametrize('overwrite', [False, True])
def test_protects_hardlinked_inputs(plan_files, input_kind, overwrite):
    source, output = plan_files
    write_plan(source, '"art,雪.png",24\n', 'image,frames')
    protected = source if input_kind == 'csv' else source.parent / 'art,雪.png'
    original = protected.read_bytes()
    output.hardlink_to(protected)
    error = ValueError if input_kind == 'csv' or overwrite else FileExistsError
    with pytest.raises(error):
        plan_csv(source, output, overwrite=overwrite)
    assert protected.read_bytes() == original
    assert output.read_bytes() == original


def test_creates_missing_output_directories_after_validation(plan_files, tmp_path):
    source, _ = plan_files
    output = tmp_path / 'new' / 'nested' / 'shots.json'
    write_plan(source, 'missing.png,24\n', 'image,frames')
    with pytest.raises(ValueError, match='image file'):
        plan_csv(source, output)
    assert not (tmp_path / 'new').exists()
    write_plan(source, '"art,雪.png",24\n', 'image,frames')
    spec = plan_csv(source, output)
    assert json.loads(output.read_text()) == spec
    assert (output.parent / spec['shots'][0]['src']).resolve().is_file()


def test_plan_from_folder_splits_total_exactly_in_name_order(tmp_path):
    from PIL import Image
    from stillstage.plan import plan_dir
    art = tmp_path / 'art'; art.mkdir()
    for n in ('b.png', 'A.jpg', 'c.webp'):
        Image.new('RGB', (64, 36)).save(art / n)
    (art / 'notes.txt').write_text('x')
    spec = plan_dir(art, tmp_path / 'out' / 'shots.json', 24, total=10)
    assert [s['src'] for s in spec['shots']] == ['../art/A.jpg', '../art/b.png', '../art/c.webp']
    assert [s['frames'] for s in spec['shots']] == [80, 80, 80]
    assert all('preset' not in s for s in spec['shots'])
    spec = plan_dir(art, tmp_path / 'out' / 's2.json', 24, seconds=2.5)
    assert [s['frames'] for s in spec['shots']] == [60, 60, 60]


def test_plan_from_folder_with_music_sets_soundtrack(tmp_path, monkeypatch):
    import wave
    from PIL import Image
    from stillstage import plan as plan_mod
    art = tmp_path / 'art'; art.mkdir()
    for n in ('a.png', 'b.png'):
        Image.new('RGB', (64, 36)).save(art / n)
    song = tmp_path / 'song.wav'
    with wave.open(str(song), 'w') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(8000); w.writeframes(b'\0\0' * 8000 * 3)
    monkeypatch.setattr('stillstage.music_timing.detect_onset_frames', lambda *a, **k: [])
    out = tmp_path / 'o' / 'shots.json'
    spec = plan_mod.plan_dir(art, out, 24, music=song)
    assert [s['frames'] for s in spec['shots']] == [36, 36]
    assert spec['audio'] == '../song.wav'
    assert json.loads(out.read_text())['audio'] == '../song.wav'


def test_quick_refuses_existing_plan_and_output_inside_stills(tmp_path):
    from PIL import Image
    from stillstage.cli import main
    art = tmp_path / 'art'; art.mkdir()
    Image.new('RGB', (64, 36)).save(art / 'a.png')
    assert main(['quick', str(art), str(art / 'out')]) == 2
    out = tmp_path / 'out'; out.mkdir()
    (out / 'shots.json').write_text('{"edited": true}')
    assert main(['quick', str(art), str(out)]) == 2
    assert (out / 'shots.json').read_text() == '{"edited": true}'
