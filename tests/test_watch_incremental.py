import json
from pathlib import Path

from stillstage import watch as watch_mod


def test_incremental_builder_reuses_one_work_dir_and_publishes_each_revision(tmp_path, monkeypatch):
    calls = []

    def fake_cut(spec, out, **kw):
        calls.append((out, kw))
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out)/'first-cut.mp4').write_bytes(f'movie {len(calls)}'.encode())
        (Path(out)/'review-first.jpg').write_bytes(b'sheet')
        report = {'out': str(Path(out)/'first-cut.mp4'), 'frames': 24,
                  'review_sheet': str(Path(out)/'review-first.jpg') if len(calls) == 1 else None, 'caption_sheet': None}
        (Path(out)/'report.json').write_text(json.dumps(report))
        return report

    monkeypatch.setattr('stillstage.cut.cut', fake_cut)
    build = watch_mod.incremental_builder(tmp_path/'preview'/'work')
    revisions = []
    for n in range(2):
        revision = tmp_path/'preview'/f'rev{n}'
        revision.mkdir(parents=True)
        result = build('shots.json', str(revision), backend='local', res=540)
        revisions.append((revision, result))
    assert [c[0] for c in calls] == [str(tmp_path/'preview'/'work')] * 2
    assert all(c[1]['changed'] is True and c[1]['draft'] is True for c in calls)
    for n, (revision, result) in enumerate(revisions):
        assert (revision/'first-cut.mp4').read_bytes() == f'movie {n + 1}'.encode()
        saved = json.loads((revision/'report.json').read_text())
        assert saved['out'] == str(revision/'first-cut.mp4') and saved['caption_sheet'] is None
        if n == 0:
            assert (revision/'review-first.jpg').is_file() and saved['review_sheet'] == str(revision/'review-first.jpg')
        else:   # the work dir still holds the old image, but this build did not report one
            assert not (revision/'review-first.jpg').exists() and saved['review_sheet'] is None
        assert result['out'] == str(revision/'first-cut.mp4')


def test_incremental_builder_profiles(tmp_path, monkeypatch):
    seen = []
    def fake(spec, out, **kw):
        seen.append(kw); Path(out).mkdir(parents=True, exist_ok=True); (Path(out)/'first-cut.mp4').write_bytes(b'm')
        return {}
    monkeypatch.setattr('stillstage.cut.cut', fake)
    build = watch_mod.incremental_builder(tmp_path/'work')
    (tmp_path/'r').mkdir()
    build('s.json', str(tmp_path/'r'), backend='local', res=360)
    build('s.json', str(tmp_path/'r'), backend='pkg.mod:factory', res=540)
    assert seen[0]['changed'] is True and seen[0]['draft'] is False
    assert seen[1]['changed'] is False and seen[1]['draft'] is False


def test_watch_defaults_to_the_incremental_builder(tmp_path, monkeypatch):
    made = []
    monkeypatch.setattr(watch_mod, 'incremental_builder', lambda work: made.append(work) or (lambda *a, **k: {}))
    spec = tmp_path/'shots.json'
    spec.write_text(json.dumps({'fps': 24, 'shots': []}))
    watch_mod.watch(spec, tmp_path/'out', sleep=lambda n: None, report=lambda m: None, max_polls=1)
    assert made == [(tmp_path/'out').resolve()/'work']


def test_published_revision_survives_in_place_rewrite_of_the_work_file(tmp_path):
    work = tmp_path/'work.mp4'; work.write_bytes(b'first build' * 1000)
    target = tmp_path/'rev.mp4'
    watch_mod._publish_copy(work, target)
    with open(work, 'r+b') as fh:      # ffmpeg -y rewrites its output in place
        fh.truncate(0); fh.write(b'second build')
    assert target.read_bytes() == b'first build' * 1000


def test_failed_clone_falls_back_to_a_plain_copy(tmp_path, monkeypatch):
    import subprocess
    work = tmp_path/'work.mp4'; work.write_bytes(b'movie')
    target = tmp_path/'rev.mp4'
    def failing(cmd, **kw):
        target.write_bytes(b'partial')
        return subprocess.CompletedProcess(cmd, 1)
    monkeypatch.setattr(subprocess, 'run', failing)
    monkeypatch.setattr('platform.system', lambda: 'Darwin')
    assert watch_mod._publish_copy(work, target) == 'copy'
    assert target.read_bytes() == b'movie'
