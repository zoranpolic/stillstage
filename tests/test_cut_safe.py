"""Cut orchestration regressions using neutral plans; no media processes run."""
import importlib
import json

import pytest

cut_module = importlib.import_module('stillstage.cut')


def _plan(frames):
    return {'W': 1600, 'H': 900,
            'camera': [(800, 450, 1)] * frames,
            'framing_actors': [{'bbox': [600, 400, 200, 400],
                                'base': [700, 800], 'prop': False,
                                'heads': [[600, 400, 200, 100]]}],
            'framing_motion': [[(0, 1, 1, 0)] * frames]}


class FakeBackend:
    def __init__(self):
        self.contexts, self.risks, self.retries = {}, {}, []
        self.rendered = []

    def render_stills(self, shots, out, fps, res):
        self.rendered = list(shots)
        self.contexts = {i: _plan(s['frames']) for i, s in enumerate(shots)}
        self.risks = {i: {'shot': s['name'], 'fallback': s.get('safe') is True,
                          'actual_mode': 'camera_only_original' if s.get('safe') is True else 'cutout_motion'}
                      for i, s in enumerate(shots)}
        return [f'clip-{i}.mp4' for i in range(len(shots))]

    def rerender_safe(self, i, shots, out, fps, res):
        self.retries.append(i)
        self.risks[i].update(fallback=True, actual_mode='camera_only_original')
        return f'safe-{i}.mp4'

    def risk_report(self):
        return [self.risks[i] for i in sorted(self.risks)]


class UnknownBackend:
    def render_stills(self, shots, out, fps, res):
        return [f'custom-{i}.mp4' for i in range(len(shots))]


@pytest.fixture
def harness(tmp_path, monkeypatch):
    from stillstage import review
    monkeypatch.setattr(review, 'review_sheet', lambda *a: None)
    monkeypatch.setattr(review, 'caption_sheet', lambda *a: None)
    # This fixture never creates a real final movie; shared decoding has dedicated orchestration tests.
    monkeypatch.setattr(__import__('stillstage.shared_review', fromlist=['eligible_captions']), 'eligible_captions', lambda *a: (False, 'synthetic_output_fixture'))
    source = tmp_path / 'source.png'
    source.write_bytes(b'fixture source: never decoded')
    finished, scans, clocks, joined = [], [], [], []
    backend = FakeBackend()
    monkeypatch.setattr(cut_module.backends, 'load', lambda *a, **kw: backend)

    def scan(shots, paths, out):
        scans.append(list(paths))
        rows = [{'shot': s['name'], 'smear_pct': 1.0, 'flag': True}
                for s, p in zip(shots, paths) if p]
        return {'threshold_pct': .6, 'flagged': [r['shot'] for r in rows], 'shots': rows}

    def finish(raw, out, total, captions, *a, **kw):
        finished.append({'raw': raw, 'total': total, 'captions': captions})
        return out

    def join(parts, out, *a, **kw):
        joined.append(list(parts))
        return out

    def finish_command(video_input, out, total, captions, *a, **kw):   # normal cuts are single-encode
        finished.append({'raw': None, 'total': total, 'captions': captions})
        return ['ffmpeg']

    def clock(path, expected):
        clocks.append(expected)
        return {'clock_ok': True}

    monkeypatch.setattr(cut_module.qa, 'smearscan', scan)
    monkeypatch.setattr(cut_module.qa, 'clock', clock)
    monkeypatch.setattr(cut_module.qa, 'dark_edge_frames', lambda *a: {'dark_edge_ok': True})
    monkeypatch.setattr(cut_module.assemble, 'join_exact', join)
    monkeypatch.setattr(cut_module.assemble, 'finish', finish)
    monkeypatch.setattr(cut_module.assemble, 'finish_command', finish_command)
    monkeypatch.setattr(cut_module.assemble, 'title_card', lambda *a: 'title.mp4')

    def run(shots=None, captions=None, **options):
        spec = {'fps': 24, 'shots': shots or [{'name': 'scene', 'frames': 4}],
                'captions': captions if captions is not None else
                            [{'text': 'A caption', 'start': 0, 'end': 4}]}
        for shot in spec['shots']:
            shot.update(kind='still', src=str(source))
        spec['expected_frames'] = sum(s['frames'] for s in spec['shots'])
        path = tmp_path / 'shots.json'
        path.write_text(json.dumps(spec))
        out = tmp_path / 'output'
        report = cut_module.cut(str(path), str(out), res=900, **options)
        assert json.loads((out / 'report.json').read_text()) == report
        return report

    return {'run': run, 'backend': backend, 'finished': finished, 'scans': scans,
            'clocks': clocks, 'joined': joined}


def test_post_smear_fallback_is_bounded_even_if_recheck_stays_flagged(harness):
    report = harness['run']()
    assert harness['backend'].retries == [0]
    assert harness['scans'] == [['clip-0.mp4'], ['safe-0.mp4']]
    assert harness['joined'] == [['safe-0.mp4']]
    assert report['safe_smear_retries'] == ['scene']
    assert report['smear_flagged'] == ['scene']
    assert report['smear_before_safe']['flagged'] == ['scene']
    assert report['safe_backend_supported'] is True
    assert report['shot_risk'][0]['actual_mode'] == 'camera_only_original'
    assert report['caption_layout'][0]['status'] == 'clear'
    assert report['caption_layout'][0]['checked_frames'] == 4
    assert harness['finished'][0]['captions'][0]['caption_pos'] in ('top', 'bottom')


def test_only_eligible_stills_retry_and_recheck_preserves_other_rows(harness):
    report = harness['run'](shots=[{'name': 'auto', 'frames': 4},
                                    {'name': 'disabled', 'frames': 4, 'safe': False},
                                    {'name': 'already_safe', 'frames': 4, 'safe': True}])
    assert harness['backend'].retries == [0]
    assert harness['scans'][1] == ['safe-0.mp4', None, None]
    assert report['smear_flagged'] == ['auto', 'disabled', 'already_safe']
    assert report['safe_smear_retries'] == ['auto']


def test_limit_trims_caption_window_before_layout_and_finish(harness):
    report = harness['run'](shots=[{'name': 'first', 'frames': 4},
                                    {'name': 'later', 'frames': 4}],
                            captions=[{'text': 'Spanning caption', 'start': 2, 'end': 8},
                                      {'text': 'Invisible caption', 'start': 4, 'end': 8}],
                            limit=1, smear=False)
    assert len(harness['backend'].rendered) == 1
    assert harness['finished'][0]['total'] == 4
    assert harness['finished'][0]['captions'] == [
        {'text': 'Spanning caption', 'start': 2, 'end': 4, 'caption_pos': 'bottom'}]
    assert len(report['caption_layout']) == 1
    assert report['caption_layout'][0]['unknown_frames'] == 0
    assert report['caption_layout'][0]['checked_frames'] == 2
    assert harness['clocks'] == [4]
    assert not harness['scans']


def test_unknown_backend_reports_unsupported_and_unknown_layout(harness, monkeypatch):
    monkeypatch.setattr(cut_module.backends, 'load', lambda *a, **kw: UnknownBackend())
    report = harness['run'](backend='custom:backend')
    assert len(harness['scans']) == 1
    assert report['safe_backend_supported'] is False
    assert report['safe_smear_retries'] == []
    assert report['shot_risk'] == []
    assert report['smear_flagged'] == ['scene']
    assert report['caption_layout'][0]['status'] == 'unknown'
    assert report['caption_layout'][0]['checked_frames'] == 0
    assert report['caption_layout'][0]['unknown_frames'] == 4
