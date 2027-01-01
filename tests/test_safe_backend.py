import json
import os

import pytest
from pathlib import Path
from PIL import Image
from stillstage import backends


def setup_backend(tmp_path, monkeypatch, stats):
    src = tmp_path / 'source.png'
    Image.new('RGB', (160, 90), (30, 80, 120)).save(src)
    calls = []
    monkeypatch.setattr(backends.prep, '_session', lambda *_: object())
    def prepare(source, directory, *args, **kw):
        d = Path(directory); d.mkdir(parents=True)
        Image.open(source).save(d / 'plate.png')
        Image.new('RGBA', (160, 90)).save(d / 'actor.png')
        scene = {'W': 160, 'H': 90, 'actors': [{'png': str(d/'actor.png'), 'bbox': [40, 5, 30, 80],
                 'base': [55, 85], 'area': 2400, 'prop': False}], 'alpha_stats': stats}
        (d / 'scene.json').write_text(json.dumps(scene))
    monkeypatch.setattr(backends.prep, 'prepare', prepare)
    def render(directory, frames, output, *args):
        scene = json.loads((Path(directory)/'scene.json').read_text())
        calls.append((frames, len(scene['actors'])))
        Path(output).write_bytes(f'video-{frames}-{len(scene["actors"])}'.encode())
    monkeypatch.setattr(backends.motion, 'render_shot', render)
    return src, calls


def low_stats():
    return {'available': True, 'foreground_pixels': 100, 'semi_fraction': 0, 'dropped_mass_fraction': 0}


def test_shared_source_safe_staging_is_race_free(tmp_path, monkeypatch):
    src, calls = setup_backend(tmp_path, monkeypatch, low_stats())
    be = backends.LocalBackend(workers=2)
    shots = [{'name': n, 'src': str(src), 'frames': 24, 'safe': True} for n in ['one', 'two']]
    result = be.render_stills(shots, str(tmp_path/'out'))
    assert len(result) == 2 and calls == [(24, 0), (24, 0)]
    assert all(r['actual_mode'] == 'camera_only_original' for r in be.risk_report())
    assert all(be.contexts[i]['framing_actors'] for i in [0,1])


def test_cache_binds_frames_and_camera_plan(tmp_path, monkeypatch):
    src, calls = setup_backend(tmp_path, monkeypatch, low_stats())
    be = backends.LocalBackend(workers=1)
    shot = {'name': 'one', 'src': str(src), 'frames': 24}
    be.render_stills([shot], str(tmp_path/'out'))
    be.render_stills([shot], str(tmp_path/'out'))
    assert len(calls) == 1
    be.render_stills([dict(shot, frames=48)], str(tmp_path/'out'))
    assert calls[-1] == (48,1) and len(calls) == 2


def test_unknown_stats_fallback_can_be_explicitly_disabled(tmp_path, monkeypatch):
    src, calls = setup_backend(tmp_path, monkeypatch, None)
    be = backends.LocalBackend(workers=1)
    be.render_stills([{'name':'auto','src':str(src),'frames':24},
                      {'name':'disabled','src':str(src),'frames':24,'safe':False}],str(tmp_path/'out'))
    assert calls == [(24,0),(24,1)]
    assert all(r['unknown'] for r in be.risk_report())


def test_smear_fallback_forces_original_once(tmp_path, monkeypatch):
    src, calls = setup_backend(tmp_path, monkeypatch, low_stats())
    be = backends.LocalBackend(workers=1)
    shots = [{'name':'one','src':str(src),'frames':24}]
    be.render_stills(shots,str(tmp_path/'out'))
    be.rerender_safe(0,shots,str(tmp_path/'out'),24,1080)
    assert calls == [(24,1),(24,0)]
    assert 'smear_detected' in be.risk_report()[0]['reasons']


@pytest.mark.parametrize('changed', ['plate.png', 'actor.png'])
def test_input_changed_during_render_publishes_no_cache_receipt(tmp_path, monkeypatch, changed):
    src, calls = setup_backend(tmp_path, monkeypatch, low_stats())
    def render(directory, frames, output, *args, **kw):
        Path(output).write_bytes(b'video')
        target = Path(directory) / changed                      # an input edited while the shot renders
        Image.new('RGBA', (160, 90), (9, 9, 9, 255)).save(target)
    monkeypatch.setattr(backends.motion, 'render_shot', render)
    be = backends.LocalBackend(workers=1)
    with pytest.raises(RuntimeError, match='render inputs changed during rendering'):
        be.render_stills([{'name': 'one', 'src': str(src), 'frames': 24}], str(tmp_path / 'out'))
    assert not list((tmp_path / 'out').rglob('*.cache.json'))


def test_each_pre_render_input_is_read_once_per_shot(tmp_path, monkeypatch):
    src, calls = setup_backend(tmp_path, monkeypatch, low_stats())
    seen = []
    real = backends.sha16
    monkeypatch.setattr(backends, 'sha16', lambda p: seen.append(os.path.basename(p)) or real(p))
    be = backends.LocalBackend(workers=1)
    be.render_stills([{'name': 'one', 'src': str(src), 'frames': 24}], str(tmp_path / 'out'))
    # folder gate key, shared gate key, one shared read for both cache stamps, then the post-render check
    assert seen.count('plate.png') == 4 and seen.count('actor.png') == 4


def test_input_changed_after_gate_key_is_not_a_cache_hit(tmp_path, monkeypatch):
    src, calls = setup_backend(tmp_path, monkeypatch, low_stats())
    be = backends.LocalBackend(workers=1)
    shot = {'name': 'one', 'src': str(src), 'frames': 24}
    be.render_stills([shot], str(tmp_path / 'out'))
    assert len(calls) == 1
    real = backends.LocalBackend._gate_key
    def gate_key_then_edit(self, probe, scene, directory, shot, smear):
        key = real(self, probe, scene, directory, shot, smear)
        Image.new('RGBA', (160, 90), (9, 9, 9, 255)).save(scene['actors'][0]['png'])   # edited after the gate read
        return key
    monkeypatch.setattr(backends.LocalBackend, '_gate_key', gate_key_then_edit)
    be.render_stills([shot], str(tmp_path / 'out'))
    assert len(calls) == 2      # the cache stamps read the edited actor, so the old clip is not reused
