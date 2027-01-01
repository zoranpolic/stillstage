import shutil
import json
from pathlib import Path
import pytest
from stillstage import assemble, cut, backends
from test_safe_backend import setup_backend, low_stats


def test_gutter_uses_tallest_cue_and_keeps_picture_and_ink_disjoint():
    captions = [{'text': 'Short'}, {'text': 'A longer caption with several readable lines ' * 4}]
    g = assemble.gutter_geometry(captions)
    x, y, right, bottom = g['picture']
    assert 0 <= x < right <= 1920 and 0 <= y < bottom < g['band'][1]
    assert (right-x)*9 == (bottom-y)*16
    assert g['scale'] < 1
    for c, ink in zip(captions, g['ink_bounds']):
        panel = assemble.caption_geometry(c['text'], position='bottom')['panel']
        assert bottom < panel[1] <= ink[1] < ink[3] <= panel[3] < 1080
        assert 0 <= ink[0] < ink[2] < 1920
    assert g['band'][1] == min(assemble.caption_geometry(c['text'], position='bottom')['panel'][1] for c in captions)


def test_finish_default_argv_unchanged_and_gutter_keeps_clocks(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr(assemble.subprocess, 'run', lambda cmd, **kw: commands.append(cmd))
    monkeypatch.setattr(assemble, 'caption_png', lambda *args, **kwargs: args[1])
    cues = [{'text': 'Hello', 'start': 7, 'end': 19}]
    args = ('raw', 'out', 24, cues, str(tmp_path))
    assemble.finish(*args)
    assemble.finish(*args, caption_layout='overlay')
    assert commands[0] == commands[1]
    assemble.finish(*args, caption_layout='gutter')
    filt = commands[2][commands[2].index('-filter_complex')+1]
    assert 'scale=' in filt and 'pad=1920:1080:' in filt
    assert 'between(n,7,18)' in filt
    assert cues == [{'text': 'Hello', 'start': 7, 'end': 19}]
    assert '-r' not in commands[2]
    with pytest.raises(ValueError, match='caption_layout'):
        assemble.finish(*args, caption_layout='bogus')


def test_cut_gutter_plumbing_and_frame_count(tmp_path, monkeypatch):
    src, calls = setup_backend(tmp_path, monkeypatch, low_stats())
    monkeypatch.setattr(backends.motion, 'render_shot', lambda *a, **kw: Path(a[2]).write_bytes(b'v'))
    monkeypatch.setattr(backends.qa, 'show_through', lambda *a, **kw: {'through_pct':0., 'revealed_pct':0., 'frame':0})
    monkeypatch.setattr(cut.assemble, 'join_exact', lambda *a, **kw: a[1])
    observed=[]
    monkeypatch.setattr(cut.assemble, 'finish', lambda *a, **kw: (observed.append((a,kw)),a[1])[1])
    # drafts fuse join and finish: the finishing command gets the same arguments
    monkeypatch.setattr(cut.assemble, 'finish_command', lambda *a, **kw: (observed.append((a,kw)),['ffmpeg'])[1])
    monkeypatch.setattr(cut, 'layout_captions', lambda *a: pytest.fail('overlay layout called'))
    monkeypatch.setattr(cut.qa, 'clock', lambda *a: {'clock_ok':True,'encoded_frames':24})
    monkeypatch.setattr(cut.qa, 'dark_edge_frames', lambda *a: {})
    monkeypatch.setattr(__import__('stillstage.review', fromlist=['review_sheet']), 'review_sheet', lambda *a: None)
    monkeypatch.setattr(__import__('stillstage.review', fromlist=['caption_sheet']), 'caption_sheet', lambda *a: None)
    # This fixture never creates a real final movie; shared decoding has dedicated orchestration tests.
    monkeypatch.setattr(__import__('stillstage.shared_review', fromlist=['eligible_captions']), 'eligible_captions', lambda *a: (False, 'synthetic_output_fixture'))
    spec={'caption_layout':'gutter', 'shots':[{'name':'x','src':str(src),'frames':24}],
          'captions':[{'text':'The entire picture stays visible','start':2,'end':22}]}
    path=tmp_path/'shots.json';path.write_text(json.dumps(spec))
    report=cut.cut(str(path),str(tmp_path/'out'),draft=True,workers=1)
    assert report['frames']==24 and report['caption_layout']['layout']=='gutter'
    args,kw=observed[0]
    assert args[2]==24 and args[3][0]['start']==2 and args[3][0]['end']==22
    assert kw['caption_layout']=='gutter'
    spec['caption_layout']='wrong'
    spec['shots'][0]['kind']='still'
    with pytest.raises(ValueError, match='caption_layout'):
        cut.validate(spec)


def test_gutter_rejects_unreadably_dense_cue():
    with pytest.raises(ValueError, match='readable'):
        assemble.gutter_geometry([{'text': 'A long sentence needs readable letters. ' * 300}])


def test_gutter_offsets_are_chroma_aligned():
    # This short cue previously reported odd y=1, which yuv420p pad rounded down.
    g = assemble.gutter_geometry([{'text': 'Hello'}])
    assert g['picture'][0] % 2 == g['picture'][1] % 2 == 0
    assert g['picture'][3] <= g['band'][1] - g['gap']


def test_readable_font_cannot_reduce_picture_below_half_height():
    text = 'A longer caption with several readable lines ' * 10
    ordinary = assemble.caption_geometry(text, position='bottom')
    assert ordinary['font'].size >= 1080 // 30
    with pytest.raises(ValueError, match='half the picture height; split long cues'):
        assemble.gutter_geometry([{'text': text}])


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='needs ffmpeg tools')
def test_per_cue_gutter_windows_scale_only_listed_frames(tmp_path):
    import subprocess
    import numpy as np
    from stillstage import assemble
    raw = tmp_path / 'raw.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=c=red:s=320x180:r=24:d=2',
                    '-pix_fmt', 'yuv420p', str(raw)], check=True)
    caps = [{'text': 'Hi', 'start': 24, 'end': 48, 'gutter': True}]
    out = assemble.finish(str(raw), str(tmp_path / 'o.mp4'), 48, caps, str(tmp_path / 'c'), 24, 180,
                          gutter_windows=[(24, 48)])
    def frame(n):
        data = subprocess.run(['ffmpeg', '-v', 'error', '-i', out, '-vf', f'select=eq(n\\,{n})', '-vframes', '1',
                               '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True, check=True).stdout
        return np.frombuffer(data, np.uint8).reshape(180, 320, 3)
    assert frame(10)[2, 2, 0] > 200 and frame(10)[2, 2, 1] < 60          # full red picture outside the window
    assert frame(30)[178, 2].min() > 150                                   # paper/panel band inside the window
