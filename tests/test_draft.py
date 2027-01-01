import shutil
import json
from pathlib import Path
import pytest
from stillstage import cut,backends
from test_safe_backend import setup_backend,low_stats

@pytest.mark.parametrize('kwargs',[{'res':1080},{'renderer':'blender'},{'backend':'custom'}])
def test_draft_rejects_conflict(tmp_path,kwargs):
    with pytest.raises(ValueError,match='draft requires'):cut.cut('missing',str(tmp_path),draft=True,**kwargs)

def test_draft_keeps_clock_and_safety_skips_smear(tmp_path,monkeypatch):
    src,calls=setup_backend(tmp_path,monkeypatch,low_stats());observed=[]
    monkeypatch.setattr(backends.motion,'render_shot',lambda *a,**kw:(observed.append(kw),Path(a[2]).write_bytes(b'v'))[1])
    probes=[]
    monkeypatch.setattr(backends.qa,'show_through',lambda *a,**kw:(probes.append(1) or {'through_pct':0.,'revealed_pct':0.,'frame':0}))
    monkeypatch.setattr(cut.qa,'smearscan',lambda *a:pytest.fail('smear called'))
    enc=[]
    monkeypatch.setattr(cut.assemble,'join_exact',lambda *a,**kw:(enc.append(kw),a[1])[1])
    monkeypatch.setattr(cut.assemble,'finish',lambda *a,**kw:(enc.append(kw),a[1])[1])
    monkeypatch.setattr(cut,'layout_captions',lambda *a,**kw:([],{}))
    checks=[]
    monkeypatch.setattr(cut.qa,'clock',lambda *a:(checks.append('clock') or {'clock_ok':True,'encoded_frames':24}))
    monkeypatch.setattr(cut.qa,'dark_edge_frames',lambda *a:(checks.append('dark') or {}))
    monkeypatch.setattr(__import__('stillstage.review',fromlist=['review_sheet']),'review_sheet',lambda *a:None)
    p=tmp_path/'shots.json';p.write_text(json.dumps({'shots':[{'name':'x','src':str(src),'frames':24}]}))
    r=cut.cut(str(p),str(tmp_path/'out'),draft=True,workers=1)
    assert probes and checks==['clock','dark']
    assert observed[0]['encode_preset']=='ultrafast'
    assert all(x['encode_preset']=='ultrafast' for x in enc)
    assert r['frames']==24 and r['draft_profile']['resolution']==540
    assert r['draft_profile']['post_render_smear']=='skipped'

@pytest.mark.parametrize('option,value',[('--res','1080'),('--renderer','blender'),('--backend','other')])
def test_cli_rejects_explicit_conflicts(tmp_path,option,value):
    from stillstage.cli import main
    with pytest.raises(ValueError,match='draft requires'):
        main(['cut','missing',str(tmp_path/'out'),'--draft',option,value])

def test_same_resolution_profile_cache_and_safe_identity(tmp_path,monkeypatch):
    src,calls=setup_backend(tmp_path,monkeypatch,low_stats());encoded=[]
    monkeypatch.setattr(backends.motion,'render_shot',lambda *a,**kw:(encoded.append(kw),Path(a[2]).write_bytes(str(kw).encode()))[1])
    monkeypatch.setattr(backends.qa,'show_through',lambda *a,**kw:{'through_pct':0.,'revealed_pct':0.,'frame':0})
    shot={'name':'x','src':str(src),'frames':24,'safe':True};out=str(tmp_path/'out')
    identities=[]
    for draft in [True,False,True,True]:
        b=backends.LocalBackend(workers=1);b.changed=True;b.draft=draft
        b.render_stills([shot],out,24,540)
        identities.append(b._safe_identity(shot,b.layer_dirs[0],24,540))
    assert len(encoded)==3
    assert encoded[0]['encode_preset']==encoded[2]['encode_preset']=='ultrafast'
    assert 'encode_preset' not in encoded[1]
    assert identities[0]!=identities[1] and identities[0]==identities[2]==identities[3]

def test_fast2d_encoder_defaults_and_draft_argv(monkeypatch):
    import io
    from stillstage import fast2d
    commands=[]
    class Proc:
        def __init__(self,*a,**kw):commands.append(a[0]);self.stdin=io.BytesIO()
        def wait(self):return 0
    monkeypatch.setattr(fast2d.subprocess,'Popen',Proc)
    monkeypatch.setattr(fast2d,'frames',lambda plan:iter(()))
    plan={'res':540,'fps':24,'out':'unused.mp4'}
    fast2d.render_plan(plan)
    fast2d.render_plan(plan,preset='ultrafast')
    assert commands[0][commands[0].index('-preset')+1]=='veryfast'
    assert commands[1][commands[1].index('-preset')+1]=='ultrafast'
    assert commands[0][commands[0].index('-crf')+1]=='16'
    assert commands[0][:commands[0].index('-preset')]==commands[1][:commands[1].index('-preset')]


def test_fill_plate_scales_only_masked_pixels_and_full_scale_is_plain_telea():
    import cv2
    import numpy as np
    from stillstage.prep import fill_plate
    rng = np.random.default_rng(1)
    bgr = rng.integers(0, 255, (120, 200, 3), dtype=np.uint8)
    mask = np.zeros((120, 200), np.uint8); mask[40:80, 60:140] = 255
    full = fill_plate(bgr, mask, 1.0)
    assert np.array_equal(full, cv2.inpaint(bgr, mask, 15, cv2.INPAINT_TELEA))
    half = fill_plate(bgr, mask, 0.5)
    assert half.shape == bgr.shape and np.array_equal(half[mask == 0], bgr[mask == 0])


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='needs ffmpeg tools')
def test_draft_fuses_join_and_finish_into_one_encode(tmp_path):
    import subprocess, json
    from stillstage import assemble, qa
    parts = []
    for k, colour in enumerate(('red', 'blue')):
        p = tmp_path / f'p{k}.mp4'
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', f'color=c={colour}:s=320x180:r=24:d=1',
                        '-pix_fmt', 'yuv420p', str(p)], check=True)
        parts.append(str(p))
    out = str(tmp_path / 'first-cut.mp4')
    cmd = assemble.finish_command(['-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', '320x180', '-r', '24', '-i', '-'],
                                  out, 48, [{'text': 'Hi', 'start': 10, 'end': 30}], str(tmp_path / 'c'), 24, 180,
                                  encode_preset='ultrafast')
    assert assemble.join_exact(parts, None, 24, 180, encoder_cmd=cmd) is None
    assert qa.clock(out, 48)['clock_ok']


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='needs ffmpeg tools')
def test_dark_edges_one_pass_finds_top_and_bottom_separately(tmp_path):
    import subprocess
    from stillstage import qa
    p = tmp_path / 'd.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=c=gray:s=320x180:r=24:d=3', '-vf',
                    "drawbox=y=0:h=14:w=iw:c=black:t=fill:enable='lt(t,1)',"
                    "drawbox=y=ih-14:h=14:w=iw:c=black:t=fill:enable='between(t,1,2)'",
                    '-pix_fmt', 'yuv420p', str(p)], check=True)
    r = qa.dark_edge_frames(str(p), 180)
    assert 23 <= r['dark_top_frames'] <= 25 and 23 <= r['dark_bottom_frames'] <= 26


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='needs ffmpeg tools')
def test_fused_join_stops_at_film_length_with_audio(tmp_path):
    import subprocess
    from stillstage import assemble, qa
    part = tmp_path / 'p.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=c=red:s=320x180:r=24:d=3',
                    '-pix_fmt', 'yuv420p', str(part)], check=True)
    audio = tmp_path / 'a.wav'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'sine=d=2', str(audio)], check=True)
    out = str(tmp_path / 'f.mp4')
    cmd = assemble.finish_command(['-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', '320x180', '-r', '24', '-i', '-'],
                                  out, 24, [], str(tmp_path / 'c'), 24, 180, str(audio), encode_preset='ultrafast')
    assemble.join_exact([str(part)], None, 24, 180, encoder_cmd=cmd, max_frames=24)   # 72 frames available
    assert qa.clock(out, 24)['clock_ok']
