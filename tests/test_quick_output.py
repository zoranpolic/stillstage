from pathlib import Path
import pytest
from stillstage import cli,plan,cut

@pytest.mark.parametrize('overwrite',[False,True])
def test_quick_refuses_regular_output_file(tmp_path,monkeypatch,overwrite):
    art=tmp_path/'art';art.mkdir();out=tmp_path/'out';out.write_bytes(b'keep-file')
    monkeypatch.setattr(plan,'plan_dir',lambda *a,**kw:pytest.fail('plan called'))
    monkeypatch.setattr(cut,'cut',lambda *a,**kw:pytest.fail('cut called'))
    assert cli.main(['quick',str(art),str(out)]+(['--overwrite'] if overwrite else []))==2
    assert out.read_bytes()==b'keep-file'

def test_quick_preserves_nonempty_output_without_plan(tmp_path,monkeypatch):
    art=tmp_path/'art';art.mkdir();out=tmp_path/'out';(out/'clips').mkdir(parents=True)
    (out/'first-cut.mp4').write_bytes(b'keep-film');(out/'clips/x.mp4').write_bytes(b'keep-clip')
    monkeypatch.setattr(plan,'plan_dir',lambda *a,**kw:pytest.fail('plan called'))
    monkeypatch.setattr(cut,'cut',lambda *a,**kw:pytest.fail('cut called'))
    assert cli.main(['quick',str(art),str(out)])==2
    assert (out/'first-cut.mp4').read_bytes()==b'keep-film'
    assert (out/'clips/x.mp4').read_bytes()==b'keep-clip'
    assert not (out/'shots.json').exists()

@pytest.mark.parametrize('existing_contents,overwrite',[(False,False),(True,True)])
def test_quick_allows_empty_or_explicit_overwrite(tmp_path,monkeypatch,existing_contents,overwrite):
    art=tmp_path/'art';art.mkdir();out=tmp_path/'out';out.mkdir()
    if existing_contents:(out/'sentinel').write_bytes(b'keep')
    calls=[]
    monkeypatch.setattr(plan,'plan_dir',lambda *a,**kw:(calls.append('plan') or {'shots':[{}]}))
    monkeypatch.setattr(cut,'cut',lambda *a,**kw:(calls.append('cut') or {'clock_ok':True,'dark_top_frames':0,'dark_bottom_frames':0,'frames':24,'total_s':0.}))
    assert cli.main(['quick',str(art),str(out)]+(['--overwrite'] if overwrite else []))==0
    assert calls==['plan','cut']

def test_quick_draft_then_normal_share_plan_and_mattes(tmp_path,monkeypatch):
    import json,os
    art=tmp_path/'art';art.mkdir();out=tmp_path/'out'
    seen=[]
    def fake_plan(folder,shots,*a,**kw):
        Path(shots).write_text(json.dumps({'shots':[{}]}));seen.append('plan');return {'shots':[{}]}
    def fake_cut(shots,target,draft=False,**kw):
        seen.append((Path(target).name,draft,os.environ.get('STILLSTAGE_ALPHA_CACHE_DIR')))
        Path(target,'report.json').write_text('{}')
        return {'clock_ok':True,'dark_top_frames':0,'dark_bottom_frames':0,'frames':24,'total_s':0.}
    monkeypatch.delenv('STILLSTAGE_ALPHA_CACHE_DIR',raising=False)
    monkeypatch.setattr(plan,'plan_dir',fake_plan);monkeypatch.setattr(cut,'cut',fake_cut)
    assert cli.main(['quick',str(art),str(out),'--draft'])==0
    assert cli.main(['quick',str(art),str(out)])==0
    shared=str((out/'matting').resolve())
    assert seen==['plan',('draft',True,shared),('out',False,shared)]
    assert 'STILLSTAGE_ALPHA_CACHE_DIR' not in os.environ
    assert cli.main(['quick',str(art),str(out)])==2      # a finished normal cut is not a draft-only folder

def test_quick_follow_on_refuses_changed_folder_or_options(tmp_path,monkeypatch):
    import json
    a=tmp_path/'a';a.mkdir();b=tmp_path/'b';b.mkdir();out=tmp_path/'out'
    def fake_plan(folder,shots,*x,**kw):
        Path(shots).write_text(json.dumps({'shots':[{}]}));return {'shots':[{}]}
    def fake_cut(shots,target,draft=False,**kw):
        Path(target,'report.json').write_text('{}')
        return {'clock_ok':True,'dark_top_frames':0,'dark_bottom_frames':0,'frames':24,'total_s':0.}
    monkeypatch.setattr(plan,'plan_dir',fake_plan);monkeypatch.setattr(cut,'cut',fake_cut)
    assert cli.main(['quick',str(a),str(out),'--draft'])==0
    assert cli.main(['quick',str(b),str(out)])==2                      # other stills folder
    assert cli.main(['quick',str(a),str(out),'--seconds','2'])==2      # other timing
    (a/'new.png').write_bytes(b'x')
    assert cli.main(['quick',str(a),str(out)])==2                      # stills added since the draft
