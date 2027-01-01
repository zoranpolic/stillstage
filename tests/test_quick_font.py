"""Chosen-font forwarding only; fake planning/cut, no media/font parsing/models."""
import json
import os
from pathlib import Path
import pytest
from stillstage import cli,plan,cut


@pytest.fixture
def workflow(tmp_path,monkeypatch):
    folder=tmp_path/'art';folder.mkdir();out=tmp_path/'out';calls=[]
    def planning(folder,shots,*args,**kwargs):
        calls.append(('plan',kwargs));spec={'shots':[{}]};Path(shots).write_text(json.dumps(spec));return spec
    def cutting(shots,target,**kwargs):
        calls.append(('cut',str(target),kwargs,os.environ.get('STILLSTAGE_ALPHA_CACHE_DIR')))
        Path(target,'report.json').write_text('{}')
        return {'clock_ok':True,'dark_top_frames':0,'dark_bottom_frames':0,'frames':24,'total_s':0.}
    monkeypatch.setattr(plan,'plan_dir',planning);monkeypatch.setattr(cut,'cut',cutting)
    monkeypatch.chdir(tmp_path)
    return folder,out,calls


@pytest.mark.parametrize('mode',[[],['--draft'],['--storyboard']])
def test_all_modes_forward_same_normalized_font_and_leave_plan_unchanged(workflow,mode):
    folder,out,calls=workflow
    assert cli.main(['quick',str(folder),str(out),*mode,'--font','chosen.ttf'])==0
    expected=str(Path('chosen.ttf').resolve())
    assert 'font_path' not in calls[0][1] and calls[1][2]['font_path']==expected
    assert json.loads((out/'quick.json').read_text())['font']==expected
    assert 'font' not in json.loads((out/'shots.json').read_text())


def test_omitted_option_keeps_old_metadata_kwargs_and_follow_on(workflow):
    folder,out,calls=workflow
    assert cli.main(['quick',str(folder),str(out),'--draft'])==0
    assert 'font' not in json.loads((out/'quick.json').read_text())
    assert 'font_path' not in calls[1][2]
    assert cli.main(['quick',str(folder),str(out)])==0
    assert 'font_path' not in calls[-1][2]


@pytest.mark.parametrize('mode',['--draft','--storyboard'])
def test_same_font_follow_on_and_changed_option_requires_overwrite(workflow,mode):
    folder,out,calls=workflow;args=['quick',str(folder),str(out)]
    assert cli.main([*args,mode,'--font','first.ttf'])==0
    original=(out/'shots.json').read_bytes()
    assert cli.main([*args,'--font','other.ttf'])==2
    assert cli.main(args)==2
    assert len(calls)==2 and (out/'shots.json').read_bytes()==original
    assert cli.main([*args,'--font','first.ttf'])==0
    assert [c[0] for c in calls]==['plan','cut','cut']
    assert cli.main([*args,'--overwrite','--font','other.ttf'])==0
    assert [c[0] for c in calls][-2:]==['plan','cut']
    assert json.loads((out/'quick.json').read_text())['font']==str(Path('other.ttf').resolve())


def test_adding_font_to_old_draft_is_changed_options(workflow):
    folder,out,calls=workflow;args=['quick',str(folder),str(out)]
    assert cli.main([*args,'--draft'])==0
    assert cli.main([*args,'--font','first.ttf'])==2 and len(calls)==2


def test_same_font_path_byte_edit_allows_fresh_cut_without_replanning(workflow,tmp_path):
    folder,out,calls=workflow;font=tmp_path/'font.ttf';font.write_bytes(b'first')
    args=['quick',str(folder),str(out),'--font',str(font)]
    assert cli.main([*args,'--storyboard'])==0
    font.write_bytes(b'other')
    assert cli.main(args)==0 and [c[0] for c in calls]==['plan','cut','cut']


def test_quoted_home_and_symlink_normalize_same_record_and_forwarding(workflow,tmp_path):
    folder,out,calls=workflow
    assert cli.main(['quick',str(folder),str(out),'--font','~/neutral.ttf'])==0
    expected=str(Path('~/neutral.ttf').expanduser().resolve())
    assert calls[-1][2]['font_path']==json.loads((out/'quick.json').read_text())['font']==expected


def test_symlink_font_points_to_normalized_target(workflow,tmp_path):
    folder,out,calls=workflow;target=tmp_path/'actual.ttf';target.write_bytes(b'font')
    alias=tmp_path/'chosen.ttf';alias.symlink_to(target)
    assert cli.main(['quick',str(folder),str(out),'--font',str(alias)])==0
    assert calls[-1][2]['font_path']==json.loads((out/'quick.json').read_text())['font']==str(target.resolve())


@pytest.mark.parametrize('saved',[None,'','/neutral/existing-cache'])
def test_font_option_preserves_cache_environment_restoration(workflow,monkeypatch,saved):
    folder,out,calls=workflow
    if saved is None:monkeypatch.delenv('STILLSTAGE_ALPHA_CACHE_DIR',raising=False)
    else:monkeypatch.setenv('STILLSTAGE_ALPHA_CACHE_DIR',saved)
    assert cli.main(['quick',str(folder),str(out),'--draft','--font','chosen.ttf'])==0
    assert os.environ.get('STILLSTAGE_ALPHA_CACHE_DIR')==saved
    assert calls[-1][3]==(saved or str(out/'matting'))


def test_changed_font_never_overwrites_an_edited_plan_without_permission(workflow):
    folder,out,calls=workflow;args=['quick',str(folder),str(out)]
    assert cli.main([*args,'--draft','--font','first.ttf'])==0
    edited=b'{"shots":[{}],"manual_refinement":true}\n';(out/'shots.json').write_bytes(edited)
    assert cli.main([*args,'--font','other.ttf'])==2
    assert (out/'shots.json').read_bytes()==edited and len(calls)==2


@pytest.mark.parametrize('saved',[None,'/neutral/existing-cache'])
def test_cut_failure_with_font_still_restores_cache_environment(workflow,monkeypatch,saved):
    folder,out,_=workflow
    if saved is None:monkeypatch.delenv('STILLSTAGE_ALPHA_CACHE_DIR',raising=False)
    else:monkeypatch.setenv('STILLSTAGE_ALPHA_CACHE_DIR',saved)
    def failure(*a,**kw):
        assert kw['font_path']==str(Path('chosen.ttf').resolve())
        raise RuntimeError('fake cut failed')
    monkeypatch.setattr(cut,'cut',failure)
    with pytest.raises(RuntimeError,match='fake cut failed'):
        cli.main(['quick',str(folder),str(out),'--storyboard','--font','chosen.ttf'])
    assert os.environ.get('STILLSTAGE_ALPHA_CACHE_DIR')==saved
