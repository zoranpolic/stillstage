"""Advisory font reporting with deterministic mock cmap data; no media/models."""
import json
import os
from pathlib import Path
import pytest
from stillstage import font_report, util


@pytest.fixture
def selected(tmp_path, monkeypatch):
    path=tmp_path/'private-font-name.ttf';path.write_bytes(b'neutral font bytes')
    monkeypatch.delenv('STILLSTAGE_FONT',raising=False)
    monkeypatch.setattr(util,'_cmap',lambda path:[(32,126)])
    monkeypatch.setattr(util,'FONT_CANDIDATES',[str(path)])
    return path


@pytest.mark.parametrize('source',['explicit','environment','system'])
def test_missing_cyrillic_warns_without_substitution(selected,monkeypatch,source):
    if source=='environment':monkeypatch.setenv('STILLSTAGE_FONT',str(selected))
    requested=str(selected) if source=='explicit' else None
    before=util.font_path_for('A Ђ',requested)
    result=font_report.FontCoverage(None,[{'text':'A Ђ'}],requested).finish()
    assert util.font_path_for('A Ђ',requested)==before==str(selected)
    assert result['advisory'] and result['status']=='warning'
    row=result['fonts'][0]
    assert row['selection_source']==source and row['missing_codepoints']==['U+0402']
    assert result['warnings'][0]['code']==('fallback_without_coverage' if source=='system' else 'chosen_font_missing_glyphs')
    serialized=json.dumps(result)
    assert str(selected) not in serialized and selected.name not in serialized and 'A Ђ' not in serialized


def test_visible_units_and_title_lines_only(selected):
    result=font_report.FontCoverage({'frames':3,'text':'A\nB'},[{'text':'C'},{'text':' \n'}],str(selected)).finish()
    assert result['status']=='no_missing_detected'
    assert result['fonts'][0]['units']==[{'kind':'title_line','index':0},{'kind':'title_line','index':1},{'kind':'caption','index':0,'visible_index':0}]
    assert font_report.FontCoverage({'frames':0,'text':'Ђ'},[],str(selected)).finish()['status']=='not_applicable'


@pytest.mark.parametrize('kind',['unknown_cmap','probe_error','removed','changed','symlink_retarget'])
def test_unknown_or_changed_font_is_advisory(selected,monkeypatch,kind,tmp_path):
    chosen=selected
    if kind=='unknown_cmap':monkeypatch.setattr(util,'_cmap',lambda p:None)
    if kind=='probe_error':
        def fail(p):raise ValueError('/private/do-not-expose')
        monkeypatch.setattr(util,'_cmap',fail)
    if kind=='symlink_retarget':chosen=tmp_path/'alias.ttf';chosen.symlink_to(selected)
    check=font_report.FontCoverage(None,[{'text':'A'}],str(chosen))
    if kind=='removed':selected.unlink()
    elif kind=='changed':
        st=selected.stat();selected.write_bytes(b'changed font bytes');os.utime(selected,ns=(st.st_atime_ns,st.st_mtime_ns))
    elif kind=='symlink_retarget':
        other=tmp_path/'other.ttf';other.write_bytes(selected.read_bytes());chosen.unlink();chosen.symlink_to(other)
    result=check.finish()
    assert result['status']=='unknown' and result['warnings']
    assert '/private/do-not-expose' not in json.dumps(result)


def test_same_path_new_bytes_check_is_new_identity(selected):
    first=font_report.FontCoverage(None,[{'text':'A'}],str(selected)).finish()
    selected.write_bytes(b'other font bytes')
    second=font_report.FontCoverage(None,[{'text':'A'}],str(selected)).finish()
    assert first['fonts'][0]['font_sha256']!=second['fonts'][0]['font_sha256']


def test_builtin_and_no_visible_text(selected,monkeypatch):
    monkeypatch.setattr(util,'FONT_CANDIDATES',[])
    result=font_report.FontCoverage(None,[{'text':'A'}]).finish()
    assert result['status']=='unknown' and result['fonts'][0]['selection_source']=='builtin'
    assert font_report.FontCoverage(None,[]).finish()['status']=='not_applicable'


def test_original_indices_and_missing_units_are_specific(selected):
    result=font_report.FontCoverage(None,[{'text':'A'},{'text':'Ђ'}],str(selected),caption_indices=[4,7]).finish()
    assert result['index_base']==0 and result['caption_index_scope']=='original_spec'
    assert result['warnings'][0]['affected_units']==[{'kind':'caption','index':7,'visible_index':1}]
    assert len(result['fonts'][0]['units'])==2
    assert [row['status'] for row in result['units']]==['no_missing_detected','warning']
    assert result['units'][1]['index']==7 and result['units'][1]['missing_codepoints']==['U+0402']


def test_actual_cmap_metadata_rewrite_same_size_and_mtime(tmp_path,monkeypatch):
    from test_font_coverage import _font_bytes
    monkeypatch.delenv('STILLSTAGE_FONT',raising=False)
    path=tmp_path/'neutral.ttf';path.write_bytes(_font_bytes([65,66]));st=path.stat()
    first=font_report.FontCoverage(None,[{'text':'Ђ'}],str(path)).finish()
    replacement=_font_bytes([65,0x0402]);assert len(replacement)==st.st_size
    path.write_bytes(replacement);os.utime(path,ns=(st.st_atime_ns,st.st_mtime_ns))
    second=font_report.FontCoverage(None,[{'text':'Ђ'}],str(path)).finish()
    assert first['status']=='warning' and second['status']=='no_missing_detected'
    assert first['fonts'][0]['font_sha256']!=second['fonts'][0]['font_sha256']


def test_font_changed_during_probe_is_unknown(selected,monkeypatch):
    def changed(path):selected.write_bytes(b'changed');return [(32,126)]
    monkeypatch.setattr(util,'_cmap',changed)
    result=font_report.FontCoverage(None,[{'text':'A'}],str(selected)).finish()
    assert result['status']=='unknown'


@pytest.mark.parametrize('failure',[None,'prepare','finish','import'])
def test_cut_advisory_indices_before_first_font_use_and_qa(tmp_path,monkeypatch,failure):
    from stillstage import cut,review,shared_review
    from test_safe_backend import setup_backend,low_stats
    source,_=setup_backend(tmp_path,monkeypatch,low_stats());captured=[]
    def factory(title,captions,font_path,caption_indices=None):
        captured.append(('diagnostic',title,captions,font_path,caption_indices))
        if failure=='prepare':raise OSError('/private/secret')
        class Check:
            def finish(self):
                if failure=='finish':raise OSError('/private/secret')
                return {'schema':1,'advisory':True,'status':'warning','warnings':[{'code':'chosen_font_missing_glyphs'}]}
        return Check()
    monkeypatch.setattr(font_report,'FontCoverage',factory)
    if failure=='import':
        import builtins
        original=builtins.__import__
        def importing(name,globals=None,locals=None,fromlist=(),level=0):
            if level==1 and fromlist and 'font_report' in fromlist:raise ImportError('/private/secret')
            return original(name,globals,locals,fromlist,level)
        monkeypatch.setattr(builtins,'__import__',importing)
    monkeypatch.setattr(cut,'layout_captions',lambda caps,contexts,res,path:(captured.append(('layout',caps,path)) or caps,{}))
    monkeypatch.setattr(cut.assemble,'title_card',lambda *args,**kw:captured.append(('title',args[0],args[6])) or 'title.mp4')
    monkeypatch.setattr(cut.assemble,'finish_command',lambda *args,**kw:captured.append(('finish',args[3],args[8])) or ['fake'])
    monkeypatch.setattr(cut.assemble,'join_exact',lambda *a,**k:None)
    def qa(final,captions,total,expected,**kw):
        captured.append(('qa',total,expected))
        return {'clock':{'clock_ok':True},'edges':{'dark_top_frames':0,'dark_bottom_frames':0},'diagnostics':{},'samples':None,'shared_decode_s':None}
    monkeypatch.setattr(shared_review,'check_final',qa)
    monkeypatch.setattr(review,'caption_sheet',lambda *a:None);monkeypatch.setattr(review,'review_sheet',lambda *a:None)
    title={'text':'A\nB','frames':4};visible={'text':'A Ђ','start':0,'end':8}
    spec={'fps':24,'title':title,'shots':[{'name':'one','src':str(source),'frames':24},{'name':'two','src':str(source),'frames':24}],
          'captions':[{'text':'not displayed','start':29,'end':40},visible]}
    path=tmp_path/'shots.json';path.write_text(json.dumps(spec))
    result=cut.cut(str(path),str(tmp_path/'out'),workers=1,smear=False,limit=1,font_path='chosen-font')
    if failure!='import':assert captured[0]==('diagnostic',title,[visible],'chosen-font',[1])
    assert ('title','A\nB','chosen-font') in captured and ('finish',[visible],'chosen-font') in captured
    assert ('qa',28,28) in captured and result['clock_ok'] is True
    assert result['font_coverage']['status']==('unknown' if failure else 'warning')
    assert '/private/secret' not in json.dumps(result['font_coverage'])
    assert json.loads((tmp_path/'out/report.json').read_text())['font_coverage']==result['font_coverage']
    assert result['stage_timings']['font_coverage_s']>=0


def test_method_source_change_is_unknown_without_touching_source(selected,monkeypatch):
    check=font_report.FontCoverage(None,[{'text':'A'}],str(selected))
    original=font_report._sha
    def changed(path):
        return 'changed-source' if str(path)==str(util.__file__) else original(path)
    monkeypatch.setattr(font_report,'_sha',changed)
    assert check.finish()['status']=='unknown'
