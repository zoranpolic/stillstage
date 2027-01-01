"""Explicit-font watch behavior; fake builders, no media or models."""
import json,os
from pathlib import Path
import pytest
from PIL import ImageFont
from stillstage import watch
from stillstage.cli import main

@pytest.fixture
def font_file(tmp_path):
    face=ImageFont.load_default(size=12);source=getattr(face,'path',None)
    if hasattr(source,'getvalue'):data=source.getvalue()
    elif source:data=Path(source).read_bytes()
    else:pytest.skip('FreeType font unavailable')
    p=tmp_path/'neutral.ttf';p.write_bytes(data+b'AA');return p

def inputs(tmp_path):
    (tmp_path/'source.png').write_bytes(b'neutral')
    p=tmp_path/'shots.json';p.write_text(json.dumps({'shots':[{'src':'source.png','frames':12}]}));return p

def mutate(path):
    stat=path.stat();data=path.read_bytes();path.write_bytes(data[:-2]+b'BB');os.utime(path,ns=(stat.st_atime_ns,stat.st_mtime_ns))

def test_cli_font_opt_in_and_omitted_contract(monkeypatch):
    calls=[];monkeypatch.setattr(watch,'watch',lambda *a,**kw:calls.append(kw))
    main(['watch','spec.json']);main(['watch','spec.json','--storyboard','--font','neutral.ttf'])
    assert 'font_path' not in calls[0] and calls[1]['font_path']=='neutral.ttf' and calls[1]['storyboard'] is True

@pytest.mark.parametrize('storyboard',[False,True])
def test_incremental_builder_passes_explicit_font_to_cut(tmp_path,monkeypatch,font_file,storyboard):
    calls=[]
    def cut(spec,out,**kw):
        calls.append(kw);Path(out).mkdir();(Path(out)/'first-cut.mp4').write_bytes(b'fake')
        return {'mode':'storyboard' if storyboard else 'draft'}
    monkeypatch.setattr('stillstage.cut.cut',cut)
    monkeypatch.setattr(watch,'_publish_copy',lambda src,dst:(Path(dst).write_bytes(Path(src).read_bytes()) or 'copy'))
    revision=tmp_path/'revision';revision.mkdir()
    watch.incremental_builder(tmp_path/'work',storyboard=storyboard)('spec',revision,font_path=str(font_file))
    assert calls[0]['font_path']==str(font_file)

@pytest.mark.parametrize('bad',['missing','invalid','inside'])
def test_explicit_invalid_font_fails_before_builder_or_revision(tmp_path,font_file,bad):
    output=tmp_path/'out';p=tmp_path/'missing.ttf'
    if bad=='invalid':p=tmp_path/'invalid.ttf';p.write_bytes(b'not a font')
    if bad=='inside':output.mkdir();p=output/'font.ttf';p.write_bytes(font_file.read_bytes())
    with pytest.raises(ValueError):
        watch.watch('unread-spec.json',output,font_path=p,builder=lambda *a,**kw:pytest.fail('builder'),max_polls=1)
    assert not list(output.glob('preview-*'))


def test_full_font_path_and_bytes_affect_fingerprint(tmp_path,font_file):
    spec=inputs(tmp_path);output=tmp_path/'out'
    before=watch.fingerprint(spec,output,font_path=font_file);mutate(font_file)
    assert watch.fingerprint(spec,output,font_path=font_file)!=before
    second=tmp_path/'other.ttf';second.write_bytes(font_file.read_bytes())
    assert watch.fingerprint(spec,output,font_path=second)!=watch.fingerprint(spec,output,font_path=font_file)


def test_mid_storyboard_font_edit_skips_real_until_stable(tmp_path,font_file):
    spec=inputs(tmp_path);calls=[];messages=[]
    def sb(*a,**kw):
        calls.append(('sb',kw['font_path']))
        if len(calls)==1:mutate(font_file)
        return {'mode':'storyboard'}
    def real(*a,**kw):calls.append(('real',kw['font_path']));return {'mode':'draft'}
    watch.watch(spec,tmp_path/'out',font_path=font_file,storyboard=True,storyboard_builder=sb,builder=real,
                debounce=0,max_polls=3,sleep=lambda n:None,report=messages.append)
    assert [name for name,_ in calls]==['sb','sb','real']
    assert all(p==str(font_file) for _,p in calls)
    assert sum(m.startswith('Storyboard STALE') for m in messages)==1
    assert sum(m.startswith('Preview completed') for m in messages)==1


def test_mid_real_font_edit_marks_stale_then_rebuilds(tmp_path,font_file):
    spec=inputs(tmp_path);calls=[];messages=[]
    def real(*a,**kw):
        calls.append(kw)
        if len(calls)==1:mutate(font_file)
        return {'mode':'draft'}
    watch.watch(spec,tmp_path/'out',font_path=font_file,builder=real,debounce=0,max_polls=3,sleep=lambda n:None,report=messages.append)
    assert len(calls)==2 and sum(m.startswith('Preview STALE') for m in messages)==1
    assert sum(m.startswith('Preview completed') for m in messages)==1


def test_invalidated_font_waits_without_second_builder(tmp_path,font_file):
    spec=inputs(tmp_path);calls=[];messages=[]
    def real(*a,**kw):calls.append(1);font_file.write_bytes(b'broken');return {'mode':'draft'}
    watch.watch(spec,tmp_path/'out',font_path=font_file,builder=real,debounce=0,max_polls=3,sleep=lambda n:None,report=messages.append)
    assert calls==[1] and any('Waiting for valid inputs' in m for m in messages)


def test_font_symlink_target_is_rechecked(tmp_path,font_file):
    spec=inputs(tmp_path);alias=tmp_path/'chosen.ttf';alias.symlink_to(font_file)
    before=watch.fingerprint(spec,tmp_path/'out',font_path=alias)
    second=tmp_path/'second.ttf';second.write_bytes(font_file.read_bytes());alias.unlink();alias.symlink_to(second)
    assert watch.fingerprint(spec,tmp_path/'out',font_path=alias)!=before


def test_font_symlink_into_output_refused(tmp_path,font_file):
    output=tmp_path/'out';output.mkdir();inside=output/'font.ttf';inside.write_bytes(font_file.read_bytes())
    alias=tmp_path/'chosen.ttf';alias.symlink_to(inside)
    with pytest.raises(ValueError,match='outside'):
        watch.watch('unused',output,font_path=alias,max_polls=1)
    assert not list(output.glob('preview-*'))


def test_runtime_font_removal_waits_and_restoration_recovers(tmp_path,font_file):
    spec=inputs(tmp_path);calls=[];messages=[];original=font_file.read_bytes();ticks=[]
    def real(*a,**kw):
        calls.append(kw)
        if len(calls)==1:font_file.unlink()
        return {'mode':'draft'}
    def sleep(seconds):
        ticks.append(seconds)
        if len(ticks)==2:font_file.write_bytes(original)
    watch.watch(spec,tmp_path/'out',font_path=font_file,builder=real,debounce=0,max_polls=3,sleep=sleep,report=messages.append)
    assert len(calls)==2 and any(m.startswith('Waiting for valid inputs') for m in messages)
    assert sum(m.startswith('Preview STALE') for m in messages)==1
    assert sum(m.startswith('Preview completed') for m in messages)==1


def test_initial_font_symlink_cycle_rejected_before_build(tmp_path):
    alias=tmp_path/'cycle.ttf';alias.symlink_to(alias.name)
    output=tmp_path/'out'
    with pytest.raises(ValueError):
        watch.watch('unused',output,font_path=alias,builder=lambda *a,**kw:pytest.fail('builder'),max_polls=1)
    assert not output.exists()


@pytest.mark.parametrize('stage',['storyboard','real'])
def test_mid_build_font_cycle_is_stale_waits_then_recovers(tmp_path,font_file,stage):
    spec=inputs(tmp_path);alias=tmp_path/'chosen.ttf';alias.symlink_to(font_file)
    calls=[];messages=[];ticks=[];changed=[]
    def build(name,mode):
        def run(*a,**kw):
            calls.append(name)
            if name==stage and not changed:
                changed.append(True);alias.unlink();alias.symlink_to(alias.name)
            return {'mode':mode}
        return run
    def sleep(seconds):
        ticks.append(seconds)
        if len(ticks)==2:alias.unlink();alias.symlink_to(font_file)
    kwargs={'storyboard':True,'storyboard_builder':build('storyboard','storyboard')} if stage=='storyboard' else {}
    watch.watch(spec,tmp_path/'out',font_path=alias,builder=build('real','draft'),debounce=0,max_polls=3,sleep=sleep,report=messages.append,**kwargs)
    assert calls==(['storyboard','storyboard','real'] if stage=='storyboard' else ['real','real'])
    assert any(m.startswith('Waiting for valid inputs') for m in messages)
    assert sum(m.startswith('Storyboard STALE' if stage=='storyboard' else 'Preview STALE') for m in messages)==1
    assert sum(m.startswith('Preview completed') for m in messages)==1


def test_resolution_runtime_error_is_normalized(tmp_path,monkeypatch):
    path=tmp_path/'chosen.ttf';original=Path.resolve
    def resolve(self,*a,**kw):
        if self==path:raise RuntimeError('synthetic resolution loop')
        return original(self,*a,**kw)
    monkeypatch.setattr(Path,'resolve',resolve)
    with pytest.raises(ValueError) as error:
        watch._explicit_font(path,tmp_path/'out')
    assert isinstance(error.value.__cause__,RuntimeError)
