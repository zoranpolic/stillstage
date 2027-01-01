"""Serial orchestration with fake builders only; no models/media."""
import json
from pathlib import Path
import pytest
from stillstage import watch as module
from stillstage.cli import main


def inputs(tmp_path):
    image=tmp_path/'image.png';image.write_bytes(b'neutral')
    spec=tmp_path/'shots.json';spec.write_text(json.dumps({'shots':[{'src':'image.png','frames':24}]}))
    return spec,image


def test_storyboard_first_separate_revisions_then_real(tmp_path):
    spec,_=inputs(tmp_path);calls=[];messages=[]
    def story(*args,**kwargs):calls.append(('story',args,kwargs));return {'mode':'storyboard'}
    def real(*args,**kwargs):calls.append(('real',args,kwargs));return {'mode':'normal'}
    module.watch(spec,tmp_path/'out',storyboard=True,storyboard_builder=story,builder=real,
                 backend='custom.backend',res=1080,debounce=0,sleep=lambda n:None,report=messages.append,max_polls=2)
    assert [row[0] for row in calls]==['story','real']
    assert Path(calls[0][1][1]).name.startswith('storyboard-')
    assert Path(calls[1][1][1]).name.startswith('preview-')
    assert calls[0][2]=={'backend':'local','res':540}
    assert calls[1][2]=={'backend':'custom.backend','res':1080}
    assert any(m.startswith('Storyboard completed') and 'not a real draft' in m for m in messages)


def test_storyboard_stale_skips_real_until_new_stable_input(tmp_path):
    spec,image=inputs(tmp_path);calls=[];messages=[]
    def story(*a,**k):
        calls.append('story')
        if len(calls)==1:image.write_bytes(b'changed')
        return {'mode':'storyboard'}
    module.watch(spec,storyboard=True,storyboard_builder=story,builder=lambda *a,**k:calls.append('real') or {'mode':'draft'},
                 debounce=0,sleep=lambda n:None,report=messages.append,max_polls=3)
    assert calls==['story','story','real']
    assert sum(m.startswith('Storyboard STALE') for m in messages)==1
    assert sum(m.startswith('Storyboard completed') for m in messages)==1
    assert sum(m.startswith('Preview completed') for m in messages)==1


def test_storyboard_failure_still_builds_real_once(tmp_path):
    spec,_=inputs(tmp_path);calls=[];messages=[]
    def unsupported(*a,**k):calls.append('story');raise ValueError('unsupported shot')
    module.watch(spec,storyboard=True,storyboard_builder=unsupported,builder=lambda *a,**k:calls.append('real'),
                 debounce=0,sleep=lambda n:None,report=messages.append,max_polls=3)
    assert calls==['story','real']
    assert any(m.startswith('Storyboard failed') for m in messages)
    assert not any(m.startswith('Storyboard completed') for m in messages)


def test_storyboard_failure_with_invalid_inputs_skips_real(tmp_path):
    spec,_=inputs(tmp_path);calls=[]
    def failed(*a,**k):calls.append('story');spec.write_text('{');raise ValueError('bad')
    module.watch(spec,storyboard=True,storyboard_builder=failed,builder=lambda *a,**k:calls.append('real'),
                 debounce=0,sleep=lambda n:None,report=lambda m:None,max_polls=3)
    assert calls==['story']


def test_real_stale_keeps_existing_semantics(tmp_path):
    spec,image=inputs(tmp_path);calls=[];messages=[]
    def real(*a,**k):
        calls.append('real')
        if calls.count('real')==1:image.write_bytes(b'changed')
        return {'mode':'draft'}
    module.watch(spec,storyboard=True,storyboard_builder=lambda *a,**k:calls.append('story') or {'mode':'storyboard'},builder=real,
                 debounce=0,sleep=lambda n:None,report=messages.append,max_polls=3)
    assert calls==['story','real','story','real']
    assert sum(m.startswith('Preview STALE') for m in messages)==1


def test_default_work_and_storyboard_work_are_isolated(tmp_path,monkeypatch):
    spec,_=inputs(tmp_path);made=[]
    def factory(work,**options):
        made.append((work,options));return lambda *a,**k:{}
    monkeypatch.setattr(module,'incremental_builder',factory)
    module.watch(spec,tmp_path/'out',storyboard=True,debounce=0,sleep=lambda n:None,report=lambda m:None,max_polls=1)
    assert made==[((tmp_path/'out').resolve()/'work',{'expected_mode':'draft'}),((tmp_path/'out').resolve()/'work-storyboard',{'storyboard':True})]


def test_storyboard_cut_flags_and_publication_label(tmp_path,monkeypatch):
    calls=[]
    def cut(spec,out,**kwargs):
        calls.append(kwargs);Path(out).mkdir();(Path(out)/'first-cut.mp4').write_bytes(b'fake')
        return {'mode':'storyboard'}
    monkeypatch.setattr('stillstage.cut.cut',cut)
    def publish(src,dst):
        Path(dst).write_bytes(Path(src).read_bytes());return 'copy'
    monkeypatch.setattr(module,'_publish_copy',publish)
    revision=tmp_path/'revision';revision.mkdir()
    report=module.incremental_builder(tmp_path/'work-storyboard',storyboard=True)('spec',str(revision),backend='other',res=1080)
    assert calls==[{'storyboard':True}]
    assert report['watch_preview_mode']=='storyboard'
    assert json.loads((revision/'report.json').read_text())['mode']=='storyboard'


def test_cli_optin_only_changes_requested_call(monkeypatch):
    calls=[];monkeypatch.setattr(module,'watch',lambda *a,**k:calls.append((a,k)))
    main(['watch','shots.json']);main(['watch','shots.json','--storyboard'])
    assert 'storyboard' not in calls[0][1] and calls[1][1]['storyboard'] is True


def test_flag_validation(tmp_path):
    with pytest.raises(ValueError):module.watch('unused',storyboard='yes')
    with pytest.raises(ValueError):module.watch('unused',storyboard_builder=lambda:None)


def test_real_cannot_publish_storyboard_as_real(tmp_path):
    spec,_=inputs(tmp_path);messages=[]
    module.watch(spec,storyboard=True,storyboard_builder=lambda *a,**k:{'mode':'storyboard'},
                 builder=lambda *a,**k:{'mode':'storyboard'},debounce=0,sleep=lambda n:None,report=messages.append,max_polls=1)
    assert any(m.startswith('Storyboard completed') for m in messages)
    assert any(m.startswith('Preview failed') and 'mode mismatch' in m for m in messages)
    assert not any(m.startswith('Preview completed') for m in messages)


def test_wrong_story_mode_not_completed_but_real_proceeds(tmp_path):
    spec,_=inputs(tmp_path);messages=[]
    module.watch(spec,storyboard=True,storyboard_builder=lambda *a,**k:{'mode':'draft'},
                 builder=lambda *a,**k:{'mode':'draft'},debounce=0,sleep=lambda n:None,report=messages.append,max_polls=1)
    assert any(m.startswith('Storyboard failed') for m in messages)
    assert not any(m.startswith('Storyboard completed') for m in messages)
    assert any(m.startswith('Preview completed') for m in messages)


def test_production_mode_rejected_before_publication(tmp_path,monkeypatch):
    monkeypatch.setattr('stillstage.cut.cut',lambda *a,**k:{'mode':'storyboard'})
    revision=tmp_path/'revision';revision.mkdir()
    with pytest.raises(ValueError,match='mode mismatch'):
        module.incremental_builder(tmp_path/'work',expected_mode='draft')('spec',str(revision))
    assert not list(revision.iterdir())
