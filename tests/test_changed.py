"""Changed-only uses real cache decisions with synthetic preparation/rendering."""
from PIL import Image
from stillstage import backends
from test_safe_backend import setup_backend, low_stats


def test_three_shots_only_mutated_one_renders(tmp_path,monkeypatch):
    source,calls=setup_backend(tmp_path,monkeypatch,low_stats())
    backend=backends.LocalBackend(workers=1);backend.changed=True
    shots=[{'name':str(i),'src':str(source),'frames':24} for i in range(3)]
    out=str(tmp_path/'out')
    backend.render_stills(shots,out);assert len(calls)==3
    backend.render_stills(shots,out);assert len(calls)==3
    shots[1]['frames']=48
    backend.render_stills(shots,out);assert len(calls)==4
    assert [r['render_cache_hit'] for r in backend.timing_report()]==[True,False,True]
    assert len(backend.contexts)==3 and len(backend.risk_report())==3
    # A caption/text-only field does not alter picture or force another render.
    shots[1]['text']='Neutral caption'
    backend.render_stills(shots,out);assert len(calls)==4


def test_content_hash_and_dimensions_invalidate(tmp_path,monkeypatch):
    import os
    source,calls=setup_backend(tmp_path,monkeypatch,low_stats())
    mask=tmp_path/'mask.png';Image.new('L',(160,90),0).save(mask)
    backend=backends.LocalBackend(workers=1);backend.changed=True
    shot={'name':'neutral','src':str(source),'frames':24,
          'overrides':{'retain_background_mask':str(mask)}}
    out=str(tmp_path/'out')
    backend.render_stills([shot],out);assert len(calls)==1
    times=mask.stat()
    Image.new('L',(160,90),255).save(mask);os.utime(mask,ns=(times.st_atime_ns,times.st_mtime_ns))
    backend.render_stills([shot],out);assert len(calls)==2
    times=source.stat()
    Image.new('RGB',(160,90),'red').save(source);os.utime(source,ns=(times.st_atime_ns,times.st_mtime_ns))
    backend.render_stills([shot],out);assert len(calls)==3
    backend.render_stills([shot],out,fps=25,res=720);assert len(calls)==4
    shot['preset']='pull'
    backend.render_stills([shot],out,fps=25,res=720);assert len(calls)==5


def test_real_cut_changed_reports_and_caption_only_rejoin(tmp_path,monkeypatch):
    import json
    from stillstage import cut, review
    source,calls=setup_backend(tmp_path,monkeypatch,low_stats())
    monkeypatch.setattr(review,'review_sheet',lambda *a:None)
    monkeypatch.setattr(review,'_build_review_sheet',lambda *a:(None, {'complete': True, 'issues': []}))
    monkeypatch.setattr(review,'caption_sheet',lambda *a:None)
    # This fixture never creates a real final movie; shared decoding has dedicated orchestration tests.
    monkeypatch.setattr(__import__('stillstage.shared_review', fromlist=['eligible_captions']), 'eligible_captions', lambda *a: (False, 'synthetic_output_fixture'))
    joins=[];finishes=[];layouts=[]
    def join(parts,out,fps,res,**kwargs):
        joins.append((list(parts),fps,res,kwargs));return out
    def finish(raw,out,total,captions,*args,**kwargs):
        finishes.append((total,captions));return out
    def layout(captions,contexts,*args):
        layouts.append((captions,contexts));return captions,{'available':True}
    monkeypatch.setattr(cut.assemble,'join_exact',join)
    monkeypatch.setattr(cut.assemble,'finish',finish)
    monkeypatch.setattr(cut.assemble,'finish_command',lambda video,out,total,captions,*a,**kw:(finishes.append((total,captions)),['ffmpeg'])[1])
    monkeypatch.setattr(cut,'layout_captions',layout)
    monkeypatch.setattr(cut.qa,'clock',lambda final,expected:{'clock_ok':True,'checked_frames':expected})
    monkeypatch.setattr(cut.qa,'dark_edge_frames',lambda *a:{'dark_top_frames':[],'dark_bottom_frames':[]})
    shots=[{'name':str(i),'src':str(source),'frames':24} for i in range(3)]
    spec={'fps':24,'shots':shots,'captions':[]}
    path=tmp_path/'shots.json';out=str(tmp_path/'film')
    def run():
        path.write_text(json.dumps(spec))
        return cut.cut(str(path),out,workers=1,smear=False,changed=True)
    first=run();assert len(calls)==3 and first['changed']=={'reused':[],'rendered':[0,1,2]}
    second=run();assert len(calls)==3 and second['changed']=={'reused':[0,1,2],'rendered':[]}
    shots[1]['frames']=48
    third=run();assert len(calls)==4 and third['changed']=={'reused':[0,2],'rendered':[1]}
    assert third['frames']==third['checked_frames']==96 and finishes[-1][0]==96
    spec['captions']=[{'start':24,'end':48,'text':'Neutral caption'}]
    fourth=run();assert len(calls)==4 and fourth['changed']=={'reused':[0,1,2],'rendered':[]}
    assert len(joins)==len(finishes)==4 and all(len(j[0])==3 and j[1:3]==(24,1080) and set(j[3])=={'encoder_cmd'} for j in joins)
    contexts=layouts[-1][1]
    assert [(c['out_start'],c['out_end']) for c in contexts]==[(0,24),(24,72),(72,96)]
    assert all(c['plan']['actors'] for c in contexts)
    assert all(r['actual_mode']=='cutout_motion' and r['alpha_stats']['available'] for r in fourth['shot_risk'])
    assert finishes[-1][1][0]['text']=='Neutral caption'
