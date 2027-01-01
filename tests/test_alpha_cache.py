"""Mocked cache tests; no model inference."""
import multiprocessing
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np
from PIL import Image
from stillstage import alpha_cache, prep


def test_hit_invalidation_corruption(tmp_path):
    calls=[]
    def produce():
        calls.append(1)
        return np.full((6,8),123,np.uint8)
    for identity in [{'model':'one'},{'model':'one'},{'model':'two'}]:
        assert (alpha_cache.cached_alpha(tmp_path,identity,produce,(8,6))==123).all()
    assert len(calls)==2
    for path in tmp_path.glob('*.npz'):path.write_bytes(b'broken')
    alpha_cache.cached_alpha(tmp_path,{'model':'one'},produce,(8,6))
    assert len(calls)==3 and list(tmp_path.glob('*.corrupt-*'))


def worker(directory,calls):
    def produce():
        with open(calls,'a') as f:f.write('inference\n')
        time.sleep(.05)
        return np.full((6,8),123,np.uint8)
    alpha_cache.cached_alpha(directory,{'model':'one'},produce,(8,6))


def test_concurrent_single_writer(tmp_path):
    ctx=multiprocessing.get_context('spawn')
    workers=[ctx.Process(target=worker,args=(str(tmp_path/'cache'),str(tmp_path/'calls'))) for _ in range(3)]
    for w in workers:w.start()
    for w in workers:
        w.join(10)
        assert w.exitcode==0
    assert (tmp_path/'calls').read_text().splitlines()==['inference']


def test_context_invalidation(tmp_path):
    source=tmp_path/'source.png';mask=tmp_path/'mask.png'
    image=Image.new('RGB',(8,6));image.save(source);Image.new('L',(8,6)).save(mask)
    def context(overrides=None,version='one'):
        return alpha_cache.context(source,image,overrides or {},{'rembg':version})
    original=context()
    assert original!=context(version='two') and original!=context({'future_inference_option':[0]})
    masked=context({'retain_background_mask':'mask.png'})
    Image.new('L',(8,6),255).save(mask)
    assert masked==context({'retain_background_mask':'mask.png'})
    image.save(source,compress_level=0)
    assert original!=context()


def test_prepare_normal_bytes_and_draft_reuse(tmp_path,monkeypatch):
    source=tmp_path/'source.png';model=tmp_path/'model.onnx';model.write_bytes(b'mock')
    rgb=np.random.default_rng(3).integers(0,255,(120,200,3),dtype=np.uint8);Image.fromarray(rgb).save(source)
    inner=SimpleNamespace(_model_path=str(model),get_providers=lambda:['CPUExecutionProvider'],get_provider_options=lambda:{})
    session=SimpleNamespace(model_name='mock',inner_session=inner)
    assert alpha_cache.model_identity(object()) is None
    first=alpha_cache.model_identity(session);model.write_bytes(b'new')
    assert first!=alpha_cache.model_identity(session)
    calls=[]
    def remove(image,session=None):
        calls.append(1);alpha=np.zeros((120,200),np.uint8);alpha[20:110,30:80]=255
        return Image.fromarray(np.dstack([rgb,alpha]))
    monkeypatch.setitem(sys.modules,'rembg',SimpleNamespace(remove=remove))
    def run(name,cached=False,**kwargs):
        return prep.prepare(str(source),str(tmp_path/name),session=session,alpha_cache_dir=tmp_path/'cache' if cached else None,**kwargs)
    cold=run('cold');cached=run('cached',True);hot=run('hot',True);draft=run('draft',True,fill_scale=.5)
    assert len(calls)==2
    for other in (cached,hot,draft):
        assert other['risk']==cold['risk'] and other['alpha_stats']==cold['alpha_stats'] and other['framing_extra']==cold['framing_extra']
        assert [Path(a['png']).read_bytes() for a in other['actors']]==[Path(a['png']).read_bytes() for a in cold['actors']]
    for name in ('cached','hot'):assert (tmp_path/name/'plate.png').read_bytes()==(tmp_path/'cold/plate.png').read_bytes()
    run('override',True,overrides={'props':[0],'framing_exclude_boxes':[[0,0,10,10]]});assert len(calls)==2
    run('future',True,overrides={'future_inference_option':True});assert len(calls)==3


def test_model_hash_streaming_memoization_and_stat_invalidation(tmp_path,monkeypatch):
    model=tmp_path/'model.onnx';model.write_bytes(b'model bytes')
    inner=SimpleNamespace(_model_path=str(model),get_providers=lambda:['CPUExecutionProvider'],get_provider_options=lambda:{})
    session=SimpleNamespace(model_name='mock',inner_session=inner)
    real=alpha_cache.file_digest;calls=[]
    def streaming(path):
        calls.append(str(path));return real(path)
    monkeypatch.setattr(alpha_cache,'file_digest',streaming)
    monkeypatch.setattr(Path,'read_bytes',lambda self: (_ for _ in ()).throw(AssertionError('must stream')))
    first=alpha_cache.model_identity(session)
    assert alpha_cache.model_identity(session)==first and len(calls)==1
    model.write_text('changed model')
    assert alpha_cache.model_identity(session)!=first and len(calls)==2
    inner._model_path=None
    assert alpha_cache.model_identity(session) is None


def test_session_execution_options_and_platform_bind_identity(tmp_path,monkeypatch):
    model=tmp_path/'model.onnx';model.write_bytes(b'mock')
    options=SimpleNamespace(intra_op_num_threads=1,inter_op_num_threads=1,execution_mode='sequential')
    inner=SimpleNamespace(_model_path=str(model),get_providers=lambda:['CPUExecutionProvider'],get_provider_options=lambda:{},get_session_options=lambda:options)
    session=SimpleNamespace(model_name='mock',inner_session=inner)
    first=alpha_cache.model_identity(session)
    options.intra_op_num_threads=2
    assert alpha_cache.model_identity(session)!=first
    second=alpha_cache.model_identity(session)
    monkeypatch.setattr(alpha_cache.platform,'machine',lambda:'different-architecture')
    assert alpha_cache.model_identity(session)!=second
