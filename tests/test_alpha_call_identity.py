"""Loaded remove-call code namespaces raw mattes; no model inference."""
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
from stillstage import alpha_cache, prep


def compiled_adapter(source, filename, padding=0):
    namespace={}
    exec(compile('\n'*padding+source,filename,'exec'),namespace)
    return namespace['adapter']


def test_code_identity_ignores_install_path_and_line_tables():
    source='def adapter(src, session):\n    def produce():\n        return remove(src, session=session)\n    return produce()\n'
    first=compiled_adapter(source,'/private/first/adapter.py')
    second=compiled_adapter(source,'/different/install/adapter.py',padding=50)
    assert alpha_cache.call_identity(first)==alpha_cache.call_identity(second)
    changed=compiled_adapter(source.replace('session=session','session=session, post_process_mask=True'),'/private/changed.py')
    assert alpha_cache.call_identity(first)!=alpha_cache.call_identity(changed)


def test_unknown_or_captured_call_state_bypasses_identity():
    value=object()
    def captured():return value
    assert alpha_cache.call_identity(captured) is None
    assert alpha_cache.call_identity(object()) is None


def test_python_namespace_is_explicit(monkeypatch):
    function=compiled_adapter('def adapter():\n    return 1\n','adapter.py')
    first=alpha_cache.call_identity(function)
    monkeypatch.setattr(alpha_cache,'sys',SimpleNamespace(implementation=SimpleNamespace(cache_tag='other-python'),version_info=(9,9,9)))
    assert alpha_cache.call_identity(function)!=first


def test_code_identity_is_stable_in_fresh_process():
    env=dict(os.environ,PYTHONPATH=str(Path(prep.__file__).resolve().parent.parent),PYTHONDONTWRITEBYTECODE='1')
    script='import json;from stillstage import alpha_cache,prep;print(json.dumps(alpha_cache.call_identity(prep.best_alpha),sort_keys=True))'
    fresh=json.loads(subprocess.check_output([sys.executable,'-c',script],env=env,text=True))
    assert fresh is not None and fresh==alpha_cache.call_identity(prep.best_alpha)


def test_changed_remove_call_misses_but_retains_legacy_entry(tmp_path,monkeypatch):
    source=tmp_path/'source.png';image=Image.new('RGB',(30,20));image.save(source)
    model=tmp_path/'model.onnx';model.write_bytes(b'mocked-model')
    inner=SimpleNamespace(_model_path=str(model),get_providers=lambda:['CPUExecutionProvider'],get_provider_options=lambda:{})
    session=SimpleNamespace(model_name='mock',inner_session=inner)
    calls=[]
    def remove(src,session=None,post_process_mask=False):
        calls.append(post_process_mask)
        alpha=np.zeros((20,30),np.uint8);alpha[5:15,5:15]=200 if post_process_mask else 255
        return Image.fromarray(np.dstack([np.asarray(src),alpha]))
    monkeypatch.setitem(sys.modules,'rembg',SimpleNamespace(remove=remove))
    context=alpha_cache.context(source,image,{},prep.matting_provenance(session))
    assert context['schema']==3
    cache=tmp_path/'cache'
    legacy=dict(context,schema=2,model=alpha_cache.model_identity(session))
    alpha_cache.cached_alpha(cache,legacy,lambda:np.zeros((20,30),np.uint8),image.size)
    legacy_file=next(cache.glob('*.npz'));legacy_bytes=legacy_file.read_bytes()
    first=prep.best_alpha(image,[session],alpha_cache_dir=cache,cache_context=context)[0]
    prep.best_alpha(image,[session],alpha_cache_dir=cache,cache_context=context)
    assert calls==[False] and first.max()==255
    # Compile a private copy, never edit installed helpers or the source file.
    namespace=dict(prep.__dict__)
    changed=inspect.getsource(prep.best_alpha).replace('remove(src, session=sess)', 'remove(src, session=sess, post_process_mask=True)')
    exec(compile(changed,str(tmp_path/'private-prep.py'),'exec'),namespace)
    changed_function=namespace['best_alpha']
    second=changed_function(image,[session],alpha_cache_dir=cache,cache_context=context)[0]
    changed_function(image,[session],alpha_cache_dir=cache,cache_context=context)
    assert calls==[False,True] and second.max()==200
    assert legacy_file.read_bytes()==legacy_bytes and len(list(cache.glob('*.npz')))==3


def test_downstream_only_private_copy_keeps_adapter_identity(tmp_path):
    # Full private source copy with a downstream-only fill change and shifted lines.
    text=Path(prep.__file__).read_text().replace('FILL_SCALE = 1.0', 'FILL_SCALE = 0.9')
    namespace={'__name__':'stillstage.private_prep','__package__':'stillstage'}
    exec(compile('\n'*20+text,str(tmp_path/'private-prep.py'),'exec'),namespace)
    assert namespace['FILL_SCALE']==.9
    assert alpha_cache.call_identity(namespace['best_alpha'])==alpha_cache.call_identity(prep.best_alpha)


def test_identity_ignores_immutable_reference_counts():
    before=alpha_cache.call_identity(prep.best_alpha)
    assert before is not None
    retained=[]
    def retain(code):
        retained.extend([code.co_code,code.co_names,code.co_varnames,code.co_freevars,
                         code.co_cellvars,code.co_consts])
        for item in code.co_consts:
            if isinstance(item,type(code)):
                retain(item)
    retain(prep.best_alpha.__code__)
    assert retained and alpha_cache.call_identity(prep.best_alpha)==before


def test_typed_constants_and_frozensets_are_hashseed_independent():
    # Compiled set literals include frozenset constants; defaults exercise the
    # immutable values that normal JSON cannot represent distinctly/safely.
    source="def adapter(src, session, default=(None, True, 1, -0.0, 1+2j, b'x')):\n    return (Ellipsis, {3, 1, 2}, ('text',))\n"
    function=compiled_adapter(source,'adapter.py')
    first=alpha_cache.call_identity(function)
    assert first and first['format']=='code-values-v1'
    alternate=compiled_adapter(source.replace('-0.0','0.0'),'adapter.py')
    assert alpha_cache.call_identity(alternate)!=first
    script=('import json;from stillstage import alpha_cache;namespace={};'
            'exec(compile('+repr(source)+',"adapter.py","exec"),namespace);'
            'print(json.dumps(alpha_cache.call_identity(namespace["adapter"]),sort_keys=True))')
    for seed in ('1','101'):
        env=dict(os.environ,PYTHONPATH=str(Path(prep.__file__).resolve().parent.parent),
                 PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED=seed)
        assert json.loads(subprocess.check_output([sys.executable,'-c',script],env=env,text=True))==first


def test_mutable_or_unknown_default_bypasses_cache_identity():
    function=compiled_adapter('def adapter(default=None):\n    return default\n','adapter.py')
    function.__defaults__=({},)
    assert alpha_cache.call_identity(function) is None
    function.__defaults__=(object(),)
    assert alpha_cache.call_identity(function) is None


def test_slice_constants_are_supported_and_distinct():
    # Python3.14 folds multidimensional slice literals into code constants.
    function=compiled_adapter('def adapter(image, selection=None):\n    return image[:, :, 3]\n','adapter.py')
    first=alpha_cache.call_identity(function)
    assert first is not None
    function.__defaults__=(slice(None,12,-1),)
    second=alpha_cache.call_identity(function)
    assert second is not None and second!=first
    function.__defaults__=(slice(None,12,1),)
    assert alpha_cache.call_identity(function)!=second
