import json
import pytest
from stillstage.watch import watch, fingerprint


def fixture(tmp):
    image = tmp / 'a.png'; image.write_bytes(b'aa')
    spec = tmp / 'shots.json'
    spec.write_text(json.dumps({'shots':[{'src':'a.png','frames':24}]}))
    return spec, image


def test_serial_debounce_content_and_outputs(tmp_path):
    spec, image = fixture(tmp_path)
    now=[0]; builds=[]
    def sleep(n):
        now[0]+=n
        if now[0] == 3: image.write_bytes(b'bb')
        if now[0] == 4: image.write_bytes(b'cc')
    def build(*a, **kw):
        builds.append((a,kw))
        (__import__('pathlib').Path(a[1])/'first-cut.mp4').write_bytes(b'own output')
    watch(spec, clock=lambda:now[0], sleep=sleep, builder=build, report=lambda x:None, max_polls=8)
    assert len(builds)==2
    assert builds[0][0][1]!=builds[1][0][1]
    assert builds[0][1]=={'backend':'local','res':540}


def test_invalid_then_recovers(tmp_path):
    spec,image=fixture(tmp_path); spec.write_text('{')
    reports=[]; builds=[]; now=[0]
    def sleep(n):
        now[0]+=n
        if now[0]==2: spec.write_text(json.dumps({'shots':[{'src':'a.png','frames':24}]}))
    watch(spec,clock=lambda:now[0],sleep=sleep,builder=lambda *a,**kw:builds.append(a),report=reports.append,max_polls=5)
    assert len(builds)==1
    assert sum(s.startswith('Waiting') for s in reports)==1


def test_masks_and_same_size_changes(tmp_path):
    spec,image=fixture(tmp_path)
    mask=tmp_path/'mask.png';mask.write_bytes(b'00')
    data=json.loads(spec.read_text());data['shots'][0]['overrides']={'retain_background_mask':'mask.png'};spec.write_text(json.dumps(data))
    first=fingerprint(spec,tmp_path/'out');mask.write_bytes(b'11')
    assert fingerprint(spec,tmp_path/'out')!=first
    mask.unlink()
    with pytest.raises(OSError):fingerprint(spec,tmp_path/'out')


def test_failure_no_spin_and_interrupt(tmp_path):
    spec,image=fixture(tmp_path);calls=[];messages=[]
    def build(*a,**kw):calls.append(a);raise RuntimeError('test')
    watch(spec,debounce=0,builder=build,sleep=lambda n:None,report=messages.append,max_polls=5)
    assert len(calls)==1
    def stop(n):raise KeyboardInterrupt
    watch(spec,builder=build,sleep=stop,report=messages.append)
    assert messages[-1]=='Watch stopped.'


def test_streaming_hash_same_timestamp_and_size(tmp_path, monkeypatch):
    import os
    from pathlib import Path
    spec, image = fixture(tmp_path)
    image.write_bytes(b'a' * (2 * 1024 * 1024 + 3))
    metadata = image.stat()
    first = fingerprint(spec, tmp_path / 'out')
    original = Path.open
    reads = []
    class Stream:
        def __init__(self, stream): self.stream = stream
        def __enter__(self): return self
        def __exit__(self, *args): self.stream.close()
        def read(self, size):
            reads.append(size)
            assert 0 < size <= 1024 * 1024
            return self.stream.read(size)
    def opened(path, mode='r', *args, **kwargs):
        stream = original(path, mode, *args, **kwargs)
        return Stream(stream) if mode == 'rb' else stream
    image.write_bytes(b'b' * image.stat().st_size)
    os.utime(image, ns=(metadata.st_atime_ns, metadata.st_mtime_ns))
    monkeypatch.setattr(Path, 'open', opened)
    assert fingerprint(spec, tmp_path / 'out') != first
    assert reads


def test_spec_inside_output_rejected_even_with_external_source(tmp_path):
    spec, image = fixture(tmp_path)
    directory = tmp_path / 'out'; directory.mkdir()
    internal = directory / 'shots.json'
    internal.write_text(json.dumps({'shots':[{'src':str(image),'frames':24}]}))
    with pytest.raises(ValueError, match='watched spec'):
        fingerprint(internal, directory)


def test_mutation_during_builder_marks_stale_and_rebuilds_serially(tmp_path):
    spec, image = fixture(tmp_path)
    calls=[]; messages=[]; active=[False]
    def build(*args, **kwargs):
        assert not active[0]
        active[0] = True
        calls.append(args)
        if len(calls)==1: image.write_bytes(b'bb')
        active[0] = False
    watch(spec, debounce=0, builder=build, sleep=lambda n:None,
          report=messages.append, max_polls=4)
    assert len(calls)==2
    assert sum(s.startswith('Preview STALE') for s in messages)==1
    assert sum(s.startswith('Preview completed') for s in messages)==1


def rig_asset_fixture(tmp_path, asset):
    directory = tmp_path / 'rig'
    directory.mkdir()
    manifest = directory / 'manifest.json'
    manifest.write_text(json.dumps({'schema': 'stillstage-rig/v1',
                                   'assets': [{'id': 'mouth', 'path': asset}]}))
    spec = tmp_path / 'shots.json'
    spec.write_text(json.dumps({'shots': [{'kind': 'rig', 'frames': 24,
                                          'manifest': 'rig/manifest.json'}]}))
    return spec


def test_rig_asset_bytes_trigger_preview_rebuild(tmp_path):
    spec = rig_asset_fixture(tmp_path, 'mouth.png')
    asset = tmp_path / 'rig' / 'mouth.png'
    asset.write_bytes(b'aa')
    first = fingerprint(spec, tmp_path / 'out')
    calls = []
    def build(*args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            asset.write_bytes(b'bb')
    watch(spec, debounce=0, builder=build, sleep=lambda n: None,
          report=lambda message: None, max_polls=3)
    assert len(calls) == 2
    assert fingerprint(spec, tmp_path / 'out') != first


def test_rig_asset_inside_output_rejected(tmp_path):
    output = tmp_path / 'out'
    output.mkdir()
    (output / 'mouth.png').write_bytes(b'aa')
    spec = rig_asset_fixture(tmp_path, '../out/mouth.png')
    with pytest.raises(ValueError, match='watched inputs'):
        fingerprint(spec, output)
