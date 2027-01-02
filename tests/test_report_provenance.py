"""Source and cache metadata only, no model/array/media work."""
import hashlib
import json
from pathlib import Path
import pytest
from stillstage import cut,provenance


def test_parsed_bytes_not_later_source_rehash(tmp_path):
    path=tmp_path/'shots.json';payload=b'{\r\n"shots": [], "title": {"text":"Test"}}\r\n';path.write_bytes(payload)
    captured={};spec=cut.load_spec(path,provenance=captured);path.write_text('{"shots":[]}')
    row=provenance.begin(captured['spec_bytes'],str(tmp_path/'out'))
    assert spec['title']['text']=='Test' and row['spec']['sha256']==hashlib.sha256(payload).hexdigest()
    assert row['spec']['sha256']!=hashlib.sha256(path.read_bytes()).hexdigest()


def test_bom_keeps_original_text_json_refusal(tmp_path):
    path=tmp_path/'shots.json';path.write_bytes(b'\xef\xbb\xbf{"shots":[]}')
    with pytest.raises(json.JSONDecodeError):cut.load_spec(path)


def test_recursive_package_source_change_and_limits(tmp_path,monkeypatch):
    (tmp_path/'__init__.py').write_text('# root');(tmp_path/'rig').mkdir();(tmp_path/'rig/render.py').write_text('# nested')
    monkeypatch.setattr(provenance,'__file__',str(tmp_path/'provenance.py'))
    initial=provenance.begin(b'{}',str(tmp_path/'out'))
    assert set(initial['code']['modules'])=={'__init__.py','rig/render.py'}
    (tmp_path/'rig/render.py').write_text('# changed')
    result=provenance.finish(initial)
    assert result['code']['status']=='changed_or_unknown'
    monkeypatch.setattr(provenance,'MAX_CODE_FILES',1)
    assert provenance.code_snapshot()['status']=='unknown'


def test_counts_metadata_only_and_not_prediction_claim(tmp_path,monkeypatch):
    (tmp_path/('a'*64+'.npz')).write_bytes(b'not-an-array');(tmp_path/'fill').mkdir();(tmp_path/'gate').mkdir()
    (tmp_path/'fill'/('b'*64+'.npz')).write_bytes(b'fill');(tmp_path/'gate'/('c'*16+'.json')).write_bytes(b'not-json')
    (tmp_path/'bad.npz').write_bytes(b'ignored');(tmp_path/('d'*64+'.npz')).symlink_to(tmp_path/'bad.npz')
    monkeypatch.setattr(Path,'open',lambda *a,**k:pytest.fail('metadata must not read content'))
    row=provenance.cache_snapshot(tmp_path)
    assert [row['groups'][n]['entries'] for n in ('alpha','fill','gate')]==[1,1,1]
    assert row['scan_complete'] and 'not integrity, hits or predictions' in row['scope']


def test_cache_bound_and_absence(tmp_path,monkeypatch):
    assert provenance.cache_snapshot(tmp_path/'absent')['groups']['alpha']['status']=='absent'
    for n in range(5):(tmp_path/str(n)).touch()
    monkeypatch.setattr(provenance,'MAX_CACHE_ENTRIES',2)
    row=provenance.cache_snapshot(tmp_path)
    assert row['scanned_names']==2 and not row['scan_complete'] and row['status']=='partial'


def test_code_errors_are_unknown(tmp_path,monkeypatch):
    monkeypatch.setattr(provenance.os,'scandir',lambda *a,**k:(_ for _ in ()).throw(OSError('secret details')))
    row=provenance.code_snapshot()
    assert row=={'status':'unknown','error_type':'OSError'}


def test_fake_cut_reports_actual_parsed_spec_before_limit(tmp_path,monkeypatch):
    from test_font_report import test_cut_advisory_indices_before_first_font_use_and_qa
    test_cut_advisory_indices_before_first_font_use_and_qa(tmp_path,monkeypatch,None)
    report=json.loads((tmp_path/'out/report.json').read_text())
    row=report['provenance']
    assert row['spec']['sha256']==hashlib.sha256((tmp_path/'shots.json').read_bytes()).hexdigest()
    assert row['code']['status']=='observed' and 'rig/loader.py' in row['code']['modules']
    assert row['alpha_cache']['directory']==str(tmp_path/'out/matting')
    assert report['shots']==1  # digest is original whole spec, not this limited derived shot list


def test_provenance_failure_does_not_fail_finished_fake_cut(tmp_path,monkeypatch):
    from test_font_report import test_cut_advisory_indices_before_first_font_use_and_qa
    def broken(*a):raise OSError('private diagnostic details')
    monkeypatch.setattr(provenance,'finish',broken)
    test_cut_advisory_indices_before_first_font_use_and_qa(tmp_path,monkeypatch,None)
    report=json.loads((tmp_path/'out/report.json').read_text())
    assert report['clock_ok'] and report['provenance']=={'schema':1,'status':'unknown','error_type':'OSError'}



def test_package_fifo_never_opened(tmp_path,monkeypatch):
    import os
    fifo=tmp_path/'blocked.py';os.mkfifo(fifo)
    monkeypatch.setattr(provenance,'__file__',str(tmp_path/'provenance.py'))
    original=provenance.os.open
    def refuse(path,*a,**kw):
        if Path(path)==fifo:pytest.fail('FIFO reached open')
        return original(path,*a,**kw)
    monkeypatch.setattr(provenance.os,'open',refuse)
    assert provenance.code_snapshot()=={'status':'unknown','error_type':'ValueError'}


def test_regular_to_fifo_race_uses_nonblocking_descriptor(tmp_path,monkeypatch):
    import os
    source=tmp_path/'source.py';source.write_bytes(b'old')
    monkeypatch.setattr(provenance,'__file__',str(tmp_path/'provenance.py'))
    original=provenance.os.open;flags=[]
    def swap(path,flag,*a,**kw):
        if Path(path).name==source.name:
            flags.append(flag);source.unlink();os.mkfifo(source)
        return original(path,flag,*a,**kw)
    monkeypatch.setattr(provenance.os,'open',swap)
    assert provenance.code_snapshot()=={'status':'unknown','error_type':'ValueError'}
    assert flags and flags[0]&os.O_NONBLOCK



def test_directory_replacement_after_open_cannot_escape_root(tmp_path,monkeypatch):
    package=tmp_path/'package';package.mkdir();inner=package/'inner';inner.mkdir()
    (inner/'local.py').write_text('# local')
    outside=tmp_path/'outside';outside.mkdir();(outside/'external.py').write_text('# private outside')
    monkeypatch.setattr(provenance,'__file__',str(package/'provenance.py'))
    old_inode=inner.stat().st_ino;real=provenance.os.scandir;swapped=[]
    def swap(fd):
        if isinstance(fd,int) and provenance.os.fstat(fd).st_ino==old_inode and not swapped:
            inner.rename(tmp_path/'retained-original');inner.symlink_to(outside,target_is_directory=True);swapped.append(True)
        return real(fd)
    monkeypatch.setattr(provenance.os,'scandir',swap)
    row=provenance.code_snapshot()
    assert swapped and row['status']=='unknown' and 'modules' not in row
