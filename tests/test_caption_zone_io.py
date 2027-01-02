"""Tiny neutral captured-file diagnostics, no preparation or rendering."""
import hashlib,json,os
from pathlib import Path
import pytest
from PIL import Image
from stillstage.caption_zone_io import analyze_caption_zones


def fixture(tmp_path):
    layers=tmp_path/'layers';layers.mkdir()
    source=tmp_path/'source.png';Image.new('RGB',(4,4),'white').save(source)
    Image.new('RGB',(4,4),'gray').save(layers/'plate.png')
    actor=layers/'actor.png';Image.new('RGBA',(4,4),(0,0,0,255)).save(actor)
    scene={'W':4,'H':4,'source':str(source),'actors':[{'png':str(actor),'bbox':[0,0,4,4],'base':[2,4],'prop':True}]}
    (layers/'scene.json').write_text(json.dumps(scene))
    spec=tmp_path/'shots.json';data={'shots':[{'name':'neutral','src':'source.png','frames':3,
        'caption_protection':{'coverage':'partial','regions':[{'id':'hand','rect':[0,0,2,2]}]}}]}
    spec.write_text(json.dumps(data));return spec,layers,data,scene


def test_observed_binding_and_no_input_writes(tmp_path):
    spec,layers,_,_=fixture(tmp_path)
    before={str(p):p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    result=analyze_caption_zones(spec,'neutral',layers=layers)
    assert result['selection_scope']=='author_selected_layers_not_verified_final_cut'
    assert result['diagnostics']['coverage']=='partial'
    assert result['diagnostics']['regions'][0]['suggestion']['accepted'] is False
    assert result['observed']['source_sha256']==hashlib.sha256((tmp_path/'source.png').read_bytes()).hexdigest()
    assert before=={str(p):p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    json.dumps(result,allow_nan=False)


@pytest.mark.parametrize('fault',['name','duplicate','kind','source','window','relative','owner','scene_sha','source_sha','layer_size'])
def test_refusals_before_usable_report(tmp_path,fault):
    spec,layers,data,scene=fixture(tmp_path)
    if fault=='name':data['shots'][0]['name']='other'
    elif fault=='duplicate':data['shots']*=2
    elif fault=='kind':data['shots'][0]['kind']='clip'
    elif fault=='source':Image.new('RGB',(4,4),'red').save(tmp_path/'other.png');scene['source']=str(tmp_path/'other.png')
    elif fault=='window':data['shots'][0]['caption_protection']['regions'][0]['frames']=[0,4]
    elif fault=='relative':scene['actors'][0]['png']='actor.png'
    elif fault=='owner':data['shots'][0]['caption_protection']['regions'][0]['owner']={'actor_index':0,'layer_sha256':'a'*64,'bbox':[0,0,4,4],'base':[2,4]}
    elif fault=='scene_sha':data['shots'][0]['caption_protection']['prepared_scene_sha256']='a'*64
    elif fault=='source_sha':data['shots'][0]['caption_protection']['source_sha256']='a'*64
    elif fault=='layer_size':Image.new('RGBA',(2,2)).save(layers/'actor.png')
    spec.write_text(json.dumps(data));(layers/'scene.json').write_text(json.dumps(scene))
    with pytest.raises(ValueError):analyze_caption_zones(spec,'neutral',layers=layers)


def test_external_regions_and_conflict(tmp_path):
    spec,layers,data,_=fixture(tmp_path);regions=tmp_path/'regions.json';regions.write_text(json.dumps({'regions':[{'id':'zone','rect':[0,0,1,1]}]}))
    with pytest.raises(ValueError):analyze_caption_zones(spec,'neutral',layers=layers,regions_path=regions)
    del data['shots'][0]['caption_protection'];spec.write_text(json.dumps(data))
    result=analyze_caption_zones(spec,'neutral',layers=layers,regions_path=regions)
    assert result['diagnostics']['coverage']=='unknown'


def test_fifo_refused_without_blocking(tmp_path):
    spec,layers,_,_=fixture(tmp_path);spec.unlink();os.mkfifo(spec)
    with pytest.raises(ValueError):analyze_caption_zones(spec,'neutral',layers=layers)


@pytest.mark.parametrize('cap',['JSON_BYTES','IMAGE_BYTES','MAX_PIXELS','MAX_ACTORS','MAX_REGIONS','WORKING_BYTES'])
def test_limits_refuse(tmp_path,monkeypatch,cap):
    from stillstage import caption_zone_io as io
    spec,layers,_,_=fixture(tmp_path);monkeypatch.setattr(io,cap,0)
    with pytest.raises(ValueError):analyze_caption_zones(spec,'neutral',layers=layers)


def test_mutation_after_analysis_is_refused(tmp_path,monkeypatch):
    from stillstage import caption_zone_io as io
    spec,layers,_,_=fixture(tmp_path);original=io.analyze_zones
    def changed(*a,**kw):
        result=original(*a,**kw);Image.new('RGBA',(4,4),(0,0,0,128)).save(layers/'actor.png');return result
    monkeypatch.setattr(io,'analyze_zones',changed)
    with pytest.raises(ValueError,match='changed'):analyze_caption_zones(spec,'neutral',layers=layers)


def test_decode_uses_only_captured_bytes(tmp_path,monkeypatch):
    from stillstage import caption_zone_io as io
    spec,layers,_,_=fixture(tmp_path);original=io.Image.open;seen=[]
    def opened(value,*a,**kw):
        assert isinstance(value,io.io.BytesIO)
        seen.append(value.getvalue());return original(value,*a,**kw)
    monkeypatch.setattr(io.Image,'open',opened)
    result=analyze_caption_zones(spec,'neutral',layers=layers)
    assert (layers/'actor.png').read_bytes() in seen
    assert result['observed']['actors'][0]['layer_sha256']==hashlib.sha256((layers/'actor.png').read_bytes()).hexdigest()


def test_growth_after_fstat_cannot_escape_bounded_read(tmp_path,monkeypatch):
    from stillstage import caption_zone_io as io
    path=tmp_path/'tiny.json';path.write_bytes(b'{}');original=io.os.fdopen
    class Growing:
        def __init__(self,stream):self.stream=stream
        def __enter__(self):return self
        def __exit__(self,*a):self.stream.close()
        def fileno(self):return self.stream.fileno()
        def read(self,n):
            with open(path,'ab') as other:other.write(b'x'*100)
            assert n==5
            return self.stream.read(n)
    monkeypatch.setattr(io.os,'fdopen',lambda *a,**kw:Growing(original(*a,**kw)))
    with pytest.raises(ValueError,match='limit'):io._Capture().read(path,4)


def test_replaced_layers_directory_refused(tmp_path,monkeypatch):
    from stillstage import caption_zone_io as io
    spec,layers,_,_=fixture(tmp_path);original=io.analyze_zones
    def replaced(*a,**kw):
        result=original(*a,**kw);layers.rename(tmp_path/'old-layers');layers.mkdir();return result
    monkeypatch.setattr(io,'analyze_zones',replaced)
    with pytest.raises((ValueError,OSError)):analyze_caption_zones(spec,'neutral',layers=layers)


def test_source_symlink_is_controlled_refusal(tmp_path):
    spec,layers,data,_=fixture(tmp_path);alias=tmp_path/'alias.png';alias.symlink_to(tmp_path/'source.png')
    data['shots'][0]['src']='alias.png';spec.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='nonsymlink'):analyze_caption_zones(spec,'neutral',layers=layers)


@pytest.mark.parametrize('alpha',[65534,65535])
def test_native_sixteen_bit_rgba_refused_before_pillow_coercion(tmp_path,alpha):
    import struct,zlib
    spec,layers,_,_=fixture(tmp_path)
    def chunk(name,data):return struct.pack('>I',len(data))+name+data+struct.pack('>I',zlib.crc32(name+data)&0xffffffff)
    header=struct.pack('>IIBBBBB',4,4,16,6,0,0,0)
    pixel=struct.pack('>HHHH',0,0,0,alpha);raw=(b'\0'+pixel*4)*4
    (layers/'actor.png').write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',header)+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b''))
    with pytest.raises(ValueError,match='IHDR'):analyze_caption_zones(spec,'neutral',layers=layers)


@pytest.mark.parametrize('payload',[b'[]',b'[{"id":"zone","rect":[0,0,1,1]}]',b'{invalid',b'{}',b'{"regions":null}',b'{"regions":{}}'])
def test_external_regions_format_error_shows_required_wrapper(tmp_path,payload):
    spec,layers,data,_=fixture(tmp_path);del data['shots'][0]['caption_protection'];spec.write_text(json.dumps(data))
    external=tmp_path/'external.json';external.write_bytes(payload)
    with pytest.raises(ValueError) as error:analyze_caption_zones(spec,'neutral',layers=layers,regions_path=external)
    assert '--regions' in str(error.value) and '{"regions": [...]}' in str(error.value)
    assert external.read_bytes()==payload


def test_external_object_omitted_coverage_remains_unknown(tmp_path):
    spec,layers,data,_=fixture(tmp_path);del data['shots'][0]['caption_protection'];spec.write_text(json.dumps(data))
    external=tmp_path/'external.json';external.write_text(json.dumps({'regions':[{'id':'zone','rect':[0,0,2,2]}]}))
    result=analyze_caption_zones(spec,'neutral',layers=layers,regions_path=external)
    assert result['diagnostics']['coverage']=='unknown'
    assert result['diagnostics']['regions'][0]['suggestion']['needs_author_acceptance']


@pytest.mark.parametrize('target',['spec','scene'])
def test_generic_json_errors_not_relabelled_external_regions(tmp_path,target):
    spec,layers,_,_=fixture(tmp_path)
    (spec if target=='spec' else layers/'scene.json').write_bytes(b'[]')
    with pytest.raises(ValueError) as error:analyze_caption_zones(spec,'neutral',layers=layers)
    assert '--regions' not in str(error.value)
