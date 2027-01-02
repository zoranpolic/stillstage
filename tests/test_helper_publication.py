import io,json
from pathlib import Path
import pytest
from PIL import Image
from stillstage import helper_publication as m


def png():
 stream=io.BytesIO();Image.new('RGB',(2,2),'white').save(stream,format='PNG');return stream.getvalue()


def test_fresh_pair_and_hashes(tmp_path):
 out=tmp_path/'map.png';report={'scope':'guide'}
 r=m.publish_reveal_map(png(),report,out,protected_inputs=[])
 assert r['png']==str(out) and r['json']==str(out)+'.json'
 assert json.loads(Path(r['json']).read_text())['png_sha256']==r['png_sha256']
 assert report=={'scope':'guide'}


@pytest.mark.parametrize('suffix',['','.json'])
def test_existing_pair_member_refused(tmp_path,suffix):
 out=tmp_path/'map.png';existing=Path(str(out)+suffix);existing.write_bytes(b'keep')
 with pytest.raises((ValueError,FileExistsError)):m.publish_reveal_map(png(),{},out,protected_inputs=[])
 assert existing.read_bytes()==b'keep'


def test_dangling_symlink_refused(tmp_path):
 out=tmp_path/'map.png';out.symlink_to(tmp_path/'absent')
 with pytest.raises((ValueError,FileExistsError)):m.publish_reveal_map(png(),{},out,protected_inputs=[])
 assert out.is_symlink()


def test_protected_directory_and_file_aliases(tmp_path):
 out=tmp_path/'map.png';source=tmp_path/'source';source.write_bytes(b'source')
 with pytest.raises(ValueError):m.publish_reveal_map(png(),{},out,protected_inputs=[tmp_path])
 with pytest.raises(ValueError):m.publish_reveal_map(png(),{},source,protected_inputs=[source])
 assert not out.exists() and source.read_bytes()==b'source'


def test_nonfinite_json_before_writes(tmp_path):
 out=tmp_path/'map.png'
 with pytest.raises(ValueError):m.publish_reveal_map(png(),{'bad':float('nan')},out,protected_inputs=[])
 assert list(tmp_path.iterdir())==[]


def test_second_file_failure_removes_only_owned_first(tmp_path,monkeypatch):
 original=m.os.open;out=tmp_path/'map.png'
 def fail(path,*a,**kw):
  if path=='map.png.json':raise OSError('second failure')
  return original(path,*a,**kw)
 monkeypatch.setattr(m.os,'open',fail)
 with pytest.raises(OSError,match='second failure'):m.publish_reveal_map(png(),{},out,protected_inputs=[])
 assert list(tmp_path.iterdir())==[]


def test_existing_hardlink_refuses_without_changing_source(tmp_path):
 source=tmp_path/'source';source.write_bytes(b'keep');out=tmp_path/'map.png';out.hardlink_to(source)
 with pytest.raises((ValueError,FileExistsError)):m.publish_reveal_map(png(),{},out,protected_inputs=[source])
 assert source.read_bytes()==b'keep' and out.read_bytes()==b'keep'


def test_parent_replacement_preserves_replacement_paths(tmp_path,monkeypatch):
 parent=tmp_path/'parent';parent.mkdir();out=parent/'map.png';original=m.os.write;called=[]
 def replaced(fd,data):
  result=original(fd,data)
  if not called:
   called.append(True);parent.rename(tmp_path/'old-parent');parent.mkdir();(parent/'map.png').write_bytes(b'replacement')
  return result
 monkeypatch.setattr(m.os,'write',replaced)
 with pytest.raises(ValueError,match='parent identity'):m.publish_reveal_map(png(),{},out,protected_inputs=[])
 assert out.read_bytes()==b'replacement'
 assert list((tmp_path/'old-parent').iterdir())==[]


def test_cleanup_retains_replaced_inode_and_primary(tmp_path,monkeypatch):
 original=m.os.open;out=tmp_path/'map.png'
 def fail(path,*a,**kw):
  if path=='map.png.json':
   out.unlink();out.write_bytes(b'replacement');raise OSError('primary second failure')
  return original(path,*a,**kw)
 monkeypatch.setattr(m.os,'open',fail)
 with pytest.raises(OSError,match='primary second failure') as error:m.publish_reveal_map(png(),{},out,protected_inputs=[])
 assert out.read_bytes()==b'replacement'
 assert error.value.cleanup_faults==[{'name':'map.png','reason':'replacement_retained'}]


def test_parent_required_no_mkdir(tmp_path):
 parent=tmp_path/'absent'
 with pytest.raises(OSError):m.publish_reveal_map(png(),{},parent/'map.png',protected_inputs=[])
 assert not parent.exists()


def test_cleanup_fault_does_not_replace_primary_error(tmp_path,monkeypatch):
 original=m.os.open;out=tmp_path/'map.png'
 def fail(path,*a,**kw):
  if path=='map.png.json':raise OSError('primary write failure')
  return original(path,*a,**kw)
 monkeypatch.setattr(m.os,'open',fail)
 monkeypatch.setattr(m.os,'unlink',lambda *a,**k:(_ for _ in ()).throw(PermissionError('cleanup failure')))
 with pytest.raises(OSError,match='primary write failure') as error:m.publish_reveal_map(png(),{},out,protected_inputs=[])
 assert error.value.cleanup_faults[0]['error_type']=='PermissionError'
 assert out.exists()


@pytest.mark.parametrize('idat',[None,b'not a zlib stream'])
def test_real_png_decode_required_before_creation(tmp_path,idat):
 import struct,zlib
 def chunk(kind,data):return struct.pack('>I',len(data))+kind+data+struct.pack('>I',zlib.crc32(kind+data)&0xffffffff)
 header=struct.pack('>IIBBBBB',2,2,8,2,0,0,0)
 payload=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',header)
 if idat is not None:payload+=chunk(b'IDAT',idat)
 payload+=chunk(b'IEND',b'')
 with pytest.raises(ValueError):m.publish_reveal_map(payload,{},tmp_path/'map.png',protected_inputs=[])
 assert list(tmp_path.iterdir())==[]


def test_growing_readback_is_capped(tmp_path,monkeypatch):
 original=m.os.read;requests=[];out=tmp_path/'map.png'
 def growing(fd,n):
  requests.append(n)
  with out.open('ab') as stream:stream.write(b'x'*100)
  return original(fd,n)
 monkeypatch.setattr(m.os,'read',growing)
 with pytest.raises(ValueError,match='grew'):m.publish_reveal_map(png(),{},out,protected_inputs=[])
 assert sum(requests)<=len(png())+1
 assert not out.exists() and not Path(str(out)+'.json').exists()
