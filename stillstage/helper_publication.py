"""Fresh, descriptor-anchored publication of a locating PNG and its JSON sidecar.

Two filenames are not an atomic pair. A crash may leave an incomplete pair;
consumers require both matching artifacts and later invocations refuse overwrite.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import struct
import sys
import zlib

MAX_PNG_BYTES=128*1024**2
MAX_JSON_BYTES=8*1024**2
MAX_PNG_PIXELS=16_777_216


def _png(payload):
    if not isinstance(payload,bytes) or not 0<len(payload)<=MAX_PNG_BYTES or payload[:8]!=b'\x89PNG\r\n\x1a\n':
        raise ValueError('bounded immutable PNG bytes required')
    at=8;first=True;ended=False
    while at<len(payload):
        if at+12>len(payload):raise ValueError('truncated PNG chunk')
        length=struct.unpack('>I',payload[at:at+4])[0];kind=payload[at+4:at+8];end=at+12+length
        if end>len(payload):raise ValueError('truncated PNG chunk')
        body=payload[at+8:at+8+length]
        if zlib.crc32(kind+body)&0xffffffff!=struct.unpack('>I',payload[end-4:end])[0]:raise ValueError('PNG chunk checksum')
        if first:
            if kind!=b'IHDR' or length!=13:raise ValueError('PNG header required')
            width,height=struct.unpack('>II',body[:8])
            if not width or not height or width*height>MAX_PNG_PIXELS:raise ValueError('PNG pixel limit')
            first=False
        if kind==b'IEND':
            if length or end!=len(payload):raise ValueError('PNG end required')
            ended=True
        at=end
    if not ended:raise ValueError('PNG end required')
    # CRC/structure alone does not establish a decodable IDAT stream. Header
    # dimensions and byte cap have already been checked before raster allocation.
    from PIL import Image
    try:
        with Image.open(io.BytesIO(payload)) as image:
            if image.format != 'PNG' or image.size != (width,height):
                raise ValueError('PNG decode dimensions differ')
            image.load()
    except (OSError, SyntaxError, ValueError) as error:
        raise ValueError('PNG raster could not be decoded') from error


def _identity(value):return value.st_dev,value.st_ino


def _related(a,b):
    common=os.path.commonpath((a,b))
    return common==a or common==b


def publish_reveal_map(png_bytes, report, out_path, *, protected_inputs):
    """Exclusive writes/fsync, best-effort inode-owned cleanup, no directories.

    All payload validation/finite JSON serialization precedes output creation.
    Bounds are eligibility checks, not measured memory guarantees. Path/FD checks
    are bounded freshness checks, not atomic hostile-filesystem attestation.
    Cleanup errors are attached to the original exception as cleanup_faults.
    """
    _png(png_bytes)
    if not isinstance(report,dict):raise ValueError('report must be an object')
    png_sha=hashlib.sha256(png_bytes).hexdigest()
    if 'png_sha256' in report and report['png_sha256']!=png_sha:raise ValueError('report PNG hash mismatch')
    try:
        sidecar=json.dumps(dict(report,png_sha256=png_sha),allow_nan=False,sort_keys=True,indent=2).encode('utf-8')+b'\n'
    except (TypeError,ValueError,OverflowError,RecursionError,UnicodeError) as error:
        raise ValueError('finite JSON report required') from error
    if len(sidecar)>MAX_JSON_BYTES:raise ValueError('JSON byte limit')
    out=os.path.abspath(os.fspath(out_path));targets=[out,out+'.json'];parent=os.path.dirname(out)
    protected=[os.path.abspath(os.fspath(p)) for p in protected_inputs]
    for target in targets:
        if any(_related(target,p) or _related(os.path.realpath(target),os.path.realpath(p)) for p in protected):
            raise ValueError('output collides with protected input or ancestor')
        if os.path.lexists(target):raise FileExistsError(target)
    before=os.lstat(parent)
    if not stat.S_ISDIR(before.st_mode):raise ValueError('output parent must be a nonsymlink directory')
    dfd=os.open(parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NONBLOCK|getattr(os,'O_NOFOLLOW',0))
    created={};fds=[];failure=None
    def parent_ok():
        now=os.lstat(parent)
        if not stat.S_ISDIR(now.st_mode) or _identity(now)!=_identity(before) or _identity(os.fstat(dfd))!=_identity(before):
            raise ValueError('output parent identity changed')
    try:
        parent_ok()
        for target,payload in zip(targets,(png_bytes,sidecar)):
            parent_ok();name=os.path.basename(target)
            # Existing hardlinks/symlinks refuse before any file is opened for writing.
            try:os.stat(name,dir_fd=dfd,follow_symlinks=False)
            except FileNotFoundError:pass
            else:raise FileExistsError(target)
            fd=os.open(name,os.O_RDWR|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600,dir_fd=dfd)
            fds.append(fd);created[name]=_identity(os.fstat(fd))
            offset=0
            while offset<len(payload):
                written=os.write(fd,payload[offset:])
                if written<=0:raise OSError('short publication write')
                offset+=written
            os.fsync(fd)
            parent_ok()
            if _identity(os.stat(name,dir_fd=dfd,follow_symlinks=False))!=created[name]:raise ValueError('published pathname replaced')
        parent_ok()
        for target,payload,fd in zip(targets,(png_bytes,sidecar),fds):
            name=os.path.basename(target);info=os.stat(name,dir_fd=dfd,follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode) or _identity(info)!=created[name] or info.st_size!=len(payload):raise ValueError('published file changed')
            os.lseek(fd,0,os.SEEK_SET);digest=hashlib.sha256()
            remaining=len(payload)+1
            read_bytes=0
            while remaining:
                block=os.read(fd,min(remaining,1024*1024))
                if not block:break
                read_bytes+=len(block);remaining-=len(block)
                if read_bytes>len(payload):raise ValueError('published bytes grew during readback')
                digest.update(block)
            if read_bytes!=len(payload):raise ValueError('published bytes truncated during readback')
            if digest.digest()!=hashlib.sha256(payload).digest():raise ValueError('published bytes changed')
        parent_ok()
        return {'png':out,'json':out+'.json','png_sha256':png_sha,'json_sha256':hashlib.sha256(sidecar).hexdigest(),
                'pair_atomic':False,'publication':'fresh_exclusive_pair_consumers_require_both'}
    except BaseException as error:
        failure=error
        faults=[]
        for name,identity in created.items():
            try:
                current=os.stat(name,dir_fd=dfd,follow_symlinks=False)
                if _identity(current)==identity and stat.S_ISREG(current.st_mode):os.unlink(name,dir_fd=dfd)
                else:faults.append({'name':name,'reason':'replacement_retained'})
            except FileNotFoundError:pass
            except BaseException as cleanup_error:faults.append({'name':name,'error_type':type(cleanup_error).__name__})
        error.cleanup_faults=faults
        raise
    finally:
        close_faults=[]
        for fd in fds:
            try:os.close(fd)
            except OSError as error:close_faults.append({'operation':'close_file','error_type':type(error).__name__})
        if close_faults and failure is None:
            # No primary exists: retain an explicit close failure and clean only
            # still-proved owned names while the parent anchor remains open.
            failure=OSError('publication file descriptors could not be settled')
            failure.cleanup_faults=[]
            for name,identity in created.items():
                try:
                    current=os.stat(name,dir_fd=dfd,follow_symlinks=False)
                    if _identity(current)==identity and stat.S_ISREG(current.st_mode):os.unlink(name,dir_fd=dfd)
                    else:close_faults.append({'name':name,'reason':'replacement_retained'})
                except FileNotFoundError:pass
                except OSError as error:close_faults.append({'name':name,'error_type':type(error).__name__})
        try:os.close(dfd)
        except OSError as error:
            close_faults.append({'operation':'close_parent','error_type':type(error).__name__})
            if failure is None:
                failure=OSError('publication parent descriptor could not be settled')
                failure.cleanup_faults=[]
        if close_faults:
            failure.cleanup_faults.extend(close_faults)
            # Preserve a pending primary exception, rather than replace it.
            if not sys.exc_info()[0]:raise failure
