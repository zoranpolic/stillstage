"""Advisory source/report metadata; never reads cache contents, models or weights."""
import hashlib
import os
import re
import stat
from pathlib import Path

MAX_CODE_FILES = 512
MAX_CODE_NAMES = 4096
MAX_CODE_BYTES = 16 * 1024 * 1024
MAX_CACHE_ENTRIES = 10000


MAX_CODE_DEPTH = 16


def _stamp(value):
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)


def _source_bytes(parent, name, remaining):
    before = os.stat(name, dir_fd=parent, follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode):
        raise ValueError('nonregular package source')
    descriptor = os.open(name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=parent)
    with os.fdopen(descriptor, 'rb') as stream:
        opened = os.fstat(stream.fileno())
        if not stat.S_ISREG(opened.st_mode):
            raise ValueError('nonregular package source descriptor')
        payload = stream.read(remaining + 1)
        ended = os.fstat(stream.fileno())
    after = os.stat(name, dir_fd=parent, follow_symlinks=False)
    if not _stamp(before) == _stamp(opened) == _stamp(ended) == _stamp(after):
        raise ValueError('package source changed while reading')
    if len(payload) > remaining:
        raise ValueError('package byte limit')
    return payload


def code_snapshot():
    """Descriptor-anchored bounded source snapshot, not loaded-code attestation."""
    root_fd = None
    try:
        root = Path(__file__).parent
        root_before = root.lstat()
        if not stat.S_ISDIR(root_before.st_mode):
            raise ValueError('nonregular package directory')
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK
        root_fd = os.open(root, flags)
        if _stamp(root_before) != _stamp(os.fstat(root_fd)):
            raise ValueError('package root changed')
        modules, budget = {}, {'bytes':0, 'names':1}
        def visit(descriptor, relative, depth):
            if depth > MAX_CODE_DEPTH:
                raise ValueError('package depth limit')
            directory_before = os.fstat(descriptor)
            with os.scandir(descriptor) as entries:
                for entry in entries:
                    budget['names'] += 1
                    if budget['names'] > MAX_CODE_NAMES:
                        raise ValueError('package name limit')
                    info = os.stat(entry.name, dir_fd=descriptor, follow_symlinks=False)
                    if stat.S_ISLNK(info.st_mode):
                        raise ValueError('symlink package entry')
                    name = relative + entry.name
                    if stat.S_ISDIR(info.st_mode) and entry.name != '__pycache__':
                        child = os.open(entry.name, flags, dir_fd=descriptor)
                        try:
                            if _stamp(info) != _stamp(os.fstat(child)):
                                raise ValueError('package child changed before traversal')
                            visit(child, name+'/', depth+1)
                            after = os.stat(entry.name, dir_fd=descriptor, follow_symlinks=False)
                            if _stamp(info) != _stamp(after):
                                raise ValueError('package child replaced during traversal')
                        finally:
                            os.close(child)
                    elif entry.name.endswith('.py'):
                        if len(modules) >= MAX_CODE_FILES:
                            raise ValueError('package file limit')
                        payload = _source_bytes(descriptor, entry.name, MAX_CODE_BYTES-budget['bytes'])
                        budget['bytes'] += len(payload)
                        modules[name] = hashlib.sha256(payload).hexdigest()
            if _stamp(directory_before) != _stamp(os.fstat(descriptor)):
                raise ValueError('package directory changed during traversal')
        visit(root_fd, '', 0)
        if _stamp(root_before) != _stamp(root.lstat()) or not modules:
            raise ValueError('package root changed or empty identity')
        return {'status':'observed','method':'sha256','scope':'recursive on-disk package .py bytes; not loaded code, dependencies or models',
                'modules':dict(sorted(modules.items())),'bytes':budget['bytes']}
    except Exception as error:
        return {'status':'unknown','error_type':type(error).__name__}
    finally:
        if root_fd is not None:
            os.close(root_fd)


def cache_snapshot(directory):
    """Bounded filename/stat counts at root, fill/ and gate/; no content reads."""
    result = {'directory':os.path.abspath(os.fspath(directory)), 'status':'observed', 'scan_complete':True,
              'scope':'filename/stat snapshot; not integrity, hits or predictions; concurrent changes possible',
              'entry_limit':MAX_CACHE_ENTRIES,'scanned_names':0,'groups':{},'errors':[]}
    for group,suffix in [('alpha',''),('fill','fill'),('gate','gate')]:
        path = os.path.join(directory,suffix)
        row = {'entries':0,'bytes':0,'status':'observed'};result['groups'][group] = row
        pattern = r'[0-9a-f]{16}\.json' if group=='gate' else r'[0-9a-f]{64}\.npz'
        started = False
        try:
            if suffix and os.path.islink(path):
                raise ValueError('cache subdirectory symlink')
            with os.scandir(path) as entries:
                started = True
                for entry in entries:
                    if result['scanned_names'] >= MAX_CACHE_ENTRIES:
                        row['status']='partial';result['scan_complete']=False;break
                    result['scanned_names'] += 1
                    if re.fullmatch(pattern,entry.name):
                        info=entry.stat(follow_symlinks=False)
                        if stat.S_ISREG(info.st_mode):
                            row['entries']+=1;row['bytes']+=info.st_size
        except FileNotFoundError:
            row['status']='unknown' if started else 'absent'
            if started:
                result['scan_complete']=False
                result['errors'].append({'group':group,'error_type':'FileNotFoundError'})
        except Exception as error:
            row['status']='unknown';result['scan_complete']=False
            result['errors'].append({'group':group,'error_type':type(error).__name__})
    if not result['scan_complete']:result['status']='partial'
    return result


def begin(spec_bytes,out):
    return {'schema':1,'spec':{'status':'observed','sha256':hashlib.sha256(spec_bytes).hexdigest(),'bytes':len(spec_bytes),
                            'scope':'complete bytes parsed, before limiting/path normalization'},
            'code':code_snapshot(), 'cache_directory':os.path.abspath(os.environ.get('STILLSTAGE_ALPHA_CACHE_DIR') or os.path.join(out,'matting'))}


def finish(snapshot):
    result=dict(snapshot);after=code_snapshot()
    if after!=snapshot['code']:
        result['code']={'status':'changed_or_unknown','initial':snapshot['code'],'final':after}
    result['alpha_cache']=cache_snapshot(snapshot['cache_directory']);result.pop('cache_directory',None)
    return result
