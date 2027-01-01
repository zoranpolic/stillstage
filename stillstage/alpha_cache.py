"""Optional model-alpha cache, independent of fill, framing and actor-layer products."""
import hashlib
from functools import lru_cache
import json
import struct
import os
import platform
import re
import stat
import sys
from types import CodeType, FunctionType
from pathlib import Path
import tempfile
import time
import zipfile

import numpy as np


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


@lru_cache(maxsize=32)
def _model_digest(path, signature):
    # Stat signature invalidates memoized file hashing; large model files are not reread per still.
    return file_digest(path)


def model_identity(session):
    """Bind actual local model bytes; unknown sessions safely bypass caching.

    Never call download_models here: cache inspection must not fetch a model.
    """
    inner = getattr(session, 'inner_session', None)
    name = getattr(session, 'model_name', None)
    path = getattr(inner, '_model_path', None)
    if not path or not Path(path).is_file() or inner is None:
        return None
    stat = Path(path).stat()
    signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    model_hash = _model_digest(str(Path(path).resolve()), signature)
    options = getattr(inner, 'get_session_options', lambda: None)()
    execution = {}
    for key in ('execution_mode', 'intra_op_num_threads', 'inter_op_num_threads',
                'graph_optimization_level', 'enable_mem_pattern', 'enable_cpu_mem_arena',
                'use_deterministic_compute'):
        value = getattr(options, key, None)
        execution[key] = value if value is None or type(value) in (int, bool, str) else str(value)
    return {'platform': {'system': platform.system(), 'machine': platform.machine(),
                         'cpu_count': os.cpu_count()}, 'session_options': execution,
            'class': type(session).__module__ + '.' + type(session).__qualname__,
            'name': name, 'model_sha256': model_hash,
            'providers': inner.get_providers(),
            'provider_options': inner.get_provider_options()}



def call_identity(function):
    """Fingerprint the loaded adapter code, including its nested remove call.

    Canonical values exclude paths/debug lines and object-reference bookkeeping,
    while retaining executable fields/constants. Python's cache tag/version
    namespaces the interpreter-specific code format.
    Unknown callables or captured state bypass caching rather than guessing.
    """
    if not isinstance(function, FunctionType) or function.__closure__:
        return None
    def value(item):
        kind = type(item)
        if item is None:
            return ['none']
        if item is Ellipsis:
            return ['ellipsis']
        if kind is bool:
            return ['bool', item]
        if kind is int:
            return ['int', str(item)]
        if kind is float:
            return ['float', struct.pack('!d', item).hex()]
        if kind is complex:
            return ['complex', value(item.real), value(item.imag)]
        if kind is str:
            return ['str', item]
        if kind is bytes:
            return ['bytes', item.hex()]
        if kind is slice:
            return ['slice', value(item.start), value(item.stop), value(item.step)]
        if kind is tuple:
            return ['tuple', [value(part) for part in item]]
        if kind is frozenset:
            parts = [value(part) for part in item]
            return ['frozenset', sorted(parts, key=lambda part: json.dumps(part, sort_keys=True))]
        if isinstance(item, CodeType):
            return ['code', code_values(item)]
        raise TypeError('unsupported inference adapter constant')
    def code_values(code):
        # Marshal reference flags can change when immutable values gain references.
        # Serialize typed values, not the incidental object graph/refcount state.
        fields = ('co_argcount', 'co_posonlyargcount', 'co_kwonlyargcount', 'co_nlocals',
                  'co_stacksize', 'co_flags', 'co_code', 'co_consts', 'co_names',
                  'co_varnames', 'co_freevars', 'co_cellvars', 'co_name')
        result = {name: value(getattr(code, name)) for name in fields}
        for name in ('co_qualname', 'co_exceptiontable'):
            if hasattr(code, name):
                result[name] = value(getattr(code, name))
        return result
    try:
        payload = {'code': code_values(function.__code__),
                   'defaults': value(function.__defaults__),
                   'keyword_defaults': None if function.__kwdefaults__ is None else
                       [[name, value(item)] for name, item in sorted(function.__kwdefaults__.items())]}
        encoded = json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()
    except (TypeError, ValueError, RecursionError):
        return None
    return {'format': 'code-values-v1', 'sha256': digest(encoded),
            'python_cache_tag': sys.implementation.cache_tag,
            'python_version': list(sys.version_info[:3])}


def context(source, src, overrides, provenance):
    """Only inference-affecting/unknown overrides bind raw alpha.

    Current documented scene overrides are all applied after best_alpha. Unknown future
    options remain in the key so new inference options cannot silently reuse old mattes.
    """
    downstream = {'props', 'move', 'exclude_boxes', 'framing_exclude_boxes',
                  'retain_background_mask', 'protect_foreground_mask'}
    values = {key: value for key, value in overrides.items() if key not in downstream}
    from importlib import metadata
    versions = dict(provenance)
    for package in ('numpy', 'pillow'):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {'schema': 3, 'source_sha256': file_digest(source),
            'rgb_sha256': digest(src.tobytes()), 'size': list(src.size),
            'overrides': values, 'versions': versions}


def summary(directory):
    """Best-effort metadata snapshot of published cache filenames, not integrity QA.

    Only regular 64-lowercase-hex.npz files count. No array/model is loaded and
    no lock is acquired; concurrent publication/removal can change the snapshot.
    """
    result = {'entries': 0, 'bytes': 0, 'MB': 0.0, 'scan_complete': True}
    scan_started = False
    try:
        with os.scandir(directory) as entries:
            scan_started = True
            for entry in entries:
                if re.fullmatch(r'[0-9a-f]{64}\.npz', entry.name) is None:
                    continue
                try:
                    info = entry.stat(follow_symlinks=False)
                    if stat.S_ISREG(info.st_mode):
                        result['entries'] += 1
                        result['bytes'] += info.st_size
                except OSError:
                    result['scan_complete'] = False
    except FileNotFoundError:
        result['scan_complete'] = not scan_started  # An absent unused cache is empty.
    except OSError:
        result['scan_complete'] = False
    result['MB'] = result['bytes'] / 1_000_000
    return result


def cached_alpha(directory, identity, produce, size):
    """Single-writer atomic cache entry; corrupt entries are quarantined, never trusted."""
    return _cached_array(directory, identity, produce, (size[1], size[0]), 'alpha', 'model alpha must be source-sized uint8')


def cached_fill(directory, identity, produce, shape):
    """The same single-writer atomic entry for a filled plate (uint8, shape H x W x 3)."""
    return _cached_array(directory, identity, produce, tuple(shape), 'fill', 'plate fill must be source-sized uint8 BGR')


def _cached_array(directory, identity, produce, shape, field, wrong):
    import fcntl
    encoded = json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()
    key = digest(encoded)
    identity = json.loads(encoded)
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    target = root / (key + '.npz')
    # Keep this inode permanently: unlinking after unlock can split waiters
    # on the old inode from new callers locking a replacement inode.
    with (root / (key + '.lock')).open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            try:
                with np.load(target, allow_pickle=False) as entry:
                    alpha = entry[field]
                    manifest = json.loads(str(entry['manifest'].item()))
                if (alpha.dtype != np.uint8 or alpha.shape != shape
                        or manifest != {'identity': identity, 'sha256': digest(alpha.tobytes())}):
                    raise ValueError('alpha cache validation failed')
                return alpha.copy()
            except (OSError, ValueError, TypeError, KeyError, EOFError, zipfile.BadZipFile):
                target.rename(root / (key + '.corrupt-' + str(time.time_ns()) + '.npz'))
        alpha = np.asarray(produce())
        if alpha.dtype != np.uint8 or alpha.shape != shape:
            raise ValueError(wrong)
        manifest = {'identity': identity, 'sha256': digest(alpha.tobytes())}
        with tempfile.NamedTemporaryFile(dir=root, suffix='.tmp', delete=False) as temp:
            temp_path = Path(temp.name)
            try:
                np.savez(temp, **{field: alpha}, manifest=json.dumps(manifest, sort_keys=True))
                temp.flush()
                os.fsync(temp.fileno())
                os.replace(temp_path, target)
            finally:
                temp_path.unlink(missing_ok=True)
        return alpha.copy()
