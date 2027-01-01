"""Advisory review-JPEG reuse for explicit changed cuts; never skips film QA."""
import hashlib
import json
import os
import platform
import sys
from types import FunctionType, BuiltinFunctionType, MethodDescriptorType
from pathlib import Path
import shutil
import tempfile
import time


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _callable_identity(function):
    from .alpha_cache import call_identity
    def values(value):
        if value is None or type(value) in (str, int, float, bool):
            return value
        if isinstance(value, int):
            return {'type': type(value).__module__ + '.' + type(value).__qualname__, 'value': int(value)}
        if type(value) in (tuple, list):
            return [values(v) for v in value]
        if type(value) is dict and all(type(k) is str for k in value):
            return {k: values(v) for k, v in value.items()}
        raise ValueError('unknown loaded callable default')
    if isinstance(function, FunctionType) and not function.__closure__:
        body = call_identity(FunctionType(function.__code__, function.__globals__))
        if body is None:
            raise ValueError('unknown loaded Python reader')
        return {'body': body, 'defaults': values(function.__defaults__), 'kwdefaults': values(function.__kwdefaults__)}
    if isinstance(function, (BuiltinFunctionType, MethodDescriptorType)):
        return {'native_callable': [getattr(function, '__module__', 'numpy'), function.__qualname__]}
    raise ValueError('unknown loaded pixel reader')


def _qualified_reader(function, module):
    if (not isinstance(function, FunctionType)
            or function.__module__ != module.__name__
            or function.__globals__ is not vars(module)
            or Path(function.__code__.co_filename).resolve() != Path(module.__file__).resolve()):
        raise ValueError('unknown or external pixel reader ownership/source')
    return _callable_identity(function)


def _tile_readers():
    import numpy as np
    values = (np.frombuffer, np.ndarray.reshape, np.ndarray.tobytes)
    if not isinstance(values[0], BuiltinFunctionType) or values[0].__module__ != 'numpy':
        raise ValueError('unknown raw tile reader')
    if any(not isinstance(v, MethodDescriptorType) or v.__objclass__ is not np.ndarray for v in values[1:]):
        raise ValueError('unknown raw tile methods')
    return [_callable_identity(v) for v in values]


def _implementation():
    import cv2
    import PIL
    from PIL import Image, ImageFile, PngImagePlugin, _imaging
    import numpy
    from numpy._core import _multiarray_umath
    from . import review, qa, fast2d
    package = Path(__file__).parent
    cv_native = list(Path(cv2.__file__).parent.glob('cv2*.so')) + list(Path(cv2.__file__).parent.glob('cv2*.pyd'))
    if len(cv_native) != 1:
        raise ValueError('unknown OpenCV native extension')
    natives = [cv_native[0], Path(_imaging.__file__), Path(_multiarray_umath.__file__)]
    readers = {module.__name__ + '.' + name: _callable_identity(value)
               for module in (review, qa, fast2d)
               for name, value in vars(module).items()
               if isinstance(value, FunctionType) and value.__module__ == module.__name__}
    # These dispatch points are mandatory even when replaced by an imported function
    # or callable object. Filtering module-owned functions alone silently omitted them.
    mandatory = {'review': (review, ('_selection', '_label', '_build_review_sheet', '_build_tile', '_assemble_tiles')),
                 'qa': (qa, ('_frames', '_frame', '_blocks', 'show_through')),
                 'fast2d': (fast2d, ('frames', 'coverage', '_load', '_actor_matrix', '_camera_matrix', '_compose', '_premultiply', '_over'))}
    for prefix, (module, names) in mandatory.items():
        for name in names:
            readers[prefix + '.' + name] = _qualified_reader(getattr(module, name), module)
    readers.update({name: _qualified_reader(value, module) for name, value, module in (
        ('Image.open', Image.open, Image), ('Image.convert', Image.Image.convert, Image), ('Image.load', Image.Image.load, Image),
        ('ImageFile.load', ImageFile.ImageFile.load, ImageFile), ('PngImageFile.open', PngImagePlugin.PngImageFile._open, PngImagePlugin),
        ('PngImageFile.load_read', PngImagePlugin.PngImageFile.load_read, PngImagePlugin))})
    readers.update({name: _callable_identity(value) for name, value in (
        ('cv2.resize', cv2.resize), ('cv2.imwrite', cv2.imwrite), ('cv2.warpAffine', cv2.warpAffine),
        ('cv2.putText', cv2.putText), ('numpy.asarray', numpy.asarray), ('numpy.frombuffer', numpy.frombuffer),
        ('numpy.ndarray.tobytes', numpy.ndarray.tobytes), ('numpy.ndarray.reshape', numpy.ndarray.reshape))})
    for name in ('__call__', 'key', 'promote'):
        readers['tile_cache.' + name] = _qualified_reader(getattr(_TileCache, name), sys.modules[__name__])
    tile_readers = _tile_readers()
    return {'tile_readers': tile_readers, 'code': {p.name: _sha(p) for p in sorted(package.glob('*.py'))},
            'loaded_readers': readers,
            'review_style': {'tile_w': review.TILE_W, 'tile_h': review.TILE_H, 'bar': review.BAR,
                             'font': cv2.FONT_HERSHEY_SIMPLEX, 'line': cv2.LINE_AA,
                             'interpolation': cv2.INTER_AREA, 'jpeg_quality_flag': cv2.IMWRITE_JPEG_QUALITY},
            'mask_style': {name: getattr(cv2, name) for name in
                           ('INTER_CUBIC', 'INTER_LINEAR', 'BORDER_CONSTANT', 'BORDER_REPLICATE', 'IMREAD_COLOR')},
            'pillow_reader_files': {m.__name__: _sha(m.__file__) for m in (Image, ImageFile, PngImagePlugin)},
            'native_extensions': {str(p.resolve()): _sha(p) for p in natives},
            'os_build': [platform.system(), platform.release(), platform.version(), platform.machine()],
            'python': [sys.implementation.cache_tag, platform.python_version()],
            'versions': [cv2.__version__, PIL.__version__, numpy.__version__],
            'opencv_build': hashlib.sha256(cv2.getBuildInformation().encode()).hexdigest(),
            'tools': {n: {'path': os.path.realpath(shutil.which(n) or n),
                          'sha256': _sha(shutil.which(n) or n)} for n in ('ffmpeg', 'ffprobe')}}


def _tile_payload(name, why, shot, clip, risk, plan):
    row = {'name': name, 'why': why, 'frames': shot['frames'], 'risk': {k: risk.get(k) for k in ('actual_mode', 'reasons', 'show_through', 'motion_scale', 'preset_choice')},
           'clip': _sha(clip)}
    if why == 'review':
        dependencies = [plan.get('source') or shot['src'], plan['plate']]
        dependencies.extend(a['png'] for a in plan.get('actors', []))
        row.update(plan=plan, files={str(p): _sha(p) for p in dependencies})
    return row

def _key(report, shots, paths, plans, cols, implementation=None):
    from .review import _selection
    by_name, risks, items = _selection(report, shots)
    selected, seen = [], set()
    for name, why in items:
        if name in seen:
            continue
        seen.add(name)
        i, shot = by_name[name]  # unknown/missing inputs cannot produce a reusable receipt
        row = _tile_payload(name, why, shot, paths[i], risks.get(name, {}), plans.get(i))
        selected.append(row)
    payload = {'schema': 1, 'selected': selected, 'cols': cols, 'implementation': _implementation() if implementation is None else implementation}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _valid_receipt(value, key, out):
    return (type(value) is dict and set(value) == {'schema', 'key', 'artifact_sha256', 'complete'}
            and type(value['schema']) is int and value['schema'] == 1
            and value['complete'] is True and value['key'] == key
            and type(value['artifact_sha256']) is str and len(value['artifact_sha256']) == 64
            and value['artifact_sha256'] == _sha(out))


def cached_review_sheet(report, shots, paths, plans, out_path, cols=3):
    """Return (public path-or-None, diagnostics). Only complete, stable builds are cached.

    The first changed cut builds a fresh sheet; existing unreceipted JPEGs are not promoted.
    Hashing and cache writes are advisory. Caption sheets, clocks and edge QA are unrelated.
    """
    from .review import _build_review_sheet
    start = time.perf_counter()
    info = {'hit': False, 'complete': False}
    receipt = out_path + '.cache.json'
    key = None
    try:
        implementation = _implementation()
        key = _key(report, shots, paths, plans, cols, implementation)
        with open(receipt) as f:
            old = json.load(f)
        if _valid_receipt(old, key, out_path) and _key(report, shots, paths, plans, cols) == key:
            info.update(hit=True, complete=True, total_s=time.perf_counter() - start)
            return out_path, info
    except Exception as exc:  # advisory identity/receipt failure must not suppress a new sheet
        info['miss_reason'] = type(exc).__name__
    info['hash_s'] = time.perf_counter() - start
    tile_cache = _TileCache(report, shots, paths, plans, out_path + '.tiles', info, implementation) if key is not None else None
    try:
        fd, temporary = tempfile.mkstemp(prefix='.review-', suffix='.jpg', dir=os.path.dirname(out_path) or '.')
        os.close(fd)
    except OSError as exc:
        built, status = _build_review_sheet(report, shots, paths, plans, out_path, cols, tile_cache)
        info.update(status, cache_write_error=str(exc), total_s=time.perf_counter() - start)
        return built, info
    receipt_temp = None
    try:
        built, status = _build_review_sheet(report, shots, paths, plans, temporary, cols, tile_cache)
        info.update(status)
        info['build_s'] = time.perf_counter() - start - info['hash_s']
        if built is None:
            return None, info
        digest = None
        try:
            digest = _sha(temporary)
        except OSError as exc:
            info['artifact_hash_error'] = str(exc)
        stable = False
        if digest is not None and key is not None and status['complete']:
            try:
                stable = _key(report, shots, paths, plans, cols) == key
            except Exception:
                pass
        if tile_cache is not None and stable:
            tile_cache.promote()
        os.replace(temporary, out_path)
        # Remove stale receipts even when a new result is partial or inputs changed mid-build.
        try:
            if stable:
                value = {'schema': 1, 'key': key, 'artifact_sha256': digest, 'complete': True}
                fd, receipt_temp = tempfile.mkstemp(prefix='.review-receipt-', suffix='.json', dir=os.path.dirname(out_path) or '.')
                with os.fdopen(fd, 'w') as f:
                    json.dump(value, f, sort_keys=True, allow_nan=False)
                os.replace(receipt_temp, receipt)
            else:
                # Do not delete user files: invalidation replaces only our typed receipt.
                if os.path.isfile(receipt):
                    fd, receipt_temp = tempfile.mkstemp(prefix='.review-receipt-', suffix='.json', dir=os.path.dirname(out_path) or '.')
                    with os.fdopen(fd, 'w') as f:
                        json.dump({'invalid': True}, f)
                    os.replace(receipt_temp, receipt)
        except OSError as exc:
            info['cache_write_error'] = str(exc)
        info['stable_inputs'] = stable
        return out_path, info
    finally:
        info['total_s'] = time.perf_counter() - start
        for path in (temporary, receipt_temp):
            if path and os.path.exists(path):
                try:
                    os.unlink(path)
                except OSError:
                    pass


class _TileCache:
    """Advisory lossless labelled tiles; reachable only from changed-sheet reuse."""
    def __init__(self, report, shots, paths, plans, directory, info, implementation):
        self.report, self.shots, self.paths, self.plans = report, shots, paths, plans
        self.directory, self.info = Path(directory), info
        self.implementation, self.pending = implementation, []
        info.update(tile_hits=0, tile_builds=0)

    def key(self, name, why, i):
        risk = {r.get('shot'): r for r in self.report.get('shot_risk', [])}.get(name, {})
        payload = _tile_payload(name, why, self.shots[i], self.paths[i], risk, self.plans.get(i))
        payload.update(schema=2, implementation=self.implementation)
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()

    def __call__(self, name, why, i, build):
        import numpy as np
        from . import review
        shape = (review.TILE_H + review.BAR, review.TILE_W, 3)
        key = None
        try:
            if any(type(n) is not int or n <= 0 or n > 4096 for n in shape):
                raise ValueError('unsupported tile dimensions')
            key = self.key(name, why, i)
            artifact = self.directory / (key + '.tile')
            receipt = self.directory / (key + '.json')
            maximum = shape[0] * shape[1] * shape[2]
            with artifact.open('rb') as raw:
                data = raw.read(maximum + 1)
            if len(data) != maximum:
                raise ValueError('invalid raw tile length')
            if receipt.stat().st_size > 1024:
                raise ValueError('oversized tile receipt')
            with receipt.open('rb') as f:
                receipt_bytes = f.read(1025)
            if len(receipt_bytes) > 1024:
                raise ValueError('oversized tile receipt')
            value = json.loads(receipt_bytes)
            if (type(value) is not dict or set(value) != {'schema', 'key', 'artifact_sha256', 'complete'}
                    or type(value['schema']) is not int or value['schema'] != 1
                    or value['complete'] is not True or value['key'] != key
                    or value['artifact_sha256'] != hashlib.sha256(data).hexdigest()):
                raise ValueError('invalid tile receipt')
            tile = np.frombuffer(data, dtype=np.uint8).reshape(shape)
            if type(tile) is not np.ndarray or tile.dtype != np.uint8 or tile.shape != shape:
                raise ValueError('invalid decoded tile')
            self.info['tile_hits'] += 1
            return tile, {'complete': True, 'issues': []}
        except Exception:
            pass
        self.info['tile_builds'] += 1
        tile, status = build()
        try:
            if (key is not None and type(tile) is np.ndarray and status['complete']
                    and tile.dtype == np.uint8 and tile.shape == shape
                    and self.key(name, why, i) == key):
                self.pending.append((key, tile.tobytes(order='C')))
        except Exception as exc:
            self.info['tile_cache_error'] = type(exc).__name__
        return tile, status

    def promote(self):
        """Called only after the whole transaction's full post-key is unchanged."""
        for key, data in self.pending:
            temps = []
            try:
                self.directory.mkdir(parents=True, exist_ok=True)
                artifact = self.directory / (key + '.tile')
                receipt = self.directory / (key + '.json')
                fd, temporary = tempfile.mkstemp(prefix='.tile-', dir=self.directory)
                temps.append(temporary)
                with os.fdopen(fd, 'wb') as f:
                    f.write(data)
                os.replace(temporary, artifact)
                fd, temporary = tempfile.mkstemp(prefix='.tile-', dir=self.directory)
                temps.append(temporary)
                with os.fdopen(fd, 'w') as f:
                    json.dump({'schema': 1, 'key': key, 'artifact_sha256': hashlib.sha256(data).hexdigest(), 'complete': True}, f)
                os.replace(temporary, receipt)
            except Exception as exc:
                self.info['tile_cache_error'] = type(exc).__name__
            finally:
                for temporary in temps:
                    try:
                        os.unlink(temporary)
                    except OSError:
                        pass
