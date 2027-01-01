"""Advisory review-JPEG reuse for explicit changed cuts; never skips film QA."""
import hashlib
import json
import os
import platform
import sys
from types import FunctionType, BuiltinFunctionType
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
    if isinstance(function, BuiltinFunctionType):
        return {'native_callable': [function.__module__, function.__qualname__]}
    raise ValueError('unknown loaded pixel reader')


def _qualified_reader(function, module):
    if (not isinstance(function, FunctionType)
            or function.__module__ != module.__name__
            or function.__globals__ is not vars(module)
            or Path(function.__code__.co_filename).resolve() != Path(module.__file__).resolve()):
        raise ValueError('unknown or external pixel reader ownership/source')
    return _callable_identity(function)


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
    mandatory = {'review': (review, ('_selection', '_label', '_build_review_sheet')),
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
        ('cv2.putText', cv2.putText), ('numpy.asarray', numpy.asarray))})
    return {'code': {p.name: _sha(p) for p in sorted(package.glob('*.py'))},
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


def _key(report, shots, paths, plans, cols):
    from .review import _selection
    by_name, risks, items = _selection(report, shots)
    selected, seen = [], set()
    for name, why in items:
        if name in seen:
            continue
        seen.add(name)
        i, shot = by_name[name]  # unknown/missing inputs cannot produce a reusable receipt
        row = {'name': name, 'why': why, 'frames': shot['frames'], 'risk': {k: risks.get(name, {}).get(k) for k in ('actual_mode', 'reasons', 'show_through', 'motion_scale', 'preset_choice')},
               'clip': _sha(paths[i])}
        if why == 'review':
            plan = plans[i]
            dependencies = [plan.get('source') or shot['src'], plan['plate']]
            dependencies.extend(a['png'] for a in plan.get('actors', []))
            row.update(plan=plan, files={str(p): _sha(p) for p in dependencies})
        selected.append(row)
    payload = {'schema': 1, 'selected': selected, 'cols': cols, 'implementation': _implementation()}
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
        key = _key(report, shots, paths, plans, cols)
        with open(receipt) as f:
            old = json.load(f)
        if _valid_receipt(old, key, out_path) and _key(report, shots, paths, plans, cols) == key:
            info.update(hit=True, complete=True, total_s=time.perf_counter() - start)
            return out_path, info
    except Exception as exc:  # advisory identity/receipt failure must not suppress a new sheet
        info['miss_reason'] = type(exc).__name__
    info['hash_s'] = time.perf_counter() - start
    try:
        fd, temporary = tempfile.mkstemp(prefix='.review-', suffix='.jpg', dir=os.path.dirname(out_path) or '.')
        os.close(fd)
    except OSError as exc:
        built, status = _build_review_sheet(report, shots, paths, plans, out_path, cols)
        info.update(status, cache_write_error=str(exc), total_s=time.perf_counter() - start)
        return built, info
    receipt_temp = None
    try:
        built, status = _build_review_sheet(report, shots, paths, plans, temporary, cols)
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
