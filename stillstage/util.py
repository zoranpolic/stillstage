"""Small helpers: locating Blender, ffmpeg and a font."""
import os, shutil, subprocess, hashlib, importlib


class ToolMissing(RuntimeError):
    pass


def find_blender():
    """STILLSTAGE_BLENDER, then `blender` on PATH, then the usual macOS app location."""
    for c in (os.environ.get('STILLSTAGE_BLENDER'), shutil.which('blender'),
              '/Applications/Blender.app/Contents/MacOS/Blender'):
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    raise ToolMissing('Blender not found: install Blender 4.2+ or set STILLSTAGE_BLENDER')


def need(tool):
    p = shutil.which(tool)
    if not p:
        raise ToolMissing(f'{tool} not found on PATH')
    return p


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)


def sha16(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()[:16]


FONT_CANDIDATES = [
    '/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf',
    '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
    '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
    '/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf',
    'C:/Windows/Fonts/arialbd.ttf',
]


def font(size, path=None):
    """A bold font at `size`: the given path, STILLSTAGE_FONT, a common system font, or Pillow's default."""
    from PIL import ImageFont
    for c in (path, os.environ.get('STILLSTAGE_FONT'), *FONT_CANDIDATES):
        if c and os.path.isfile(c):
            return ImageFont.truetype(c, size)
    return ImageFont.load_default(size)


def count_frames(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-count_packets', '-select_streams', 'v:0', '-show_entries',
                          'stream=nb_read_packets', '-of', 'csv=p=0', path], capture_output=True, text=True).stdout.strip()
    return int(out or 0)


def package_code_identity():
    """Digest of every module in this package. Cached results of safety checks key on all of it, so no
    missed transitive dependency (the renderer behind the show-through check, say) can reuse a stale decision."""
    here = os.path.dirname(os.path.abspath(__file__))
    return {name: sha16(os.path.join(here, name)) for name in sorted(os.listdir(here)) if name.endswith('.py')}


def pixel_library_versions():
    versions = {}
    for module in ('numpy', 'cv2', 'PIL'):
        try:
            versions[module] = getattr(importlib.import_module(module), '__version__', 'unknown')
        except Exception:   # noqa: BLE001 - absent is part of the identity
            versions[module] = None
    return versions
