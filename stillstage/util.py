"""Small helpers: locating Blender, ffmpeg and a font."""
import os, shutil, subprocess, hashlib, importlib


def validate_resolution(res):
    """Keep requested geometry; reject dimensions incompatible with yuv420p."""
    if type(res) is not int or res < 2:
        raise ValueError('resolution must be an integer height >=2 with even coded width and height')
    width = res * 16 // 9
    if res % 2 or width % 2:
        raise ValueError(f'resolution {res} produces {width}x{res}; coded width and height must both be even (no automatic rounding)')
    return res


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


_CMAPS = {}


def _merge(ranges):
    """Sorted, merged (first, last) ranges with surrogates (U+D800..U+DFFF) removed."""
    out = []
    for a, b in sorted(ranges):
        for lo, hi in ((a, min(b, 0xD7FF)), (max(a, 0xE000), b)):
            if lo > hi:
                continue
            if out and lo <= out[-1][1] + 1:
                out[-1] = (out[-1][0], max(out[-1][1], hi))
            else:
                out.append((lo, hi))
    return out


def _format4(t, at):
    """Code ranges a format-4 subtable maps to a glyph other than 0, or None when it is malformed."""
    import struct
    if at + 14 > len(t):
        return None
    length, _, seg_x2 = struct.unpack_from('>HHH', t, at + 2)
    segs = seg_x2 // 2
    if seg_x2 % 2 or segs < 1 or length < 16 + 8 * segs or at + length > len(t):
        return None
    sub = t[at:at + length]
    ends = struct.unpack_from(f'>{segs}H', sub, 14)
    if struct.unpack_from('>H', sub, 14 + 2 * segs)[0] != 0 or ends[-1] != 0xFFFF:
        return None
    starts = struct.unpack_from(f'>{segs}H', sub, 16 + 2 * segs)
    deltas = struct.unpack_from(f'>{segs}H', sub, 16 + 4 * segs)
    range_at = 16 + 6 * segs
    offsets = struct.unpack_from(f'>{segs}H', sub, range_at)
    ranges, prev_end = [], -1
    for k in range(segs):
        start, end, delta = starts[k], ends[k], deltas[k]
        if start > end or start <= prev_end:
            return None
        prev_end = end
        if start == 0xFFFF:   # the required final segment maps nothing
            continue
        if offsets[k] == 0:
            zero = (-delta) & 0xFFFF   # the one code this segment maps to glyph 0
            ranges += [(lo, hi) for lo, hi in ((start, min(end, zero - 1)), (max(start, zero + 1), end)) if lo <= hi] \
                if start <= zero <= end else [(start, end)]
        else:
            if offsets[k] % 2:
                return None
            for c in range(start, end + 1):
                g_at = range_at + 2 * k + offsets[k] + 2 * (c - start)
                if g_at < 16 + 8 * segs or g_at + 2 > length:   # must land in glyphIdArray itself
                    return None
                glyph = struct.unpack_from('>H', sub, g_at)[0]
                if glyph and (glyph + delta) & 0xFFFF:
                    ranges.append((c, c))
    return ranges


def _format12(t, at):
    """Code ranges a format-12 subtable maps to a glyph other than 0, or None when it is malformed."""
    import struct
    if at + 16 > len(t):
        return None
    reserved, length, _, groups = struct.unpack_from('>HIII', t, at + 2)
    if reserved != 0 or length < 16 + 12 * groups or at + length > len(t):
        return None
    ranges, prev_end = [], -1
    for k in range(groups):
        start, end, glyph = struct.unpack_from('>III', t, at + 16 + 12 * k)
        if start > end or end > 0x10FFFF or start <= prev_end:
            return None
        prev_end = end
        if glyph == 0:   # the group's first code maps to glyph 0; the rest to 1, 2, ...
            start += 1
        if start <= end:
            ranges.append((start, end))
    return ranges


def _cmap(path):
    """The code points a TrueType/OpenType font maps to a real glyph (its 'cmap', formats 4 and 12), as
    sorted (first, last) ranges. None when the file is missing, unreadable, or has no valid cmap: declared
    lengths, offsets and ranges are checked, and anything out of bounds counts as unknown. Cached per file
    identity (device, inode, size, mtime and ctime), so any rewrite or replacement is read afresh."""
    import struct
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = (path, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    if key in _CMAPS:
        return _CMAPS[key]
    ranges = None
    try:
        with open(path, 'rb') as f:
            data = f.read()
        base = 0
        if data[:4] == b'ttcf':   # a collection: its first font, as Pillow loads by default
            major, _, fonts = struct.unpack_from('>HHI', data, 4)
            if major not in (1, 2) or fonts < 1:
                raise ValueError('bad collection header')
            header = 12 + 4 * fonts + (12 if major == 2 else 0)   # v2 adds the DSIG tag, length and offset
            if header > len(data):
                raise ValueError('collection header out of bounds')
            base = struct.unpack_from('>I', data, 12)[0]
            if base < header or base + 12 > len(data):
                raise ValueError('first font inside the collection header or out of bounds')
        if data[base:base + 4] not in (b'\x00\x01\x00\x00', b'OTTO', b'true'):
            raise ValueError('not an sfnt')
        tables = struct.unpack_from('>H', data, base + 4)[0]
        if base + 12 + 16 * tables > len(data):
            raise ValueError('table directory out of bounds')
        cmap = None
        for i in range(tables):
            tag, _, offset, length = struct.unpack_from('>4sIII', data, base + 12 + 16 * i)
            if tag == b'cmap':
                if offset + length > len(data) or length < 4:
                    raise ValueError('cmap out of bounds')
                cmap = data[offset:offset + length]
        if cmap is not None:
            version, count = struct.unpack_from('>HH', cmap, 0)
            if version != 0 or 4 + 8 * count > len(cmap):
                raise ValueError('bad cmap header')
            subtables = {}
            for i in range(count):
                platform, encoding, offset = struct.unpack_from('>HHI', cmap, 4 + 8 * i)
                if offset + 2 <= len(cmap):
                    subtables.setdefault((platform, encoding), offset)
            for want in ((3, 10), (0, 6), (0, 4), (3, 1), (0, 3), (0, 2), (0, 1), (0, 0)):
                if want not in subtables:
                    continue
                at = subtables[want]
                fmt = struct.unpack_from('>H', cmap, at)[0]
                found = _format12(cmap, at) if fmt == 12 else _format4(cmap, at) if fmt == 4 else None
                if found is not None:
                    ranges = _merge(found)
                    break
    except (OSError, ValueError, struct.error):
        ranges = None
    _CMAPS[key] = ranges
    return ranges


def covers(path, text):
    """True when the font at `path` maps every visible character of `text` to a real glyph; False when one
    is missing or the font's cmap is missing, unreadable or invalid (unknown never counts as covering)."""
    import bisect
    ranges = _cmap(path)
    if ranges is None:
        return False
    firsts = [r[0] for r in ranges]
    for c in {ord(ch) for ch in text if not ch.isspace()}:
        i = bisect.bisect_right(firsts, c) - 1
        if i < 0 or c > ranges[i][1]:
            return False
    return True


def font_path_for(text='', path=None):
    """The font file captions and titles use: `path` or STILLSTAGE_FONT when given (used as chosen), else the
    first common system font that has every character of `text`, else the first one found. None means
    Pillow's built-in font."""
    for c in (path, os.environ.get('STILLSTAGE_FONT')):
        if c and os.path.isfile(c):
            return c
    found = [c for c in FONT_CANDIDATES if os.path.isfile(c)]
    for c in found:
        if not text or covers(c, text):
            return c
    return found[0] if found else None


def font(size, path=None, text=''):
    """A bold font at `size` for `text`: the given path, STILLSTAGE_FONT, the first common system font that can
    draw every character of `text`, or Pillow's default."""
    from PIL import ImageFont
    chosen = font_path_for(text, path)
    return ImageFont.truetype(chosen, size) if chosen else ImageFont.load_default(size)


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
