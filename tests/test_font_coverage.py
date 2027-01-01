import os

import pytest

from stillstage import util

ROUNDED = '/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf'
BOLD = '/System/Library/Fonts/Supplemental/Arial Bold.ttf'
mac_fonts = pytest.mark.skipif(not (os.path.isfile(ROUNDED) and os.path.isfile(BOLD)), reason='needs the macOS Arial fonts')


@mac_fonts
def test_english_keeps_the_first_font(monkeypatch):
    monkeypatch.delenv('STILLSTAGE_FONT', raising=False)
    assert util.font_path_for('The cover returns. The guard is on duty.') == ROUNDED
    assert util.font_path_for('') == ROUNDED


@mac_fonts
@pytest.mark.parametrize('text', ['Čuvar je budan, a mačka čeka.', 'Ђура и Љиља пију чај.', 'đak'])
def test_serbian_moves_to_a_font_that_has_its_letters(monkeypatch, text):
    monkeypatch.delenv('STILLSTAGE_FONT', raising=False)
    assert not util.covers(ROUNDED, text)
    assert util.font_path_for(text) == BOLD and util.covers(BOLD, text)


@mac_fonts
def test_a_chosen_font_is_used_as_chosen(monkeypatch):
    monkeypatch.delenv('STILLSTAGE_FONT', raising=False)
    assert util.font_path_for('Ђура', ROUNDED) == ROUNDED
    monkeypatch.setenv('STILLSTAGE_FONT', ROUNDED)
    assert util.font_path_for('Ђура') == ROUNDED


def test_falls_back_to_the_first_found_font_when_none_covers(monkeypatch, tmp_path):
    monkeypatch.delenv('STILLSTAGE_FONT', raising=False)
    a, b = tmp_path / 'a.ttf', tmp_path / 'b.ttf'
    a.write_bytes(b'x'); b.write_bytes(b'x')
    monkeypatch.setattr(util, 'FONT_CANDIDATES', [str(tmp_path / 'missing.ttf'), str(a), str(b)])
    monkeypatch.setattr(util, 'covers', lambda path, text: False)
    assert util.font_path_for('Ђ') == str(a)
    monkeypatch.setattr(util, 'covers', lambda path, text: path == str(b))
    assert util.font_path_for('Ђ') == str(b)
    monkeypatch.setattr(util, 'FONT_CANDIDATES', [])
    assert util.font_path_for('Ђ') is None


def _font_bytes(codes):
    """A minimal sfnt holding only a format-4 cmap that maps each code in `codes` to a non-zero glyph."""
    import struct
    codes = sorted(codes)
    segs = [(c, c) for c in codes] + [(0xFFFF, 0xFFFF)]
    n = len(segs)
    ends = b''.join(struct.pack('>H', e) for _, e in segs)
    starts = b''.join(struct.pack('>H', s) for s, _ in segs)
    def delta(i, s):   # glyph = (code + delta) mod 65536 = i + 1, stored as a signed short
        d = (i + 1 - s) % 0x10000
        return d - 0x10000 if d > 0x7FFF else d
    deltas = b''.join(struct.pack('>h', delta(i, s)) for i, (s, _) in enumerate(segs))
    offsets = b'\0\0' * n
    body = struct.pack('>HHHHHHH', 4, 0, 0, n * 2, 0, 0, 0) + ends + b'\0\0' + starts + deltas + offsets
    body = body[:2] + struct.pack('>H', len(body)) + body[4:]
    cmap = struct.pack('>HHHHI', 0, 1, 3, 1, 12) + body
    header = struct.pack('>IHHHH', 0x00010000, 1, 16, 0, 0)
    entry = struct.pack('>4sIII', b'cmap', 0, 12 + 16, len(cmap))
    return header + entry + cmap


def test_cmap_reader_reports_a_missing_letter_even_when_private_use_is_mapped(tmp_path):
    path = tmp_path / 'f.ttf'
    path.write_bytes(_font_bytes([ord('A'), ord('b'), 0xE000]))
    assert util.covers(str(path), 'A b')
    assert not util.covers(str(path), 'Ab Ђ')
    assert util.covers(str(path), '\ue000')


def test_coverage_is_read_afresh_when_a_font_is_rewritten_in_place(tmp_path):
    path = tmp_path / 'f.ttf'
    path.write_bytes(_font_bytes([ord('A'), ord('B')]))
    st = os.stat(path)
    assert not util.covers(str(path), 'Ђ')
    same_size = _font_bytes([ord('A'), 0x0402])   # Ђ replaces B: same length
    assert len(same_size) == st.st_size
    path.write_bytes(same_size)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))   # same size and mtime; ctime still changes
    assert util.covers(str(path), 'Ђ')


def test_an_unreadable_font_never_counts_as_covering(tmp_path):
    path = tmp_path / 'junk.ttf'
    path.write_bytes(b'not a font at all')
    assert util._cmap(str(path)) is None and not util.covers(str(path), 'A')


def _sfnt_with_cmap(subtable, platform=3, encoding=10, at=0):
    """A one-table sfnt; `at` is where it starts in the file (table offsets count from the file start)."""
    import struct
    cmap = struct.pack('>HHHHI', 0, 1, platform, encoding, 12) + subtable
    return struct.pack('>IHHHH', 0x00010000, 1, 16, 0, 0) + struct.pack('>4sIII', b'cmap', 0, at + 28, len(cmap)) + cmap


def _format12(groups, length=None):
    import struct
    body = b''.join(struct.pack('>III', *g) for g in groups)
    return struct.pack('>HHIII', 12, 0, length if length is not None else 16 + len(body), 0, len(groups)) + body


def _write(tmp_path, data, name='f.ttf'):
    path = tmp_path / name
    path.write_bytes(data)
    return str(path)


def test_format12_group_starting_at_glyph_zero_excludes_its_first_code(tmp_path):
    path = _write(tmp_path, _sfnt_with_cmap(_format12([(0x41, 0x43, 0)])))
    assert not util.covers(path, 'A') and util.covers(path, 'BC')


def test_format4_segment_excludes_the_code_its_delta_maps_to_glyph_zero(tmp_path):
    import struct
    start, end = 0x400, 0x4FF   # a long segment whose delta sends U+0402 to glyph 0
    delta = (-0x402) & 0xFFFF
    segs = [(start, end, delta), (0xFFFF, 0xFFFF, 1)]
    n = len(segs)
    body = struct.pack('>HHHHHHH', 4, 16 + 8 * n, 0, 2 * n, 0, 0, 0)
    body += b''.join(struct.pack('>H', e) for _, e, _ in segs) + b'\0\0'
    body += b''.join(struct.pack('>H', s) for s, _, _ in segs)
    body += b''.join(struct.pack('>H', d) for _, _, d in segs) + b'\0\0' * n
    path = _write(tmp_path, _sfnt_with_cmap(body, 3, 1))
    assert not util.covers(path, 'Ђ') and util.covers(path, 'Ѐ') and util.covers(path, 'Ѓ')


def test_truncated_or_invalid_tables_count_as_unknown(tmp_path):
    good = _format12([(0x41, 0x5A, 1)])
    assert util.covers(_write(tmp_path, _sfnt_with_cmap(good), 'ok.ttf'), 'Z')
    short = _format12([(0x41, 0x5A, 1)], length=16)   # declares no room for its one group
    assert util._cmap(_write(tmp_path, _sfnt_with_cmap(short + b'\0' * 12), 'short.ttf')) is None
    surrogate = _format12([(0xD800, 0xD801, 1), (0x41, 0x41, 3)])   # groups out of order: invalid
    assert util._cmap(_write(tmp_path, _sfnt_with_cmap(surrogate), 'order.ttf')) is None
    beyond = _format12([(0x41, 0x110000, 1)])
    assert util._cmap(_write(tmp_path, _sfnt_with_cmap(beyond), 'beyond.ttf')) is None
    assert util._cmap(str(tmp_path / 'missing.ttf')) is None and not util.covers(str(tmp_path / 'missing.ttf'), 'A')


def test_surrogate_code_points_are_never_covered(tmp_path):
    path = _write(tmp_path, _sfnt_with_cmap(_format12([(0xD700, 0xE100, 1)])))
    assert util.covers(path, '\ud7ff\ue000') and not util.covers(path, '\ud800')


def test_collection_first_font_inside_its_header_is_unknown(tmp_path):
    import struct
    # two fonts declared: the header and offset array take 20 bytes, yet the first offset points at byte 16.
    # The font there is otherwise valid (file-relative offsets), so only the header-extent check rejects it.
    bad = b'ttcf' + struct.pack('>III', 0x10000, 2, 16) + _sfnt_with_cmap(_format12([(0x41, 0x5A, 1)]), at=16)
    assert util._cmap(_write(tmp_path, bad, 'bad.ttc')) is None
    good = b'ttcf' + struct.pack('>HHI', 1, 0, 1) + struct.pack('>I', 16) + \
        _sfnt_with_cmap(_format12([(0x41, 0x5A, 1)]), at=16)
    assert util.covers(_write(tmp_path, good, 'good.ttc'), 'Z')


def test_format4_glyph_offset_before_the_glyph_array_is_unknown(tmp_path):
    import struct
    # segments A, B, FFFF; A's idRangeOffset (2) would read B's idRangeOffset word instead of the glyph array
    segs = [(0x41, 0x41, 0, 2), (0x42, 0x42, 0, 6), (0xFFFF, 0xFFFF, 1, 0)]
    n = len(segs)
    length = 16 + 8 * n + 2
    body = struct.pack('>HHHHHHH', 4, length, 0, 2 * n, 0, 0, 0)
    body += b''.join(struct.pack('>H', e) for _, e, _, _ in segs) + b'\0\0'
    body += b''.join(struct.pack('>H', s) for s, _, _, _ in segs)
    body += b''.join(struct.pack('>H', d) for _, _, d, _ in segs)
    body += b''.join(struct.pack('>H', o) for _, _, _, o in segs) + struct.pack('>H', 1)
    assert util._cmap(_write(tmp_path, _sfnt_with_cmap(body, 3, 1))) is None
