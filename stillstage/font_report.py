"""Advisory cmap diagnostics. Never substitutes a font or changes rendered text."""
import bisect
import hashlib
import os
from . import util


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def unknown(error):
    return {'schema': 1, 'index_base': 0, 'advisory': True, 'status': 'unknown', 'method': 'util-cmap-formats4-12-v1',
            'fonts': [], 'units': [], 'warnings': [{'code': 'font_coverage_check_failed', 'error_type': type(error).__name__}],
            'scope': 'Cmap mappings only; not shaping, glyph appearance or release-quality proof.'}


def _missing(ranges, text):
    firsts = [r[0] for r in ranges]
    result = []
    for value in sorted({ord(c) for c in text if not c.isspace()}):
        i = bisect.bisect_right(firsts, value) - 1
        if i < 0 or value > ranges[i][1]:
            result.append(f'U+{value:04X}')
    return result


class FontCoverage:
    """Private transient paths/text bind per-title-line and final visible-caption selection.

    Only hashes, source enums, codepoints and unit indices reach report.json.
    The current util cmap reader's supported formats and limitations apply.
    """
    def __init__(self, title, captions, font_path=None, caption_indices=None, extra_units=(), snapshot_rows=()):
        self.request, self.environment = font_path, os.environ.get('STILLSTAGE_FONT')
        self.source_identity = {'selector_sha256': _sha(util.__file__), 'diagnostic_sha256': _sha(__file__)}
        self.units = []
        units = []
        if title and title.get('frames', 0) > 0:
            units.extend(({'kind': 'title_line', 'index': i}, t) for i, t in enumerate(title['text'].split('\n')))
        indices = list(range(len(captions))) if caption_indices is None else list(caption_indices)
        if len(indices) != len(captions):
            raise ValueError('caption index count differs')
        units.extend(({'kind': 'caption', 'index': indices[i], 'visible_index': i}, c['text']) for i, c in enumerate(captions))
        units.extend(extra_units)   # e.g. storyboard camera-hint labels: (unit dict, text)
        for unit, text in units:
            if not text or not text.strip():
                continue
            row = {'unit': unit, 'text': text, 'path': None, 'sha': None, 'source': 'unknown',
                   'status': 'unknown', 'missing': [], 'issues': []}
            try:
                chosen = util.font_path_for(text, font_path)
                row['path'] = os.path.realpath(chosen) if chosen else None
                row['source'] = self._source(chosen)
                if chosen:
                    row['sha'] = _sha(chosen)
                    ranges = util._cmap(chosen)
                    if _sha(chosen) != row['sha']:
                        raise ValueError('font changed during check')
                    if ranges is None:
                        row['issues'].append('cmap_unreadable_or_unsupported')
                        if row['source'] == 'system':
                            row['issues'].append('fallback_coverage_unverified')
                    else:
                        row['missing'] = _missing(ranges, text)
                        row['status'] = 'warning' if row['missing'] else 'no_missing_detected'
                        if row['missing'] and row['source'] == 'system':
                            row['issues'].append('fallback_without_coverage')
                else:
                    row['issues'].append('builtin_font_not_audited')
            except Exception as error:
                row['status'], row['missing'] = 'unknown', []
                row['issues'].append('check_failed_' + type(error).__name__)
            self.units.append(row)
        # rows snapshotted earlier by another instance, before their text was first drawn (storyboard camera
        # hints); finish() re-checks them for drift like every other unit
        self.units.extend(snapshot_rows)

    def _source(self, chosen):
        if not chosen:
            return 'builtin'
        for source, path in (('explicit', self.request), ('environment', self.environment)):
            if path and os.path.isfile(path) and os.path.realpath(path) == os.path.realpath(chosen):
                return source
        return 'system'

    def finish(self):
        fonts, unit_results = {}, []
        for unit in self.units:
            status, missing, issues = unit['status'], list(unit['missing']), list(unit['issues'])
            try:
                chosen = util.font_path_for(unit['text'], self.request)
                path = os.path.realpath(chosen) if chosen else None
                if (os.environ.get('STILLSTAGE_FONT') != self.environment or path != unit['path']
                        or (chosen and _sha(chosen) != unit['sha'])):
                    status, missing = 'unknown', []
                    issues.append('font_selection_or_bytes_changed_during_cut')
            except Exception as error:
                status, missing = 'unknown', []
                issues.append('postcheck_failed_' + type(error).__name__)
            unit_results.append(dict(unit['unit'], font_sha256=unit['sha'], selection_source=unit['source'],
                                     status=status, missing_codepoints=missing, issues=issues))
            key = (unit['sha'], unit['source'])
            row = fonts.setdefault(key, {'font_sha256': unit['sha'], 'selection_source': unit['source'],
                                        'status': 'no_missing_detected', 'missing_codepoints': [],
                                        'units': [], 'issues': [], '_missing_units': [], '_unknown_units': []})
            row['units'].append(unit['unit'])
            if missing:
                row['_missing_units'].append(unit['unit'])
            if status == 'unknown':
                row['_unknown_units'].append(unit['unit'])
            row['missing_codepoints'] = sorted(set(row['missing_codepoints']) | set(missing))
            row['issues'] = sorted(set(row['issues']) | set(issues))
            if status == 'unknown' or row['status'] == 'unknown':
                row['status'] = 'unknown'
            elif status == 'warning':
                row['status'] = 'warning'
        current_sources = {'selector_sha256': _sha(util.__file__), 'diagnostic_sha256': _sha(__file__)}
        if current_sources != self.source_identity:
            for row in unit_results:
                row['status'], row['missing_codepoints'] = 'unknown', []
                row['issues'] = sorted(set(row['issues']) | {'diagnostic_source_changed_during_cut'})
            for row in fonts.values():
                row['status'], row['missing_codepoints'], row['_missing_units'] = 'unknown', [], []
                row['_unknown_units'] = list(row['units'])
                row['issues'] = sorted(set(row['issues']) | {'diagnostic_source_changed_during_cut'})
        warnings = []
        for row in fonts.values():
            if row['missing_codepoints']:
                warnings.append({'code': 'fallback_without_coverage' if 'fallback_without_coverage' in row['issues'] else 'chosen_font_missing_glyphs',
                                 'font_sha256': row['font_sha256'], 'missing_count': len(row['missing_codepoints']),
                                 'missing_codepoints': row['missing_codepoints'], 'affected_units': row['_missing_units']})
            if row['status'] == 'unknown':
                warnings.append({'code': 'font_coverage_unknown', 'font_sha256': row['font_sha256'], 'affected_units': row['_unknown_units']})
        rows = [{k: v for k, v in row.items() if not k.startswith('_')} for row in fonts.values()]
        status = ('not_applicable' if not rows else 'unknown' if any(r['status'] == 'unknown' for r in rows)
                  else 'warning' if warnings else 'no_missing_detected')
        return {'schema': 1, 'index_base': 0, 'caption_index_scope': 'original_spec', 'advisory': True, 'status': status, 'method': 'util-cmap-formats4-12-v1',
                'fonts': rows, 'units': unit_results, 'warnings': warnings,
                'source_identity': self.source_identity,
                'scope': 'Cmap mappings only; not shaping, glyph appearance or release-quality proof.'}
