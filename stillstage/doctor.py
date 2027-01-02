"""Read-only environment checks. Never construct a model or fetch its weights."""
import importlib.metadata
import os
import platform
from pathlib import Path
import shutil
import socket
import sys
from contextlib import ExitStack, contextmanager
from unittest.mock import patch


@contextmanager
def _offline():
    def forbidden(*args, **kwargs):
        raise RuntimeError('doctor does not permit network access')
    with ExitStack() as stack:
        for name in ('connect', 'connect_ex'):
            stack.enter_context(patch.object(socket.socket, name, forbidden))
        stack.enter_context(patch.object(socket, 'create_connection', forbidden))
        stack.enter_context(patch.object(socket, 'getaddrinfo', forbidden))
        yield


def _version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _providers():
    import onnxruntime
    return list(onnxruntime.get_available_providers())


def _weight(name):
    # This resolver only asks rembg where an existing file lives. No session factory,
    # inference graph, download_models or downloader is invoked.
    from .prep import _existing_weight_path
    return _existing_weight_path(name)


_FONT_SAMPLES = (
    ('latin', 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'),
    ('serbian-latin', 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyzČĆĐŠŽčćđšž'),
    ('serbian-cyrillic', 'АБВГДЂЕЖЗИЈКЛЉМНЊОПРСТЋУФХЦЧЏШ'.lower() +
     'АБВГДЂЕЖЗИЈКЛЉМНЊОПРСТЋУФХЦЧЏШ'),
)


def _font_coverage():
    """Advisory file-cmap checks for this host's automatic/environment font selection."""
    from . import util
    rows = []
    requested = os.environ.get('STILLSTAGE_FONT')
    for name, text in _FONT_SAMPLES:
        row = {'name': name, 'sample': text, 'selected_font': None, 'covers_sample': None,
               'selection': 'unknown', 'checked_fonts': []}
        try:
            selected = util.font_path_for(text)
            row['selected_font'] = selected
            row['selection'] = ('environment' if requested and selected == requested
                                else 'automatic' if selected else 'pillow-default')
            candidates = list(dict.fromkeys(([selected] if selected else []) +
                              [p for p in util.FONT_CANDIDATES if os.path.isfile(p)]))
            for path in candidates:
                check = {'path': path, 'covers_sample': None}
                try:
                    if util._cmap(path) is not None:
                        check['covers_sample'] = bool(util.covers(path, text))
                    else:
                        check['unknown_reason'] = 'unreadable-or-unsupported-cmap'
                except Exception as exc:
                    check['error_type'] = type(exc).__name__
                row['checked_fonts'].append(check)
                if path == selected:
                    row['covers_sample'] = check['covers_sample']
            if row['covers_sample'] is not True:
                row['warning'] = ('The selected font is not verified to cover this sample. '
                                  'Choose a font with these characters using STILLSTAGE_FONT or cut --font.')
            if not any(c['covers_sample'] is True for c in row['checked_fonts']):
                row['candidate_warning'] = 'No checked font file was verified to cover this sample.'
        except Exception as exc:
            row['warning'] = 'Font coverage is unknown.'
            row['error_type'] = type(exc).__name__
        rows.append(row)
    return {'host': platform.node(), 'environment_font': requested, 'samples': rows,
            'advisory': True,
            'qualification': 'File cmap coverage for these samples only, not shaping or rendered-glyph QA. '
                             'Uses automatic selection and STILLSTAGE_FONT; a cut with --font may differ. '
                             'Warnings do not change doctor readiness or its exit status.'}


def inspect_environment():
    checks = []
    def add(name, ok, detail, fix=None):
        row = {'name': name, 'ok': bool(ok), 'detail': detail}
        if not ok and fix:
            row['fix'] = fix
        checks.append(row)

    add('python', sys.version_info >= (3, 10), sys.version.split()[0], 'Use Python 3.10 or newer.')
    for name in ('ffmpeg', 'ffprobe'):
        found = shutil.which(name)
        add(name, found is not None, found, f'Install {name} and put its executable on PATH.')
    versions = {}
    for name in ('rembg', 'onnxruntime'):
        try:
            versions[name] = _version(name)
            add(name, versions[name] is not None, versions[name],
                'Install the cutout extra in this environment: python -m pip install '
                '"stillstage[cutout] @ git+https://github.com/zoranpolic/stillstage", '
                'or from a source checkout, python -m pip install -e ".[cutout]".')
        except Exception as exc:
            versions[name] = None
            add(name, False, f'{type(exc).__name__}: {exc}', 'Repair this environment\'s package installation.')
    providers = None
    if versions['onnxruntime'] is not None:
        try:
            with _offline():
                providers = _providers()
            add('providers', 'CPUExecutionProvider' in providers, providers,
                'Install an onnxruntime build that registers CPUExecutionProvider.')
        except Exception as exc:
            add('providers', False, f'{type(exc).__name__}: {exc}', 'Repair the onnxruntime installation.')
    else:
        add('providers', False, 'Not checked: onnxruntime is missing.', 'Install the cutout dependencies first.')
    for name in ('isnet-general-use', 'u2net'):
        path = None
        if versions['rembg'] is not None:
            try:
                with _offline():
                    resolved = _weight(name)
                if resolved and Path(resolved).is_file() and Path(resolved).stat().st_size > 0 and os.access(resolved, os.R_OK):
                    path = str(Path(resolved))
                add('weight:' + name, path is not None, path,
                    'Provide this model\'s existing authorized .onnx weights in the rembg cache; doctor never downloads them.')
            except Exception as exc:
                add('weight:' + name, False, f'{type(exc).__name__}: {exc}',
                    'Check the rembg installation and its model-cache configuration.')
        else:
            add('weight:' + name, False, 'Not checked: rembg is missing.', 'Install the cutout dependencies first.')
    cores = os.cpu_count() or 1
    try:
        font_coverage = _font_coverage()
    except Exception as exc:
        # Font diagnostics are advisory even if importing their helper or collecting
        # host metadata fails. Core dependency checks above retain their policy.
        font_coverage = {
            'host': None, 'environment_font': os.environ.get('STILLSTAGE_FONT'), 'advisory': True,
            'error_type': type(exc).__name__,
            'samples': [{'name': name, 'sample': text, 'selected_font': None,
                         'covers_sample': None, 'selection': 'unknown', 'checked_fonts': [],
                         'warning': 'Font coverage is unknown.'} for name, text in _FONT_SAMPLES],
            'qualification': 'Font diagnostics could not be collected. Coverage is unknown; '
                             'this advisory does not change doctor readiness or its exit status.'}
    return {'ok': all(row['ok'] for row in checks), 'checks': checks,
            'cpu_count': cores, 'default_workers': min(6, cores), 'font_coverage': font_coverage,
            'qualification': 'Executable paths, package metadata, registered providers and existing weight files only. '
                             'No media tool or model inference was run; provider availability is not proof of node execution '
                             'or a successful cutout. default_workers is the local backend default (fast2d or Blender); '
                             'custom backends may use other defaults.'}


def format_text(report):
    lines = [f"{'OK' if row['ok'] else 'MISSING/ERROR'} {row['name']}: {row['detail']}" +
             (f"\n  Fix: {row['fix']}" if 'fix' in row else '') for row in report['checks']]
    lines.append(f"CPUs: {report['cpu_count']}; local backend default workers: {report['default_workers']}")
    fonts = report.get('font_coverage')
    if fonts:
        lines.append(f"Font coverage on {fonts['host'] or 'unknown host'} (advisory):")
        for row in fonts['samples']:
            status = 'OK' if row['covers_sample'] is True else 'WARNING'
            coverage = 'sample covered' if row['covers_sample'] is True else 'sample not covered' if row['covers_sample'] is False else 'coverage unknown'
            lines.append(f"{status} font:{row['name']}: {row['selected_font']} ({row['selection']}; {coverage})")
            for key in ('warning', 'candidate_warning'):
                if key in row:
                    lines.append('  ' + row[key])
        lines.append(fonts['qualification'])
    lines.append(report['qualification'])
    return '\n'.join(lines)
