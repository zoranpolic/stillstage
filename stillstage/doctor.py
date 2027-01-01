"""Read-only environment checks. Never construct a model or fetch its weights."""
import importlib.metadata
import os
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
                'From a source checkout, run python -m pip install -e ".[cutout]" in this environment.')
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
    return {'ok': all(row['ok'] for row in checks), 'checks': checks,
            'cpu_count': cores, 'default_workers': min(6, cores),
            'qualification': 'Executable paths, package metadata, registered providers and existing weight files only. '
                             'No media tool or model inference was run; provider availability is not proof of node execution '
                             'or a successful cutout. default_workers is the local backend default (fast2d or Blender); '
                             'custom backends may use other defaults.'}


def format_text(report):
    lines = [f"{'OK' if row['ok'] else 'MISSING/ERROR'} {row['name']}: {row['detail']}" +
             (f"\n  Fix: {row['fix']}" if 'fix' in row else '') for row in report['checks']]
    lines.append(f"CPUs: {report['cpu_count']}; local backend default workers: {report['default_workers']}")
    lines.append(report['qualification'])
    return '\n'.join(lines)
