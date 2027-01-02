"""Neutral offline diagnostics; no inference or media processes."""
import json
import socket
import sys
import types
import pytest
from stillstage import cli, doctor


def dependencies(monkeypatch):
    monkeypatch.setattr(doctor, '_version', lambda name: 'test-version')
    monkeypatch.setattr(doctor.shutil, 'which', lambda name: '/tools/' + name)
    monkeypatch.setattr(doctor, '_providers', lambda: ['CPUExecutionProvider', 'CoreMLExecutionProvider'])


@pytest.mark.real_weight_lookup
def test_existing_weights_use_resolver_without_session_or_download(tmp_path, monkeypatch):
    dependencies(monkeypatch)
    from stillstage import prep
    calls = []
    def forbidden(*a, **kw):
        pytest.fail('model construction/inference/download must not run')
    classes = []
    for model in prep.DEFAULT_MODELS:
        path = tmp_path / (model + '.onnx'); path.write_bytes(b'fixture, not a model')
        def resolve(cls, filename, _path=path):
            calls.append(filename)
            return str(_path)
        classes.append(type('Existing', (), {'name': classmethod(lambda cls, _name=model: _name),
                                            'resolve_existing': classmethod(resolve),
                                            'download_models': classmethod(forbidden)}))
    fake = types.ModuleType('rembg.sessions'); fake.sessions_class = classes
    monkeypatch.setitem(sys.modules, 'rembg.sessions', fake)
    monkeypatch.setattr(prep, '_session', forbidden)
    monkeypatch.setattr(doctor.os, 'cpu_count', lambda: 12)
    report = doctor.inspect_environment()
    assert report['ok'] and report['default_workers'] == 6
    assert calls == ['isnet-general-use.onnx', 'u2net.onnx']
    assert 'not proof of node execution' in report['qualification']


def test_missing_packages_skip_import_and_weight_checks(monkeypatch):
    monkeypatch.setattr(doctor, '_version', lambda name: None)
    monkeypatch.setattr(doctor.shutil, 'which', lambda name: None)
    monkeypatch.setattr(doctor, '_providers', lambda: pytest.fail('must not import missing runtime'))
    monkeypatch.setattr(doctor, '_weight', lambda name: pytest.fail('must not import missing rembg'))
    report = doctor.inspect_environment()
    assert not report['ok']
    checks = {row['name']: row for row in report['checks']}
    assert not checks['ffmpeg']['ok'] and not checks['ffprobe']['ok']
    assert 'PATH' in checks['ffmpeg']['fix']
    assert all('fix' in row for row in report['checks'] if not row['ok'])
    for name in ('rembg', 'onnxruntime'):
        fix = checks[name]['fix']
        assert '"stillstage[cutout] @ git+https://github.com/zoranpolic/stillstage"' in fix
        assert 'pip install -e ".[cutout]"' in fix


def test_missing_or_directory_weights_are_not_ready(tmp_path, monkeypatch):
    dependencies(monkeypatch)
    monkeypatch.setattr(doctor, '_weight', lambda name: str(tmp_path) if name == 'u2net' else None)
    monkeypatch.setattr(doctor.os, 'cpu_count', lambda: None)
    report = doctor.inspect_environment()
    assert not report['ok'] and report['cpu_count'] == report['default_workers'] == 1
    assert all(not row['ok'] for row in report['checks'] if row['name'].startswith('weight:'))


def test_provider_import_failure_is_actionable_and_network_guard_restores(monkeypatch):
    dependencies(monkeypatch)
    original = socket.getaddrinfo
    def attempt_network():
        socket.getaddrinfo('example.invalid', 443)
    monkeypatch.setattr(doctor, '_providers', attempt_network)
    monkeypatch.setattr(doctor, '_weight', lambda name: None)
    report = doctor.inspect_environment()
    row = next(row for row in report['checks'] if row['name'] == 'providers')
    assert not row['ok'] and 'does not permit network' in row['detail']
    assert socket.getaddrinfo is original


def test_no_cpu_provider_is_unqualified(monkeypatch):
    dependencies(monkeypatch)
    monkeypatch.setattr(doctor, '_providers', lambda: ['CoreMLExecutionProvider'])
    monkeypatch.setattr(doctor, '_weight', lambda name: None)
    row = next(row for row in doctor.inspect_environment()['checks'] if row['name'] == 'providers')
    assert not row['ok']


@pytest.mark.parametrize('ready', [False, True])
def test_cli_json_and_exit_code(monkeypatch, capsys, ready):
    report = {'ok': ready, 'checks': [], 'cpu_count': 2, 'default_workers': 2, 'qualification': 'not inference'}
    monkeypatch.setattr(doctor, 'inspect_environment', lambda: report)
    assert cli.main(['doctor', '--json']) == (0 if ready else 1)
    assert json.loads(capsys.readouterr().out) == report


def test_cli_text_includes_fixes(monkeypatch, capsys):
    report = {'ok': False, 'checks': [{'name': 'ffprobe', 'ok': False, 'detail': None, 'fix': 'Put ffprobe on PATH.'}],
              'cpu_count': 2, 'default_workers': 2, 'qualification': 'Not inference.'}
    monkeypatch.setattr(doctor, 'inspect_environment', lambda: report)
    assert cli.main(['doctor']) == 1
    assert 'Fix: Put ffprobe on PATH.' in capsys.readouterr().out


def test_provider_query_does_not_construct_session(monkeypatch):
    fake = types.ModuleType('onnxruntime')
    fake.get_available_providers = lambda: ['CPUExecutionProvider']
    fake.InferenceSession = lambda *a, **kw: pytest.fail('must not create a graph')
    monkeypatch.setitem(sys.modules, 'onnxruntime', fake)
    assert doctor._providers() == ['CPUExecutionProvider']
