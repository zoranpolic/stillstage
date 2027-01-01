"""Guard tests launch Python only; FFmpeg is never executed."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'tools/no_media_tests.py'
spec = importlib.util.spec_from_file_location('no_media', SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize('event,args', [
    ('subprocess.Popen', ('ffmpeg', ['ffmpeg', '-version'], None, None)),
    ('subprocess.Popen', ('/private/tools/ffprobe', ['/private/tools/ffprobe'], None, None)),
    ('os.system', (b'echo ready; ffmpeg -version',)),
    ('subprocess.Popen', ('/bin/sh', ['/bin/sh', '-c', 'ffprobe -version'], None, None)),
])
def test_actual_launch_events_reject_media_tools(event, args):
    guard = module.MediaGuard()
    with pytest.raises(RuntimeError, match='blocked media tool launch'):
        guard.audit(event, args)
    assert len(guard.attempts) == 1


def test_harmless_text_and_mocked_command_construction_are_allowed():
    guard = module.MediaGuard()
    guard.audit('subprocess.Popen', (sys.executable, [sys.executable, '-c', 'print("ffmpeg")'], None, None))
    guard.audit('os.system', (b'echo ffmpeg',))
    assert guard.attempts == []


@pytest.mark.parametrize('catch', [False, True])
@pytest.mark.parametrize('absolute', [False, True])
def test_real_test_runner_detects_even_caught_launch(tmp_path, catch, absolute):
    command = [str(tmp_path / 'ffmpeg') if absolute else 'ffmpeg', '-version']
    body = 'import subprocess\n'
    if catch:
        body += f'try:\n    subprocess.run({command!r})\nexcept RuntimeError:\n    pass\n'
    else:
        body += f'subprocess.run({command!r})\n'
    test = tmp_path / 'test_unguarded.py'
    test.write_text('def test_attempt():\n' + ''.join('    '+line+'\n' for line in body.splitlines()))
    env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    result = subprocess.run([sys.executable, str(SCRIPT), '-q', str(test)], env=env,
                            text=True, capture_output=True)
    assert result.returncode == 1
    assert 'Unguarded media launches: ffmpeg' in result.stderr


def test_real_runner_hides_tools_and_skips_guarded_test(tmp_path):
    test = tmp_path / 'test_guarded.py'
    test.write_text('import shutil,pytest\n@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs media tools")\ndef test_media():\n    raise AssertionError("must skip")\n')
    result = subprocess.run([sys.executable, str(SCRIPT), '-q', str(test)],
                            env=dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'),
                            text=True, capture_output=True)
    assert result.returncode == 0 and '1 skipped' in result.stdout
