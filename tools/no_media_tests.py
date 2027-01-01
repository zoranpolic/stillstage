"""Run pytest with media tools unavailable and reject unguarded tool launches."""
import os
from pathlib import Path
import shlex
import sys
import tempfile

TOOLS = {'ffmpeg', 'ffprobe', 'ffmpeg.exe', 'ffprobe.exe'}


def _tool(command):
    try:
        name = os.path.basename(os.fsdecode(command)).lower()
    except TypeError:
        return None
    return name if name in TOOLS else None


def _shell_tool(command):
    """Recognize literal command positions, not harmless arguments such as echo ffmpeg."""
    try:
        lexer = shlex.shlex(os.fsdecode(command), posix=True, punctuation_chars=';&|()')
        lexer.whitespace_split = True
        tokens = list(lexer)
    except (TypeError, ValueError):
        return None
    first = True
    for token in tokens:
        if token and all(c in ';&|()' for c in token):
            first = True
        elif first:
            if token in ('exec', 'command') or ('=' in token and not token.startswith('/')):
                continue
            first = False
            if _tool(token):
                return _tool(token)
    return None


class MediaGuard:
    def __init__(self):
        self.active = True
        self.attempts = []
        self.current_test = None

    def audit(self, event, args):
        if not self.active:
            return
        tool = None
        if event in ('subprocess.Popen', 'os.posix_spawn', 'os.exec'):
            tool = _tool(args[0])
            if event == 'subprocess.Popen' and not tool:
                argv = args[1]
                if (isinstance(argv, (list, tuple)) and len(argv) >= 3
                        and os.path.basename(os.fsdecode(argv[0])) in ('sh', 'bash', 'dash')
                        and argv[1] == '-c'):
                    tool = _shell_tool(argv[2])
        elif event == 'os.system':
            tool = _shell_tool(args[0])
        if tool:
            self.attempts.append(tool + (' @ ' + self.current_test if self.current_test else ''))
            raise RuntimeError(f'blocked media tool launch: {tool}; skip integration tests when tools are absent')


class _TestContext:
    def __init__(self, guard):
        self.guard = guard

    def pytest_runtest_logstart(self, nodeid, location):
        self.guard.current_test = nodeid

    def pytest_runtest_logfinish(self, nodeid, location):
        self.guard.current_test = None


def main(arguments=None):
    # Match python -m pytest: test this checkout even when the venv has another editable install.
    old_import_path = list(sys.path)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import pytest
    guard = MediaGuard()
    sys.addaudithook(guard.audit)
    old_path = os.environ.get('PATH')
    try:
        with tempfile.TemporaryDirectory(prefix='no-media-tools-') as empty:
            os.environ['PATH'] = empty
            status = pytest.main(sys.argv[1:] if arguments is None else arguments, plugins=[_TestContext(guard)])
    finally:
        guard.active = False
        sys.path[:] = old_import_path
        if old_path is None:
            os.environ.pop('PATH', None)
        else:
            os.environ['PATH'] = old_path
    if guard.attempts:
        print('Unguarded media launches: ' + ', '.join(guard.attempts), file=sys.stderr)
        return 1  # Even a test that catches the guard exception cannot hide the attempt.
    return int(status)


if __name__ == '__main__':
    raise SystemExit(main())
