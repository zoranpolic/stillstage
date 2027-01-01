"""Serial, content-based preview watcher; no daemon or publication actions."""
import hashlib
import json
import os
from pathlib import Path
import time

from .cut import load_spec, validate
from .rig.loader import SCHEMA as RIG_SCHEMA


PATH_KEYS = {'src', 'after_still', 'poses', 'manifest', 'audio',
             'retain_background_mask', 'protect_foreground_mask', 'plate', 'png'}


def fingerprint(spec_path, output):
    """Read dependencies via load_spec; include referenced JSON and its file paths."""
    spec_path, output = Path(spec_path).resolve(), Path(output).resolve()
    if spec_path == output or output in spec_path.parents:
        raise ValueError('watched spec must be outside the preview output directory')
    spec = load_spec(str(spec_path))
    validate(spec)
    files = {spec_path}
    visited = set()

    def add(value, base):
        path = (base / value).resolve()
        if path == output or output in path.parents:
            raise ValueError('watched inputs must be outside the preview output directory')
        files.add(path)
        if path.suffix.lower() == '.json' and path not in visited:
            visited.add(path)
            walk(json.loads(path.read_text()), path.parent)

    def walk(obj, base):
        if isinstance(obj, dict):
            if obj.get('schema') == RIG_SCHEMA:
                assets = obj.get('assets', [])
                if not isinstance(assets, list):
                    raise ValueError('rig assets must be a list')
                for asset in assets:
                    if not isinstance(asset, dict) or not isinstance(asset.get('path'), str):
                        raise ValueError('rig assets need file paths')
                    add(asset['path'], base)
            for key, value in obj.items():
                if isinstance(value, str) and (key in PATH_KEYS or key == 'placement'):
                    add(value, base)
                else:
                    walk(value, base)
        elif isinstance(obj, list):
            for value in obj:
                walk(value, base)
    walk(spec, spec_path.parent)
    # Hash bytes every poll: same-size edits with preserved timestamps still count.
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(str(path).encode())
        content = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                content.update(chunk)
        digest.update(content.digest())
    return digest.hexdigest()


def _publish_copy(source, target):
    """Copy a built file into a revision: a copy-on-write clone where the filesystem supports it (APFS,
    btrfs, XFS), so blocks are shared until one side changes and later rebuilds of the work file cannot change it;
    otherwise a plain copy. Returns 'reflink' (Linux, clone guaranteed), 'clone-or-copy' (macOS cp -c, which
    silently copies when cloning is unavailable) or 'copy'."""
    import platform
    import shutil
    import subprocess
    system = platform.system()
    flag = {'Darwin': ['-c'], 'Linux': ['--reflink=always']}.get(system)
    if flag:
        try:
            if subprocess.run(['cp', *flag, str(source), str(target)], capture_output=True, timeout=60).returncode == 0:
                return 'reflink' if system == 'Linux' else 'clone-or-copy'
        except (OSError, subprocess.SubprocessError):
            pass
        try:
            os.remove(target)   # a failed clone may leave a partial file
        except OSError:
            pass
    shutil.copy2(source, target)
    return 'copy'


def incremental_builder(work):
    """Build every revision in one working output with the changed-shots path, then copy the result into the
    revision's own directory. Unchanged shots are reused, so a small edit re-cuts quickly; each revision
    directory holds its own movie, report and the review images this build produced, and the revision's
    report links only to those copies. 540p on the local backend uses the draft profile."""
    import shutil
    from .cut import cut

    def build(spec, revision, backend='local', res=540):
        local = backend == 'local'
        report = cut(spec, str(work), backend=backend, res=res, changed=local, draft=local and res == 540)
        revision = Path(revision)
        published = dict(report, work=str(work))
        copies = [_publish_copy(Path(work) / 'first-cut.mp4', revision / 'first-cut.mp4')]
        published['out'] = str(revision / 'first-cut.mp4')
        for key in ('caption_sheet', 'review_sheet'):
            # Only an image this build reported is published; a stale one left in the work dir never is.
            produced = report.get(key)
            if produced and Path(produced).is_file():
                copy = revision / Path(produced).name
                copies.append(_publish_copy(produced, copy))
                published[key] = str(copy)
            else:
                published[key] = None
        published['revision_copies'] = copies
        (revision / 'report.json').write_text(json.dumps(published, indent=1))
        return published
    return build


def watch(spec_path, output=None, *, res=540, backend='local', poll=1., debounce=1.,
          builder=None, clock=time.monotonic, sleep=time.sleep, report=print, max_polls=None):
    """Build immutable separate revisions after stable input; Ctrl-C stops cleanly.

    A failed build is retried only after an input change. Invalid/missing inputs
    invalidate the pending preview and are reported once per distinct error.
    """
    if not 0 < poll < 60 or not 0 <= debounce < 60:
        raise ValueError('poll must be in (0,60); debounce in [0,60)')
    if isinstance(res, bool) or not isinstance(res, int) or res < 2 or res % 2:
        raise ValueError('res must be a positive even integer')
    spec_path = Path(spec_path).resolve()
    output = Path(output).resolve() if output else spec_path.parent / (spec_path.stem + '-preview')
    if builder is None:
        builder = incremental_builder(output / 'work')
    pending = attempted = None
    changed = 0
    error = None
    polls = 0
    try:
        while max_polls is None or polls < max_polls:
            polls += 1
            try:
                current = fingerprint(spec_path, output)
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                message = f'Waiting for valid inputs: {exc}'
                if message != error:
                    report(message)
                error, pending = message, None
            else:
                error = None
                if current != pending:
                    pending, changed = current, clock()
                if current != attempted and clock() - changed >= debounce:
                    attempted = current
                    output.mkdir(parents=True, exist_ok=True)
                    import tempfile
                    revision = tempfile.mkdtemp(prefix='preview-', dir=output)
                    report(f'Building preview: {revision}')
                    try:
                        result = builder(str(spec_path), revision, backend=backend, res=res)
                    except Exception as exc:
                        report(f'Preview failed: {exc}')
                    else:
                        try:
                            after = fingerprint(spec_path, output)
                        except (OSError, ValueError, TypeError, KeyError, AttributeError):
                            after = None
                        if after != current:
                            attempted = None
                            pending, changed = after, clock()
                            report(f'Preview STALE: {revision}; inputs changed during build; awaiting stable inputs.')
                        else:
                            report(f'Preview completed: {revision}; inspect report and picture: {result}')
            if max_polls is None or polls < max_polls:
                sleep(poll)
    except KeyboardInterrupt:
        report('Watch stopped.')
