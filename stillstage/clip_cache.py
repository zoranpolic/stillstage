"""Content-verified imported-clip reuse for explicit --changed cuts only."""
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
import threading
import uuid
from . import clips


def _sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def _tool():
    executable = shutil.which('ffmpeg')
    if not executable or not Path(executable).is_file():
        return None
    return {'path': str(Path(executable).resolve()), 'sha256': _sha(executable)}


class ImportedClipCache:
    def __init__(self):
        self.tool = _tool()
        self.entries = []
        self.lock = threading.Lock()

    def identity(self, shot, fps, res):
        if self.tool is None:
            return None                 # no proven encoder identity: never reuse or publish a receipt
        inputs = {name: _sha(shot[name]) for name in ('src', 'after_still') if shot.get(name)}
        recipe = {'schema': 1, 'shot': shot, 'fps': fps, 'res': res, 'inputs': inputs,
                  'tool': self.tool, 'python': list(sys.version_info[:3]), 'platform': platform.platform(),
                  'implementation': {'renderer': _sha(clips.__file__), 'cache': _sha(__file__)}}
        return hashlib.sha256(json.dumps(recipe, sort_keys=True, allow_nan=False).encode()).hexdigest()

    def render(self, shot, out, fps, res):
        identity = self.identity(shot, fps, res)
        receipt = Path(str(out) + '.imported-cache.json')
        hit = False
        if identity is not None and Path(out).is_file():
            try:
                cached = json.loads(receipt.read_text())
                hit = cached == {'schema': 1, 'identity': identity, 'output_sha256': _sha(out)}
            except (OSError, ValueError, TypeError):
                pass
        if not hit:
            clips.render_clip(shot, out, fps, res)
        if identity is not None:
            output = _sha(out)           # successful renderer must actually publish its output
            with self.lock:
                self.entries.append((shot, out, fps, res, identity, output, hit))
        return out, hit

    def finish(self):
        """Prove inputs/encoder stayed stable before publishing any new receipts."""
        if not self.entries:
            return
        if _tool() != self.tool:
            raise RuntimeError('imported-clip encoder changed; no cache proof published')
        for shot, out, fps, res, identity, output, _ in self.entries:
            if self.identity(shot, fps, res) != identity or _sha(out) != output:
                raise RuntimeError('imported-clip inputs/output changed; no cache proof published')
        for shot, out, fps, res, identity, output, hit in self.entries:
            if hit:
                continue
            receipt = Path(str(out) + '.imported-cache.json')
            temporary = receipt.with_name(receipt.name + '.tmp-' + uuid.uuid4().hex)
            temporary.write_text(json.dumps({'schema': 1, 'identity': identity, 'output_sha256': output}))
            temporary.replace(receipt)
