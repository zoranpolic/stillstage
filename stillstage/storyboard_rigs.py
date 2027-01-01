"""Static rig-preview preparation. No Blender, model, source writes or output staging."""
import hashlib
import io
import re
import os
from pathlib import Path

MAX_PREVIEW_BYTES = 128 * 1024 * 1024
MAX_PREVIEW_PIXELS = 16_777_216


def _outside_output(paths, output_dir):
    if output_dir is None:
        return
    root = Path(output_dir).absolute()
    resolved = root.resolve()
    for value in paths:
        if not isinstance(value, (str, Path)):
            continue
        source = Path(value).expanduser().absolute()
        try:
            candidates = (source, source.resolve())
        except RuntimeError as exc:
            raise ValueError('rig storyboard source path cannot be resolved') from exc
        for candidate in candidates:
            if any(candidate == r or r in candidate.parents for r in (root, resolved)):
                raise ValueError('rig storyboard inputs must be outside the output directory')
        if root.exists():
            for ancestor in (source, *source.parents):
                try:
                    if os.path.samefile(root, ancestor):
                        raise ValueError('rig storyboard inputs must be outside the output directory')
                except OSError:
                    pass


def prepare(shots, fps, res, *, output_dir=None, extra_sources=()):
    """Validate every rig, then capture preview pixels before any storyboard output.

    PNG bytes hold the exact static scene rendered later, so source changes after
    this boundary cannot silently change a preview halfway through its build.
    """
    if not any(s.get('kind') == 'rig' for s in shots):
        return {}
    protected = list(extra_sources)
    for shot in shots:
        protected.extend(shot.get(k) for k in ('src', 'after_still', 'poses', 'manifest', 'placement', 'clean_patch'))
        if isinstance(shot.get('placement'), dict):
            protected.append(shot['placement'].get('plate'))
        if isinstance(shot.get('storyboard_preview'), dict):
            protected.append(shot['storyboard_preview'].get('src'))
        protected.extend(shot.get('overrides', {}).get(k) for k in
                         ('retain_background_mask', 'protect_foreground_mask'))
    _outside_output(protected, output_dir)
    from PIL import Image
    from .rig.render import preflight_shot
    from .rig.storyboard import compose_rest, UnsupportedRigPreview
    previews = {}
    for index, shot in enumerate(shots):
        if shot.get('kind') != 'rig':
            continue
        name = shot.get('name')
        if (not isinstance(name, str) or not name or name in ('.', '..')
                or any(c in name for c in '/\\') or any(ord(c) < 32 for c in name)):
            raise ValueError('rig storyboard shot name must be a single filename component')
        info = preflight_shot(shot, fps=fps, res=res)
        rig = info['rig']
        paths = [info['placement']['plate'], rig.manifest_path, *rig.assets.values()]
        paths.extend(rig.manifest_path.parent / a['path'] for a in rig.data['assets'])
        _outside_output(paths, output_dir)
        route = 'static_rest'
        try:
            scene = compose_rest(info['rig'], info['placement'],
                                 background_color=info['background_color'])
        except UnsupportedRigPreview:
            override = shot.get('storyboard_preview')
            if not isinstance(override, dict) or set(override) != {'src', 'sha256'}:
                raise ValueError('unsupported rig preview needs storyboard_preview {src, sha256}') from None
            expected = override['sha256']
            if not isinstance(expected, str) or re.fullmatch(r'[0-9a-f]{64}', expected) is None:
                raise ValueError('storyboard_preview sha256 must be a lowercase SHA-256')
            if not isinstance(override['src'], (str, Path)):
                raise ValueError('storyboard_preview src must be a path')
            with open(override['src'], 'rb') as source:
                data = source.read(MAX_PREVIEW_BYTES + 1)
            if len(data) > MAX_PREVIEW_BYTES:
                raise ValueError('storyboard_preview exceeds byte bound')
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError('storyboard_preview hash mismatch')
            with Image.open(io.BytesIO(data)) as image:
                if image.width * image.height > MAX_PREVIEW_PIXELS:
                    raise ValueError('storyboard_preview exceeds pixel bound')
                image.load()
                scene = image.convert('RGB')
            route = 'explicit_preview'
        stream = io.BytesIO()
        scene.save(stream, format='PNG', compress_level=1)
        data = stream.getvalue()
        previews[index] = {'png': data, 'mode': route,
                           'preview_sha256': hashlib.sha256(data).hexdigest(),
                           'frames': shot['frames'],
                           'ignored_animation': ['mouth', 'blink', 'idle', 'gestures', 'camera']}
    return previews


def report(previews, shots):
    return [dict({'shot': shots[i]['name']}, **{k: v for k, v in row.items() if k != 'png'})
            for i, row in sorted(previews.items())]
