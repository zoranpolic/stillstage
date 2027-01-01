"""Bounded, non-generative mouth deformation of a plain still.

The rectangular mouth region is explicit in source pixels. Outside it, decoded
RGBA pixels are copied exactly. This is a limited puppet warp, not lip reading,
phoneme recognition, face reconstruction or a replacement for creative review.
"""
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# (horizontal scale, lower-jaw stretch); deliberately small deformation.
POSES = {'REST': (1., 1.), 'MBP': (1., .94), 'E': (1.06, 1.03),
         'AI': (1., 1.18), 'O': (.92, 1.12)}


def mouth_box(image, box):
    """Validate a half-open x,y,width,height source-pixel rectangle."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError('mouth_box must be [x, y, width, height]')
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in box):
        raise ValueError('mouth_box values must be integers')
    x, y, w, h = map(int, box)
    if x < 0 or y < 0 or w < 8 or h < 8 or x + w > image.width or y + h > image.height:
        raise ValueError('mouth_box must fit image and be at least 8 by 8 pixels')
    return x, y, w, h


def estimate_mouth_box(image):
    """Optional OpenCV frontal-face heuristic; caller must inspect the estimate.

    No downloads or learned image generation. Refuses zero/multiple faces.
    The lower-face estimate is not a detected or verified mouth landmark.
    """
    if not hasattr(cv2, 'data') or not hasattr(cv2, 'CascadeClassifier'):
        raise ValueError('OpenCV face cascade unavailable; provide an explicit mouth_box')
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    if cascade.empty():
        raise ValueError('OpenCV face cascade unavailable; provide an explicit mouth_box')
    gray = np.asarray(image.convert('L'))
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    if len(faces) != 1:
        raise ValueError('face estimate needs exactly one frontal face; provide an explicit mouth_box')
    x, y, w, h = map(int, faces[0])
    return mouth_box(image, [x + int(w * .25), y + int(h * .62), int(w * .5), int(h * .27)])


def warp_frame(image, box, pose='REST', strength=1.):
    """Return RGBA image with a smooth bounded inverse jaw warp inside box only."""
    if pose not in POSES:
        raise ValueError(f'unknown mouth pose: {pose}')
    if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError('strength must be finite in [0, 1]')
    x, y, w, h = mouth_box(image, box)
    result = np.array(image.convert('RGBA'))
    if pose == 'REST' or strength == 0:
        return Image.fromarray(result)
    roi = result[y:y+h, x:x+w].copy()
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    u, v = xx / (w - 1), yy / (h - 1)
    # Zero displacement on all four ROI edges; no seams or outside edits.
    falloff = np.sin(np.pi * u) ** 2 * np.sin(np.pi * v) ** 2
    sx, sy = POSES[pose]
    mx = xx - (xx - (w - 1) / 2) * (sx - 1) * falloff * strength
    my = yy - np.maximum(yy - (h - 1) * .35, 0) * (sy - 1) * falloff * strength
    warped = cv2.remap(roi, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # Explicit edge identity avoids floating point remap drift at the boundary.
    warped[[0, -1], :] = roi[[0, -1], :]
    warped[:, [0, -1]] = roi[:, [0, -1]]
    result[y:y+h, x:x+w] = warped
    return Image.fromarray(result)


def validate_track(track):
    if not isinstance(track, dict):
        raise ValueError('track must be an object')
    fps = track.get('fps')
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or not 0 < fps <= 120:
        raise ValueError('track fps must be finite in (0, 120]')
    poses = track.get('poses')
    if not isinstance(poses, list) or not poses or any(not isinstance(p, str) or p not in POSES for p in poses):
        raise ValueError('track needs a nonempty poses list using REST/MBP/E/AI/O')
    return fps, poses


def render_talking(image_path, track, output_dir, box=None, estimate=False, strength=1.):
    """Write lossless PNG frames, refusing existing output paths.

    Blink entries in the existing visemes track are intentionally ignored: this
    stage edits only the mouth rectangle. No audio is synthesized or modified.
    """
    fps, poses = validate_track(track)
    drawn = track.get('drawn')   # set only by validate_shot for mouth_mode "drawn"
    if drawn is not None:
        image = drawn['source']   # the checked, already decoded source: never re-read
    else:
        with Image.open(image_path) as source:
            image = source.convert('RGBA')
    if (box is None) == (not estimate):
        raise ValueError('provide exactly one of mouth_box or estimate=True')
    box = estimate_mouth_box(image) if estimate else mouth_box(image, box)
    if drawn is not None:
        from . import drawn_mouth
        make = lambda pose: drawn_mouth.frame(image, box, pose, drawn)
    else:
        make = lambda pose: warp_frame(image, box, pose, strength)
    # Validate (strength, or the drawn inputs) before creating an output directory.
    make(poses[0])
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=False)
    for index, pose in enumerate(poses):
        make(pose).save(dest / f'{index:06d}.png')
    if drawn is not None:
        return {'fps': fps, 'frames': len(poses), 'mouth_box': list(box), 'mode': 'drawn',
                'estimated': estimate, 'outside_region': 'decoded RGBA pixels exact outside the clean-patch mask',
                'source_sha256': drawn['source_sha256'], 'clean_patch_sha256': drawn['sha256'],
                'limitations': ['new illustrated pixels: drawn mouth shapes inside a manually made clean patch and mask',
                                'the patch must cover the whole original mouth; the tool does not check that',
                                'shapes are not fitted to the face; no teeth or tongue',
                                'poses come from the supplied track; phonemes and likeness are not verified',
                                'blink track ignored; no head motion',
                                'encoded video cannot promise pixel identity']}
    return {'fps': fps, 'frames': len(poses), 'mouth_box': list(box), 'mode': 'warp',
            'estimated': estimate, 'outside_region': 'decoded RGBA pixels exact in PNG frames',
            'limitations': ['small source-pixel warp only; no new teeth or mouth interior',
                            'blink track ignored; no head motion',
                            'face estimate requires manual confirmation',
                            'encoded video cannot promise pixel identity']}


def pose_window(shot, film_start=None):
    """Half-open [start, end) of a talking shot's poses within its track, or None for an exact-length track.

    ``poses_start`` is an explicit frame offset. ``poses_align: "film"`` uses the shot's position in the
    film (title frames included), which only a cut knows and passes as ``film_start``. The two are
    mutually exclusive, so a stale hand-typed offset cannot hide behind alignment.
    """
    has_start, has_align = 'poses_start' in shot, 'poses_align' in shot
    if has_start and has_align:
        raise ValueError('use poses_align or poses_start, not both')
    if not (has_start or has_align):
        return None
    if has_align:
        if shot['poses_align'] != 'film':
            raise ValueError('poses_align must be "film"')
        if film_start is None:
            raise ValueError('poses_align "film" needs the shot\'s film position: use it inside a cut')
        start = film_start
    else:
        start = shot['poses_start']
    if isinstance(start, bool) or not isinstance(start, int) or start < 0:
        raise ValueError('poses_start must be a nonnegative integer frame')
    frames = shot.get('frames')
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1:
        raise ValueError('talking shot frames must be a positive integer')
    return start, start + frames


DRAWN_ONLY = ('clean_patch', 'clean_patch_sha256', 'mouth_colors', 'mouth_smile')


def validate_shot(shot, fps=24, film_start=None, expect_sha256=None):
    """Load and validate an explicit talking shot before starting any rendering.

    Returns the track to render (only this shot's window of poses) and the mouth box. Tracks are never
    resampled or padded: a window the track does not cover is an error.
    """
    import hashlib
    import json
    if not isinstance(shot.get('poses'), (str, Path)):
        raise ValueError('talking shot requires a poses JSON path')
    with open(shot['poses'], 'rb') as f:
        data = f.read()   # one read: the bytes hashed are the bytes parsed
    digest = hashlib.sha256(data).hexdigest()
    if expect_sha256 is not None and digest != expect_sha256:
        raise ValueError(f'poses file {shot["poses"]} changed after the cut checked it')
    track = json.loads(data)
    if not isinstance(track, dict):
        raise ValueError('poses JSON must be an object')
    track_fps, poses = validate_track(track)
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or track_fps != fps:
        raise ValueError('talking track fps must equal shot-list fps')
    window = pose_window(shot, film_start)
    if window is None:
        if isinstance(shot.get('frames'), bool) or not isinstance(shot.get('frames'), int) or len(poses) != shot['frames']:
            raise ValueError('talking poses count must equal shot frames')
    else:
        start, end = window
        if end > len(poses):
            raise ValueError(f'poses track has {len(poses)} frames; this shot needs frames {start} to {end}')
        poses = poses[start:end]
    track = {'fps': track_fps, 'poses': poses, 'sha256': digest}   # a private copy of what was read
    mode = shot.get('mouth_mode', 'warp')
    if mode not in ('warp', 'drawn'):
        raise ValueError('mouth_mode must be "warp" or "drawn"')
    if mode == 'drawn':
        from . import drawn_mouth
        image = drawn_mouth.read_source(shot)   # hashed and decoded from one read
        box = mouth_box(image, shot.get('mouth_box'))
        track['drawn'] = dict(drawn_mouth.load(shot, box), source=image)   # checked before any output
        return track, box
    stray = [k for k in DRAWN_ONLY if k in shot]
    if stray:
        raise ValueError(f'{", ".join(stray)} only apply to mouth_mode "drawn"; this shot uses the warp')
    with Image.open(shot['src']) as image:
        box = mouth_box(image, shot.get('mouth_box'))
        warp_frame(image, box, poses[0], shot.get('strength', 1.))
    return track, box


def render_shot(shot, out, fps=24, res=1080, film_start=None, expect_sha256=None):
    """Render an explicit talking shot to MP4 without overwriting any output.

    Lossless frame preservation applies before the final fit/encode only.
    Fit with letterboxing keeps the complete source still visible.
    """
    import subprocess
    import tempfile
    output = Path(out)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if isinstance(res, bool) or not isinstance(res, int) or res < 2 or res % 2:
        raise ValueError('res must be a positive even integer')
    track, box = validate_shot(shot, fps, film_start, expect_sha256)
    width = (res * 16 // 9) // 2 * 2
    # Temporary frames are local to this call; no shared cache or source writes.
    with tempfile.TemporaryDirectory(prefix='stillstage-talking-') as tmp:
        directory = Path(tmp) / 'frames'
        render_talking(shot['src'], track, directory, box, strength=shot.get('strength', 1.))
        staged = Path(tmp) / 'talking.mp4'
        subprocess.run(['ffmpeg', '-v', 'error', '-n', '-framerate', str(fps),
                        '-i', str(directory / '%06d.png'), '-frames:v', str(shot['frames']),
                        '-vf', f'scale={width}:{res}:force_original_aspect_ratio=decrease,pad={width}:{res}:(ow-iw)/2:(oh-ih)/2,setsar=1',
                        '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', str(staged)], check=True)
        # Exclusive destination creation protects an output created during encode.
        # Copy rather than hardlink: temporary storage can be a different device.
        import shutil
        with open(output, 'xb') as target, open(staged, 'rb') as source:
            shutil.copyfileobj(source, target)
    return str(out)
