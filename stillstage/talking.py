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
    with Image.open(image_path) as source:
        image = source.convert('RGBA')
    if (box is None) == (not estimate):
        raise ValueError('provide exactly one of mouth_box or estimate=True')
    box = estimate_mouth_box(image) if estimate else mouth_box(image, box)
    # Validate strength before creating an output directory.
    warp_frame(image, box, poses[0], strength)
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=False)
    for index, pose in enumerate(poses):
        warp_frame(image, box, pose, strength).save(dest / f'{index:06d}.png')
    return {'fps': fps, 'frames': len(poses), 'mouth_box': list(box),
            'estimated': estimate, 'outside_region': 'decoded RGBA pixels exact in PNG frames',
            'limitations': ['small source-pixel warp only; no new teeth or mouth interior',
                            'blink track ignored; no head motion',
                            'face estimate requires manual confirmation',
                            'encoded video cannot promise pixel identity']}


def validate_shot(shot, fps=24):
    """Load and validate an explicit talking shot before starting any rendering."""
    import json
    if not isinstance(shot.get('poses'), (str, Path)):
        raise ValueError('talking shot requires a poses JSON path')
    with open(shot['poses']) as f:
        track = json.load(f)
    if not isinstance(track, dict):
        raise ValueError('poses JSON must be an object')
    track_fps, poses = validate_track(track)
    if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or track_fps != fps:
        raise ValueError('talking track fps must equal shot-list fps')
    if isinstance(shot.get('frames'), bool) or not isinstance(shot.get('frames'), int) or len(poses) != shot['frames']:
        raise ValueError('talking poses count must equal shot frames')
    with Image.open(shot['src']) as image:
        box = mouth_box(image, shot.get('mouth_box'))
        warp_frame(image, box, poses[0], shot.get('strength', 1.))
    return track, box


def render_shot(shot, out, fps=24, res=1080):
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
    track, box = validate_shot(shot, fps)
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
