"""Storyboard previews: a model-free layout and timing check.

Each still is shown whole (contained, never cropped) over a blurred copy of its own pixels, composed once and
held for exactly its shot's frames. No cutout model is imported, no session is built, and no matte or layer is written, so a
storyboard of new stills is ready in seconds. It previews order, timing and captions only: it shows no
actor motion and says nothing about final framing, and it is never release-quality output.
"""
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

SUPPORTED_KINDS = ('still', 'clip')
CLIP_DIR = 'storyboard-clips'   # every storyboard part (stills, clips, title) lives here, never in clips/


def check_output_folder(out):
    """Refuse a folder that already holds another mode's cut: a storyboard must never replace a draft or
    normal first-cut.mp4 or report.json. A report without a mode, or a movie without a report, counts as another
    mode. quick --storyboard writes to OUT/storyboard, so it never meets this."""
    import json
    report, movie = os.path.join(out, 'report.json'), os.path.join(out, 'first-cut.mp4')
    if os.path.exists(report):
        try:
            with open(report) as f:
                mode = json.load(f).get('mode')
        except (OSError, ValueError, AttributeError):
            mode = None
        if mode != 'storyboard':
            raise ValueError(f'{out} holds a {mode or "non-storyboard"} cut; choose another folder for the storyboard')
    elif os.path.exists(movie):
        raise ValueError(f'{out} holds a first-cut.mp4 without a report; choose another folder for the storyboard')


def unsupported(shots):
    """Names and kinds of shots a storyboard cannot show (rigs and talking shots need their own renderers)."""
    return [(s.get('name'), s.get('kind', 'still')) for s in shots if s.get('kind', 'still') not in SUPPORTED_KINDS]


def compose(src, res):
    """The preview frame: the whole source centred over a blurred, cover-scaled copy of itself (res*16/9 x res)."""
    from PIL import Image, ImageFilter
    w, h = res * 16 // 9, res
    with Image.open(src) as im:
        im = im.convert('RGB')
        sw, sh = im.size
        cover = max(w / sw, h / sh)
        bg = im.resize((max(w, round(sw * cover)), max(h, round(sh * cover))), Image.BILINEAR)
        left, top = (bg.width - w) // 2, (bg.height - h) // 2
        bg = bg.crop((left, top, left + w, top + h)).filter(ImageFilter.GaussianBlur(res / 27))
        fit = min(w / sw, h / sh)
        fg = im.resize((max(1, round(sw * fit)), max(1, round(sh * fit))), Image.LANCZOS)
    bg.paste(fg, ((w - fg.width) // 2, (h - fg.height) // 2))
    return bg


def contain_filter(res):
    """ffmpeg filter for a moving source: the whole picture over a blurred, cover-scaled copy of itself."""
    w, h = res * 16 // 9, res
    return (f'split=2[bg][fg];[bg]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},'
            f'boxblur={max(1, res // 27)}:2[b];[fg]scale={w}:{h}:force_original_aspect_ratio=decrease[f];'
            f'[b][f]overlay=(W-w)/2:(H-h)/2,setsar=1,format=yuv420p')


def render_clip(shot, out, fps=24, res=540):
    """An imported clip for the storyboard: same frames and trims as clips.render_clip, but contained, not
    cropped, for both the video and its after_still tail."""
    n = int(shot['frames'])
    cf = min(n, int(round(shot.get('clip_seconds', n / fps) * fps)))
    video = f'fps={fps},trim=end_frame={cf},setpts=PTS-STARTPTS'
    if shot.get('after_still') and n > cf:
        tail = out[:-4] + '-tail.png'
        compose(shot['after_still'], res).save(tail, compress_level=1)
        fc = (f'[0:v]{video},{contain_filter(res)}[a];'
              f'[1:v]setsar=1,format=yuv420p,loop=loop={max(0, n - cf - 1)}:size=1:start=0,fps={fps},'
              f'trim=end_frame={n - cf},setpts=PTS-STARTPTS[t];[a][t]concat=n=2:v=1[o]')
        cmd = ['ffmpeg', '-v', 'error', '-y', '-i', shot['src'], '-framerate', str(fps), '-i', tail,
               '-filter_complex', fc, '-map', '[o]']
    else:
        cmd = ['ffmpeg', '-v', 'error', '-y', '-i', shot['src'], '-filter_complex',
               f'[0:v]{video},{contain_filter(res)},tpad=stop_mode=clone:stop={n - cf}[o]', '-map', '[o]']
    subprocess.run(cmd + ['-frames:v', str(n), '-an', '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '20',
                          '-pix_fmt', 'yuv420p', out], check=True)
    return out


class StoryboardBackend:
    """Renders still shots for `cut(..., storyboard=True)`; other supported kinds use the usual clip path."""
    renderer = 'storyboard'

    def __init__(self, workers=None):
        self.workers = workers or os.cpu_count() or 1   # light, single-threaded encodes: one per CPU

    def render_one(self, shot, path, fps, res):
        frame = path[:-4] + '.png'
        compose(shot['src'], res).save(frame, compress_level=1)   # composed once, then held for the shot's frames
        n = int(shot['frames'])
        # decoded and converted once, then repeated by the loop filter (-loop 1 would re-read it every frame)
        cmd = ['ffmpeg', '-v', 'error', '-y', '-framerate', str(fps), '-i', frame,
               '-frames:v', str(n), '-an', '-vf', f'setsar=1,format=yuv420p,loop=loop={n - 1}:size=1:start=0',
               '-c:v', 'libx264', '-threads', '1', '-preset', 'ultrafast', '-tune', 'stillimage', '-crf', '20', path]
        subprocess.run(cmd, check=True)
        return path

    def render_stills(self, shots, out, fps, res):
        directory = os.path.join(out, CLIP_DIR)
        os.makedirs(directory, exist_ok=True)
        paths = [None] * len(shots)
        jobs = {i: os.path.join(directory, f'{i:03d}-{s["name"]}.mp4')
                for i, s in enumerate(shots) if s.get('kind', 'still') == 'still'}
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            done = {i: pool.submit(self.render_one, shots[i], p, fps, res) for i, p in jobs.items()}
            for i, future in done.items():
                paths[i] = future.result()
        return paths
