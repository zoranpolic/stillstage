"""Storyboard previews: a model-free layout and timing check.

Each still is shown whole (contained, never cropped) over a blurred copy of its own pixels, composed once and
held for exactly its shot's frames. No cutout model is imported, no session is built, and no matte or layer is written, so a
storyboard of new stills is ready in seconds. It previews order, timing and captions only: it shows no
actor motion and says nothing about final framing, and it is never release-quality output.
"""
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

SUPPORTED_KINDS = ('still', 'clip', 'talking', 'rig')   # a talking shot is shown as its still, mouth unmoved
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
    """Names and kinds not handled by the storyboard preview routes."""
    return [(s.get('name'), s.get('kind', 'still')) for s in shots if s.get('kind', 'still') not in SUPPORTED_KINDS]


def camera_hint(shot):
    """The opt-in storyboard label for a shot, or None. It states the request only: a storyboard has no actor
    bounds, so it never claims to show or check the framing the real cut will choose."""
    kind = shot.get('kind', 'still')
    if kind == 'talking':
        return 'Talking shot: mouth not animated here'
    if kind != 'still':
        return None
    preset = shot.get('preset')
    if preset is None:
        return 'Auto camera: pending actor preparation'
    return f'Requested camera: {preset} \u2014 framing not evaluated'


def hint_band(res):
    """Default height of the label band above the picture: 45 px at 540p, so its text stays about 19 px tall
    after the storyboard's caption gutter scales the frame to roughly 70%."""
    return max(24, res // 12)


def hint_layout(labels, res, font_path=None):
    """(band height, font size) that holds the measured ink of every label, checked before any output.

    Starts from the default band and text size. Ink taller than the band grows the band, up to res/6; ink
    wider than the frame, or taller than res/6, shrinks the text, not below res/36 (still readable). A label
    that cannot fit either way is refused rather than painted over the picture."""
    from PIL import Image, ImageDraw
    from . import util
    w = res * 16 // 9
    band = hint_band(res)
    margin = max(2, band // 10)
    size, smallest, tallest = max(10, band * 3 // 5), max(10, res // 36), res // 6
    draw = ImageDraw.Draw(Image.new('RGB', (1, 1)))
    def ink(sz):
        boxes = [draw.textbbox((0, 0), t, font=util.font(sz, font_path, text=t)) for t in labels]
        return max(b[2] - b[0] for b in boxes), max(b[3] - b[1] for b in boxes)
    rule = max(1, res // 270)
    while True:
        iw, ih = ink(size)
        need = ih + 2 * margin + rule
        if (iw <= w - band and need <= tallest) or size <= smallest:
            break
        size -= 1
    if iw > w - band:
        raise ValueError(f'camera hint labels do not fit a {w}px wide frame in this font; choose another font')
    if need > tallest:
        raise ValueError(f'camera hint labels need a {need}px band in this font (most {tallest}px); choose another font')
    return max(band, need), size


def compose(src, res, label=None, font_path=None, layout=None):
    """The preview frame: the whole source centred over a blurred, cover-scaled copy of itself (res*16/9 x res).

    With a label, a cream band across the top carries it and the picture is contained in the area below, so
    the label never covers source pixels (captions use the gutter at the bottom)."""
    from PIL import Image, ImageDraw, ImageFilter
    w, h = res * 16 // 9, res
    if label and layout is None:
        layout = hint_layout([label], res, font_path)
    band, size = layout if label else (0, 0)
    with Image.open(src) as im:
        im = im.convert('RGB')
        sw, sh = im.size
        cover = max(w / sw, h / sh)
        bg = im.resize((max(w, round(sw * cover)), max(h, round(sh * cover))), Image.BILINEAR)
        left, top = (bg.width - w) // 2, (bg.height - h) // 2
        bg = bg.crop((left, top, left + w, top + h)).filter(ImageFilter.GaussianBlur(res / 27))
        fit = min(w / sw, (h - band) / sh)
        fg = im.resize((max(1, round(sw * fit)), max(1, round(sh * fit))), Image.LANCZOS)
    bg.paste(fg, ((w - fg.width) // 2, band + (h - band - fg.height) // 2))
    if label:
        from . import util
        draw = ImageDraw.Draw(bg)
        rule = max(1, res // 270)
        # the caption gutter's cream and ink: a dark band would read as a black bar to the dark-edge check
        draw.rectangle((0, 0, w - 1, band - 1), fill=(250, 244, 228))
        draw.rectangle((0, band - rule, w - 1, band - 1), fill=(70, 50, 35))   # rule wholly inside the band
        f = util.font(size, font_path, text=label)
        box = draw.textbbox((0, 0), label, font=f)
        room = band - rule
        draw.text((band // 2 - box[0], (room - (box[3] - box[1])) // 2 - box[1]), label, font=f, fill=(60, 40, 30))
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
              f'trim=end_frame={n - cf},setpts=PTS-STARTPTS[t];[a][t]concat=n=2:v=1,setsar=1[o]')
        cmd = ['ffmpeg', '-v', 'error', '-y', '-i', shot['src'], '-framerate', str(fps), '-i', tail,
               '-filter_complex', fc, '-map', '[o]']
    else:
        cmd = ['ffmpeg', '-v', 'error', '-y', '-i', shot['src'], '-filter_complex',
               f'[0:v]{video},{contain_filter(res)},tpad=stop_mode=clone:stop={n - cf},setsar=1[o]', '-map', '[o]']
    subprocess.run(cmd + ['-frames:v', str(n), '-an', '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '20',
                          '-pix_fmt', 'yuv420p', out], check=True)
    return out


class StoryboardBackend:
    """Renders still shots for `cut(..., storyboard=True)`, and talking shots as static images via render_one.
    Imported clips use storyboard.render_clip (contained, not cropped).
    Rig previews use a validated, captured static stage supplied by the cut."""
    renderer = 'storyboard'

    def __init__(self, workers=None, camera_hints=False, font_path=None, hint_layout=None):
        self.workers = workers or os.cpu_count() or 1   # light, single-threaded encodes: one per CPU
        self.camera_hints, self.font_path, self.hint_layout = camera_hints, font_path, hint_layout

    def render_one(self, shot, path, fps, res):
        frame = path[:-4] + '.png'
        label = camera_hint(shot) if self.camera_hints else None
        compose(shot['src'], res, label, self.font_path, self.hint_layout).save(frame, compress_level=1)   # composed once, then held
        n = int(shot['frames'])
        # decoded and converted once, then repeated by the loop filter (-loop 1 would re-read it every frame)
        cmd = ['ffmpeg', '-v', 'error', '-y', '-framerate', str(fps), '-i', frame,
               '-frames:v', str(n), '-an', '-vf', f'setsar=1,format=yuv420p,loop=loop={n - 1}:size=1:start=0,setsar=1',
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
