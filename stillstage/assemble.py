"""Title card, frame-exact join, captions and audio."""
import os, subprocess
from PIL import Image, ImageDraw
from .util import font


def title_card(text, frames, out_png, out_mp4, fps=24, res=1080, font_path=None,
               bg=(250, 244, 228), fg=(60, 40, 30)):
    RW, RH = res * 16 // 9, res
    im = Image.new('RGB', (RW, RH), bg)
    d = ImageDraw.Draw(im)
    lines = text.split('\n')
    for li, ln in enumerate(lines):
        size = RH // 9 if li == 0 else RH // 18
        f = font(size, font_path)
        while d.textlength(ln, font=f) > RW * 0.86 and size > 12:
            size -= 4; f = font(size, font_path)
        d.text((RW // 2, RH // 2 + (li - (len(lines) - 1) / 2) * RH * 0.16), ln, fill=fg, font=f, anchor='mm')
    im.save(out_png)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-loop', '1', '-i', out_png, '-frames:v', str(frames), '-r', str(fps),
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', out_mp4], check=True)
    return out_mp4


def transition_spec(value):
    """Normalize an incoming transition; frame budgets never overlap shot boundaries."""
    if value is None or value == 'cut':
        return ('cut', 0)
    if not isinstance(value, dict) or set(value) != {'type', 'frames'}:
        raise ValueError('transition must be cut or {type, frames}')
    kind, frames = value['type'], value['frames']
    if kind not in ('dissolve', 'dip-to-black'):
        raise ValueError('unknown transition type')
    minimum = 3 if kind == 'dip-to-black' else 2
    if type(frames) is not int or frames < minimum:
        raise ValueError(f'{kind} transition needs at least {minimum} integer frames')
    return kind, frames


def validate_transitions(transitions, frame_counts):
    if len(transitions) != len(frame_counts):
        raise ValueError('one transition is required per part')
    normalized = [transition_spec(t) for t in transitions]
    for i, (kind, duration) in enumerate(normalized):
        if duration and i == 0:
            raise ValueError('first part has no preceding frame for a transition')
        if duration > frame_counts[i]:
            raise ValueError(f'part {i}: transition exceeds incoming frame budget')
    return normalized


def _transition_frame(previous, incoming, kind, index, duration, width, height):
    import numpy as np
    # Blend in YUV with limited-range black, preserving neutral chroma.
    old = np.frombuffer(previous, dtype=np.uint8).astype(np.float32)
    new = np.frombuffer(incoming, dtype=np.uint8).astype(np.float32)
    t = index / (duration - 1)
    if kind == 'dissolve':
        mixed = old * (1 - t) + new * t
    else:
        midpoint = (duration - 1) // 2
        black = np.full(old.shape, 128, dtype=np.float32)
        black[:width * height] = 16
        if index <= midpoint:
            weight = index / midpoint
            mixed = old * (1 - weight) + black * weight
        else:
            weight = (index - midpoint) / (duration - 1 - midpoint)
            mixed = black * (1 - weight) + new * weight
    return np.rint(mixed).clip(0, 255).astype(np.uint8).tobytes()


def join_exact(parts, out, fps=24, res=1080, transitions=None):
    """Join without shortening: transitions replace the incoming shot's first N frames.

    Dissolves start at the preceding final frame and end at incoming frame N-1.
    Dip-to-black additionally visits full black. No preceding frames are removed.
    """
    parts = list(parts)
    normalized = [('cut', 0)] * len(parts)
    if transitions is not None:
        import json
        counts = []
        for p in parts:
            result = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                                     '-count_frames', '-show_entries', 'stream=nb_read_frames',
                                     '-of', 'json', p], check=True, capture_output=True, text=True)
            counts.append(int(json.loads(result.stdout)['streams'][0]['nb_read_frames']))
        normalized = validate_transitions(transitions, counts)
    RW, RH = res * 16 // 9, res
    fsz = RW * RH * 3 // 2
    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{RW}x{RH}', '-r', str(fps),
                            '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', out], stdin=subprocess.PIPE)
    previous = None
    try:
        for p, (kind, duration) in zip(parts, normalized):
            dec = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', p, '-vf', f'scale={RW}:{RH}', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-'],
                                   stdout=subprocess.PIPE)
            anchor, index = previous, 0
            try:
                while True:
                    buf = dec.stdout.read(fsz)
                    if not buf:
                        break
                    if len(buf) != fsz:
                        raise RuntimeError('decoder returned a partial frame')
                    if index < duration:
                        buf = _transition_frame(anchor, buf, kind, index, duration, RW, RH)
                    enc.stdin.write(buf)
                    previous, index = buf, index + 1
                if dec.wait() != 0:
                    raise RuntimeError('decoder failed')
            finally:
                dec.stdout.close()
                if dec.poll() is None:
                    dec.kill()
                    dec.wait()
        enc.stdin.close()
        if enc.wait() != 0:
            raise RuntimeError('encoder failed')
    finally:
        if not enc.stdin.closed:
            enc.stdin.close()
        if enc.poll() is None:
            enc.kill()
            enc.wait()
    return out


def wrap(d, text, f, width):
    lines, cur = [], ''
    for w in text.split():
        t = (cur + ' ' + w).strip()
        if cur and d.textlength(t, font=f) > width:
            lines.append(cur); cur = w
        else:
            cur = t
    lines.append(cur)
    return '\n'.join(lines)


def caption_geometry(text, res=1080, font_path=None, position='top'):
    """Shared panel geometry for placement checks and drawing (inclusive bounds)."""
    if position not in ('top', 'bottom'):
        raise ValueError("caption position must be top or bottom")
    RW, RH = res * 16 // 9, res
    if RH < 64:
        raise ValueError('caption resolution must be at least 64')
    d = ImageDraw.Draw(Image.new('RGBA', (1, 1)))
    size = max(1, RH // 15)
    while True:
        f = font(size, font_path)
        body = wrap(d, text, f, RW * 0.84)
        bb = d.multiline_textbbox((0, 0), body, font=f, spacing=10)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        if tw + 60 < RW and th + 44 < RH - 2 * int(RH * 0.035):
            break
        if size == 1:
            raise ValueError('caption text cannot fit the frame')
        size -= 1
    x0 = (RW - tw) // 2 - 30
    y0 = int(RH * 0.035)
    if position == 'bottom':
        y0 = RH - 1 - y0 - (th + 44)
    return {'panel': (x0, y0, x0 + tw + 60, y0 + th + 44),
            'origin': (x0 + 30 - bb[0], y0 + 18 - bb[1]),
            'body': body, 'font': f}


def caption_png(text, path, res=1080, font_path=None, position='top'):
    RW, RH = res * 16 // 9, res
    im = Image.new('RGBA', (RW, RH), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    g = caption_geometry(text, res, font_path, position)
    d.rounded_rectangle(g['panel'], radius=18, fill=(252, 247, 232, 238), outline=(70, 50, 35, 255), width=3)
    d.multiline_text(g['origin'], g['body'], font=g['font'], fill=(45, 32, 25, 255), spacing=10)
    im.save(path)
    return path


def finish(raw, out, total, captions, workdir, fps=24, res=1080, audio=None, font_path=None):
    """Overlay caption panels in their frame windows and add audio padded or trimmed to the film length."""
    caps = [c for c in captions if c['start'] < total]
    inputs, filt, last = ['-i', raw], [], '0:v'
    os.makedirs(workdir, exist_ok=True)
    for k, c in enumerate(caps):
        p = caption_png(c['text'], os.path.join(workdir, f'cap{k:03d}.png'), res, font_path, position=c.get('caption_pos', 'top'))
        inputs += ['-i', p]
        filt.append(f"[{last}][{k + 1}:v]overlay=0:0:enable='between(n,{c['start']},{min(c['end'], total) - 1})'[v{k}]")
        last = f'v{k}'
    cmd = ['ffmpeg', '-v', 'error', '-y'] + inputs + (['-i', audio] if audio else [])
    cmd += ['-filter_complex', ';'.join(filt), '-map', f'[{last}]'] if filt else ['-map', '0:v']
    if audio:
        cmd += ['-map', f'{len(caps) + 1}:a', '-af', 'apad', '-t', f'{total / fps:.6f}', '-c:a', 'aac', '-b:a', '256k']
    cmd += ['-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', out]
    subprocess.run(cmd, check=True)
    return out
