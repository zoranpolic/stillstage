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


def join_exact(parts, out, fps=24, res=1080):
    """Decode every part and pipe raw frames into one encoder: the output has exactly the sum of the parts' frames.
    (The ffmpeg concat demuxer can drop or duplicate a frame at joins when timestamps round.)"""
    RW, RH = res * 16 // 9, res
    fsz = RW * RH * 3 // 2
    enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{RW}x{RH}', '-r', str(fps),
                            '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', out], stdin=subprocess.PIPE)
    for p in parts:
        dec = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', p, '-vf', f'scale={RW}:{RH}', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-'],
                               stdout=subprocess.PIPE)
        while True:
            buf = dec.stdout.read(fsz)
            if len(buf) < fsz:
                break
            enc.stdin.write(buf)
        dec.wait()
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError('encoder failed')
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


def caption_png(text, path, res=1080, font_path=None):
    RW, RH = res * 16 // 9, res
    im = Image.new('RGBA', (RW, RH), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    f = font(RH // 15, font_path)
    body = wrap(d, text, f, RW * 0.84)
    bb = d.multiline_textbbox((0, 0), body, font=f, spacing=10)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    x0, y0 = (RW - tw) // 2 - 30, int(RH * 0.035)
    d.rounded_rectangle((x0, y0, x0 + tw + 60, y0 + th + 44), radius=18, fill=(252, 247, 232, 238), outline=(70, 50, 35, 255), width=3)
    d.multiline_text((x0 + 30, y0 + 18), body, font=f, fill=(45, 32, 25, 255), spacing=10)
    im.save(path)
    return path


def finish(raw, out, total, captions, workdir, fps=24, res=1080, audio=None, font_path=None):
    """Overlay caption panels in their frame windows and add audio padded or trimmed to the film length."""
    caps = [c for c in captions if c['start'] < total]
    inputs, filt, last = ['-i', raw], [], '0:v'
    os.makedirs(workdir, exist_ok=True)
    for k, c in enumerate(caps):
        p = caption_png(c['text'], os.path.join(workdir, f'cap{k:03d}.png'), res, font_path)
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
