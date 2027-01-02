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
        f = font(size, font_path, ln)
        while d.textlength(ln, font=f) > RW * 0.86 and size > 12:
            size -= 4; f = font(size, font_path, ln)
        d.text((RW // 2, RH // 2 + (li - (len(lines) - 1) / 2) * RH * 0.16), ln, fill=fg, font=f, anchor='mm')
    im.save(out_png)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-loop', '1', '-i', out_png, '-frames:v', str(frames), '-r', str(fps),
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-vf', 'setsar=1', out_mp4], check=True)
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


# x264 settings. raw.mp4 is an intermediate that finish() re-encodes, so it is written with the fastest
# preset at near-transparent quality; the finished film uses veryfast at a lower CRF, which on an observed
# 33.5 s illustrated cut matched the old two-pass medium/crf18 chain within 0.3 dB PSNR in under half the time.
JOIN_X264 = ['-preset', 'ultrafast', '-crf', '12']
FINISH_X264 = ['-preset', 'veryfast', '-crf', '14']
# Drafts finish with ultrafast. At crf 14 that made a 6-minute 540p draft about 490 MB; crf 20 encoded slightly
# faster at about 300 MB, and at 540p looked the same in side-by-side crops (44 dB PSNR against crf 14).
DRAFT_FINISH_CRF = '20'


JOIN_LOOKAHEAD = 3
JOIN_QUEUE_FRAMES = 48
# Byte budget per reader queue: current shot + JOIN_LOOKAHEAD ahead = 4 queues. 48 frames fit at 540p
# (about 37 MB each) and 1080p (about 149 MB each); at 4K a queue holds 13 frames. This bounds the queues,
# not total memory (decoders, encoder and in-flight frames come on top).
JOIN_QUEUE_BYTES = 160 * 1024 * 1024


class _FrameReader:
    """One shot's decoder, read on its own thread into a bounded queue of whole yuv420p frames."""

    def __init__(self, path, RW, RH, fsz):
        import queue
        import threading
        self.fsz = fsz
        self.q = queue.Queue(maxsize=max(2, min(JOIN_QUEUE_FRAMES, JOIN_QUEUE_BYTES // fsz)))
        self.stopped = threading.Event()
        self.proc = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', path, '-vf', f'scale={RW}:{RH}', '-f', 'rawvideo',
                                      '-pix_fmt', 'yuv420p', '-'], stdout=subprocess.PIPE)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _put(self, item):
        import queue
        while not self.stopped.is_set():
            try:
                self.q.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _run(self):
        try:
            while not self.stopped.is_set():
                buf = self.proc.stdout.read(self.fsz)
                if not buf:
                    break
                if len(buf) != self.fsz:
                    self._put(RuntimeError('decoder returned a partial frame'))
                    return
                if not self._put(buf):
                    return
            if self.stopped.is_set():
                return
            self._put(None if self.proc.wait() == 0 else RuntimeError('decoder failed'))
        except Exception as error:   # a broken pipe or similar ends this shot with an error for the joiner
            self._put(RuntimeError(f'decoder read failed: {error}'))

    def frames(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield item

    def stop(self):
        """Stop the decoder and reader thread. Returns a list of problems (empty when both really ended)."""
        self.stopped.set()
        problems = []
        if self.proc.poll() is None:
            self.proc.kill()
        try:
            self.proc.wait(timeout=10)   # reap first: once the process is gone the reader's read() returns
        except subprocess.TimeoutExpired:
            problems.append(f'decoder {self.proc.pid} not reaped after kill')
        try:
            self.proc.stdout.close()
        except Exception as error:
            problems.append(f'decoder output close failed: {error}')
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            problems.append('decoder reader thread still running')
        return problems

def join_exact(parts, out, fps=24, res=1080, transitions=None, encode_preset=None, encoder_cmd=None, max_frames=None):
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
    # encoder_cmd: a whole ffmpeg command reading yuv420p frames on stdin (drafts pipe straight into finish).
    enc = subprocess.Popen(encoder_cmd or ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{RW}x{RH}', '-r', str(fps),
                            '-i', '-', '-c:v', 'libx264', *( ['-preset', encode_preset, '-crf', '12'] if encode_preset else JOIN_X264), '-pix_fmt', 'yuv420p', '-vf', 'setsar=1', out], stdin=subprocess.PIPE)
    previous, written, done = None, 0, False
    # Decoders run ahead of the encoder (up to JOIN_LOOKAHEAD shots, JOIN_QUEUE_FRAMES frames each), so the
    # per-shot ffmpeg start-up and decode overlap the encode instead of adding up shot after shot.
    readers = {}
    problems = []   # cleanup problems; every owned reader and the encoder are always targeted

    def start(i):
        if i < len(parts) and i not in readers:
            readers[i] = _FrameReader(parts[i], RW, RH, fsz)

    def stop(reader):
        try:
            problems.extend(reader.stop())
        except Exception as error:
            problems.append(f'reader stop failed: {error!r}')

    def guarded(label, action):
        try:
            action()
        except BrokenPipeError:
            pass
        except Exception as error:
            problems.append(f'{label} failed: {error!r}')
    try:
        for i, (p, (kind, duration)) in enumerate(zip(parts, normalized)):
            if max_frames is not None and written >= max_frames:
                break
            for j in range(i, i + 1 + JOIN_LOOKAHEAD):
                start(j)
            reader = readers.pop(i)
            anchor, index = previous, 0
            try:
                for buf in reader.frames():
                    if index < duration:
                        buf = _transition_frame(anchor, buf, kind, index, duration, RW, RH)
                    enc.stdin.write(buf)
                    previous, index, written = buf, index + 1, written + 1
                    if max_frames is not None and written >= max_frames:
                        break
            finally:
                stop(reader)
        while readers:
            stop(readers.pop(next(iter(readers))))
        if problems:
            raise RuntimeError('join cleanup failed: ' + '; '.join(problems))
        enc.stdin.close()
        if enc.wait() != 0:
            raise RuntimeError('encoder failed')
        done = True
    except BaseException as primary:
        cleanup_notes = problems
        while readers:
            stop(readers.pop(next(iter(readers))))
        if not done and enc.poll() is None:
            guarded('encoder kill', enc.kill)   # before closing stdin, so a failed join never finishes a playable file
        if not enc.stdin.closed:
            guarded('encoder input close', enc.stdin.close)
        if enc.poll() is None:
            guarded('encoder kill', enc.kill)
        guarded('encoder wait', lambda: enc.wait(timeout=10))
        if cleanup_notes and not str(primary).startswith('join cleanup failed'):
            primary.cleanup_problems = list(cleanup_notes)   # the original failure stays primary
            if hasattr(primary, 'add_note'):
                primary.add_note('join cleanup problems: ' + '; '.join(cleanup_notes))
        raise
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


def caption_geometry(text, res=1080, font_path=None, position='top', side=None):
    """Shared panel geometry for placement checks and drawing (inclusive bounds)."""
    if position not in ('top', 'bottom'):
        raise ValueError("caption position must be top or bottom")
    if side not in (None, 'left', 'right'):
        raise ValueError('caption side must be left or right')
    RW, RH = res * 16 // 9, res
    if RH < 64:
        raise ValueError('caption resolution must be at least 64')
    d = ImageDraw.Draw(Image.new('RGBA', (1, 1)))
    size = max(1, RH // 15)
    while True:
        f = font(size, font_path, text)
        body = wrap(d, text, f, RW * (0.38 if side else 0.84))
        if side and '\n' not in text and len(body.splitlines()) == 2:
            words=text.split(); choices=[]
            for split in range(1,len(words)):
                lines=[' '.join(words[:split]),' '.join(words[split:])]
                widths=[d.textlength(line,font=f) for line in lines]
                if max(widths)<=RW*.38:
                    choices.append((abs(widths[0]-widths[1]),split,'\n'.join(lines)))
            if choices:body=min(choices)[2]
        bb = d.multiline_textbbox((0, 0), body, font=f, spacing=10)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        available = RW * 0.45 if side else RW
        if tw + 60 < available and th + 44 < RH - 2 * int(RH * 0.035):
            break
        if side is not None:
            raise ValueError('caption inset cannot fit at the minimum readable font')
        if size == 1:
            raise ValueError('caption text cannot fit the frame')
        size -= 1
    x0 = (RW - tw) // 2 - 30
    if side is not None:
        x0 = int(RW * 0.035) if side == 'left' else RW - int(RW * 0.035) - (tw + 60)
    y0 = int(RH * 0.035)
    if position == 'bottom':
        y0 = RH - 1 - y0 - (th + 44)
    return {'panel': (x0, y0, x0 + tw + 60, y0 + th + 44),
            'origin': (x0 + 30 - bb[0], y0 + 18 - bb[1]),
            'body': body, 'font': f, 'font_size': size, 'lines': len(body.splitlines())}


def gutter_geometry(captions, res=1080, font_path=None):
    """One constant whole-picture transform, reserved for the tallest cue panel.

    Rectangles use half-open bounds. Text ink bounds include Pillow glyph bearings;
    the opaque panel, including its outline, stays entirely below the picture.
    """
    width = res * 16 // 9
    geometries = [caption_geometry(c['text'], res, font_path, 'bottom') for c in captions]
    if not geometries:
        return {'layout': 'gutter', 'picture': [0, 0, width, res],
                'band': None, 'scale': 1., 'ink_bounds': []}
    if any(getattr(g['font'], 'size', res // 15) < max(1, res // 30) for g in geometries):
        raise ValueError('caption gutter text is too long for readable type')
    band_top = min(g['panel'][1] for g in geometries)
    gap = max(2, res // 100)
    # Even multiples of 16:9 preserve aspect exactly and suit yuv420p.
    unit = min(width // 16, (band_top - gap) // 9)
    unit -= unit % 2
    pw, ph = 16 * unit, 9 * unit
    if unit < 2 or ph < res / 2:
        raise ValueError('caption gutter must retain at least half the picture height; split long cues')
    # yuv420p pad offsets are chroma-aligned: report exactly those even offsets.
    x = ((width - pw) // 2) // 2 * 2
    y = ((band_top - gap - ph) // 2) // 2 * 2
    draw = ImageDraw.Draw(Image.new('RGBA', (1, 1)))
    ink = [list(draw.multiline_textbbox(g['origin'], g['body'], font=g['font'], spacing=10))
           for g in geometries]
    return {'layout': 'gutter', 'picture': [x, y, x + pw, y + ph],
            'band': [0, band_top, width, res], 'scale': pw / width,
            'ink_bounds': ink, 'gap': gap}


def caption_png(text, path, res=1080, font_path=None, position='top', side=None):
    RW, RH = res * 16 // 9, res
    im = Image.new('RGBA', (RW, RH), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    g = caption_geometry(text, res, font_path, position, **({'side': side} if side is not None else {}))
    d.rounded_rectangle(g['panel'], radius=18, fill=(252, 247, 232, 238), outline=(70, 50, 35, 255), width=3)
    d.multiline_text(g['origin'], g['body'], font=g['font'], fill=(45, 32, 25, 255), spacing=10)
    im.save(path)
    return path


def finish(raw, out, total, captions, workdir, fps=24, res=1080, audio=None, font_path=None, encode_preset=None, caption_layout='overlay',
           gutter_windows=(), crf=None):
    """Overlay caption panels in their frame windows and add audio padded or trimmed to the film length."""
    cmd = finish_command(['-i', raw], out, total, captions, workdir, fps, res, audio, font_path, encode_preset,
                         caption_layout, gutter_windows, crf=crf)
    subprocess.run(cmd, check=True)
    return out


def finish_command(video_input, out, total, captions, workdir, fps=24, res=1080, audio=None, font_path=None,
                   encode_preset=None, caption_layout='overlay', gutter_windows=(), crf=None):
    """The ffmpeg command for finish(); video_input is its first input's arguments (a file, or raw frames on stdin).

    crf overrides the quality only when given (drafts pass DRAFT_FINISH_CRF); a preset alone keeps crf 14."""
    if caption_layout not in ('overlay', 'gutter'):
        raise ValueError('caption_layout must be overlay or gutter')
    caps = [c for c in captions if c['start'] < total]
    inputs, filt, last = list(video_input), [], '0:v'
    os.makedirs(workdir, exist_ok=True)
    if caption_layout == 'gutter' and caps:
        geometry = gutter_geometry(caps, res, font_path)
        x, y, right, bottom = geometry['picture']
        filt.append(f'[0:v]scale={right-x}:{bottom-y},pad={res*16//9}:{res}:{x}:{y}:color=0xfaf4e4[gutter]')
        last = 'gutter'
    elif gutter_windows and caps:
        # Per-cue gutter: the whole-picture gutter only in the listed frame windows (whole shots).
        geometry = gutter_geometry([c for c in caps if c.get('gutter') is True], res, font_path)
        x, y, right, bottom = geometry['picture']
        on = '+'.join(f'between(n,{a},{min(b, total) - 1})' for a, b in gutter_windows)
        filt.append('[0:v]split[full][small]')
        filt.append(f'[small]scale={right-x}:{bottom-y},pad={res*16//9}:{res}:{x}:{y}:color=0xfaf4e4[gut]')
        filt.append(f"[full][gut]overlay=0:0:enable='{on}'[mixed]")
        last = 'mixed'
    for k, c in enumerate(caps):
        side = c.get('caption_side') if caption_layout != 'gutter' and c.get('gutter') is not True else None
        p = caption_png(c['text'], os.path.join(workdir, f'cap{k:03d}.png'), res, font_path, position='bottom' if caption_layout == 'gutter' or c.get('gutter') is True else c.get('caption_pos', 'top'), **({'side': side} if side is not None else {}))
        inputs += ['-i', p]
        filt.append(f"[{last}][{k + 1}:v]overlay=0:0:enable='between(n,{c['start']},{min(c['end'], total) - 1})'[v{k}]")
        last = f'v{k}'
    cmd = ['ffmpeg', '-v', 'error', '-y'] + inputs + (['-i', audio] if audio else [])
    # The low-level input may have dimensions different from res. Set SAR on
    # the actual final link instead of guessing its display ratio from res.
    if filt:
        filt.append(f'[{last}]setsar=1[square_pixels]')
        cmd += ['-filter_complex', ';'.join(filt), '-map', '[square_pixels]']
    else:
        cmd += ['-vf', 'setsar=1', '-map', '0:v']
    if audio:
        cmd += ['-map', f'{len(caps) + 1}:a', '-af', 'apad', '-t', f'{total / fps:.6f}', '-c:a', 'aac', '-b:a', '256k']
    cmd += ['-c:v', 'libx264', *( ['-preset', encode_preset, '-crf', '14' if crf is None else str(crf)] if encode_preset else
                                    (FINISH_X264 if crf is None else ['-preset', FINISH_X264[1], '-crf', str(crf)])), '-pix_fmt', 'yuv420p', out]
    return cmd
