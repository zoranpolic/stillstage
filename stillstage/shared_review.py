"""Shared final-movie edge/caption decoding with qualified once-only recovery."""
import hashlib
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time


class SharedDecodeFailure(RuntimeError):
    """A failed launched decode, with explicit cleanup evidence for bounded recovery."""
    def __init__(self, message, *, cleanup=None, readers_joined=False, primary_type=None):
        super().__init__(message)
        self.cleanup = cleanup
        self.readers_joined = readers_joined
        self.primary_type = primary_type

    @property
    def recovery_safe(self):
        return (type(self.cleanup) is dict and self.cleanup.get('owned_cleanup_pass') is True
                and self.cleanup.get('remaining_members') == {} and self.readers_joined is True)

    def diagnostic(self):
        return {'type': type(self).__name__, 'message': str(self), 'primary_type': self.primary_type,
                'cleanup': self.cleanup, 'readers_joined': self.readers_joined,
                'recovery_safe': self.recovery_safe}


class SharedRecoveryFailure(RuntimeError):
    """Fatal recovery diagnostic; never interpreted as another recovery request."""
    def __init__(self, message, initial_failure, strict_failure=None):
        super().__init__(message)
        self.initial_failure = initial_failure
        self.strict_failure = strict_failure

    def diagnostic(self):
        return {'type': type(self).__name__, 'message': str(self),
                'shared_failure': self.initial_failure.diagnostic(),
                'strict_failure': self.strict_failure.diagnostic() if self.strict_failure else None}


def _command(path, res, frames, caption_fd):
    width = res * 16 // 9
    branches = '[0:v]split=3[a][b][c];' if frames else '[0:v]split[a][b];'
    graph = (branches + f'[a]crop={width}:12:0:0,scale=1:1[t];'
             f'[b]crop={width}:12:0:{res - 12},scale=1:1[u];[t][u]vstack[edges]')
    if frames:
        graph += ';[c]select=' + '+'.join(f'eq(n\\,{f})' for f in frames) + '[captions]'
    command = ['ffmpeg', '-v', 'error', '-i', os.fspath(path), '-filter_complex', graph,
               '-map', '[edges]', '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'gray', 'pipe:1']
    if frames:
        command += ['-map', '[captions]', '-fps_mode', 'passthrough', '-frames:v', str(len(frames)),
                    '-f', 'rawvideo', '-pix_fmt', 'bgr24', f'pipe:{caption_fd}']
    return command


def _exact(stream, count):
    chunks = []
    remaining = count
    while remaining:
        part = stream.read(remaining)
        if not part:
            raise RuntimeError('incomplete shared decode')
        chunks.append(part)
        remaining -= len(part)
    return b''.join(chunks)


def _edge_reader(stream, expected, threshold):
    raw = _exact(stream, expected * 2)
    if stream.read(1):
        raise RuntimeError('excess shared edge frames')
    return {'dark_top_frames': sum(b < threshold for b in raw[0::2]),
            'dark_bottom_frames': sum(b < threshold for b in raw[1::2]),
            'edge_raw_sha256': hashlib.sha256(raw).hexdigest(), 'edge_bytes': len(raw)}


def _caption_reader(stream, frames, width, height, tile_w):
    import cv2
    import numpy as np
    tiles = {}
    for frame in frames:
        raw = _exact(stream, width * height * 3)
        image = np.frombuffer(raw, np.uint8).reshape(height, width, 3)
        tiles[frame] = cv2.resize(image, (tile_w, tile_w * 9 // 16), interpolation=cv2.INTER_AREA)
        del image, raw
    if stream.read(1):
        raise RuntimeError('excess shared caption frames')
    return tiles


def _write_caption_sheet(captions, mids, tiles, out_path, cols=6, tile_w=320):
    # Same resize/bar/label/order/JPEG settings as public review.caption_sheet.
    import cv2
    import numpy as np
    if not captions:
        return None
    labelled = []
    for k, (cue, frame) in enumerate(zip(captions, mids)):
        image = tiles[frame]
        bar = np.full((22, tile_w, 3), 24, np.uint8)
        tag = ' gutter' if cue.get('gutter') is True else ''
        cv2.putText(bar, f'#{k} f{frame}{tag}', (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (240, 240, 240), 1, cv2.LINE_AA)
        labelled.append(np.vstack([bar, image]))
    cols = min(cols, len(labelled))
    blank = np.zeros_like(labelled[0])
    rows = [labelled[i:i + cols] for i in range(0, len(labelled), cols)]
    sheet = np.vstack([np.hstack(row + [blank] * (cols - len(row))) for row in rows])
    if not cv2.imwrite(os.fspath(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85]):
        raise OSError(f'could not write caption sheet: {out_path}')
    return os.fspath(out_path)


def _members(pgid):
    value = subprocess.run(['/bin/ps', '-axo', 'pid=,pgid=,lstart=,comm='],
                           capture_output=True, text=True, timeout=1)
    if value.returncode != 0:
        raise RuntimeError('owned group inventory unavailable')
    found = {}
    for line in value.stdout.splitlines():
        fields = line.split(None, 7)
        if len(fields) == 8 and int(fields[1]) == pgid:
            found[int(fields[0])] = {'start': ' '.join(fields[2:7]), 'command': fields[7]}
    return found


class _OwnedGroup:
    """PID/start-stamp survivor anchors; never signal an unanchored recycled group."""
    def __init__(self, process):
        self.process = process
        self.anchors = {}
        self.signals = []
        self.observe()

    def observe(self):
        current = _members(self.process.pid)
        leader = current.get(self.process.pid)
        # An unreaped, still-live direct Popen child cannot have been PID-reused.
        if leader and self.process.poll() is None:
            old = self.anchors.get(self.process.pid)
            if old and old != leader:
                raise RuntimeError('owned leader identity changed')
            self.anchors.update(current)
        elif any(pid in self.anchors and token == self.anchors[pid] for pid, token in current.items()):
            self.anchors.update(current)
        return current

    def signal(self, sig):
        current = self.observe()
        if not current:
            return
        if not any(pid in self.anchors and token == self.anchors[pid] for pid, token in current.items()):
            raise RuntimeError('no surviving owned anchor; refuse group signal')
        try:
            os.killpg(self.process.pid, sig)
            self.signals.append(sig)
        except ProcessLookupError:
            pass


def _stop_owned(process, group):
    """Check survivors even after leader exit; TERM-ignoring descendants get KILL."""
    current = group.observe()
    if current:
        group.signal(signal.SIGTERM)
        end = time.monotonic() + 1
        while current and time.monotonic() < end:
            time.sleep(.02)
            current = group.observe()
        if current:
            group.signal(signal.SIGKILL)
    try:
        process.wait(timeout=1)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError('owned decoder leader not reaped') from exc
    end = time.monotonic() + 1
    current = group.observe()
    while current and time.monotonic() < end:
        time.sleep(.02)
        current = group.observe()
    if current:
        raise RuntimeError('owned decoder group survivors remain')
    return {'remaining_members': {}, 'signals': group.signals, 'owned_cleanup_pass': True}


def decode_final_samples(path, captions, expected_frames, *, res=1080, timeout=60, threshold=25):
    """Strict private prototype. A failure of either stream raises; no passing partial edge result.

    Full clock remains a separate required caller check. Stores only resized caption tiles,
    one full BGR frame at a time, plus two bytes per expected edge frame. No model/encode.
    Decoding is strict; JPEG assembly belongs to the caller's separate advisory boundary.
    """
    if type(expected_frames) is not int or expected_frames < 1:
        raise ValueError('expected_frames must be positive')
    if type(res) is not int or res < 12 or res % 2:
        raise ValueError('res must be even and at least12')
    if type(timeout) not in (int, float) or not 0 < timeout <= 300:
        raise ValueError('timeout must be in (0,300]')
    caps = [c for c in captions if c.get('end', 0) > c.get('start', 0)]
    mids = [(c['start'] + c['end'] - 1) // 2 for c in caps]
    if any(type(f) is not int or not 0 <= f < expected_frames for f in mids):
        raise ValueError('caption middle frame outside expected clock')
    wanted = sorted(set(mids))
    read_fd = write_fd = None
    process = None
    group = None
    result = None
    threads = []
    outputs = {}
    errors = []
    failed = threading.Event()
    start = time.monotonic()
    def worker(name, function, stream, *args):
        try:
            outputs[name] = function(stream, *args)
        except Exception as exc:
            errors.append(exc)
            failed.set()
        finally:
            try:
                stream.close()
            except Exception as exc:
                errors.append(exc)
                failed.set()
    try:
        if wanted:
            read_fd, write_fd = os.pipe()
        command = _command(path, res, wanted, write_fd)
        with tempfile.TemporaryFile() as stderr:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=stderr, start_new_session=True,
                                       pass_fds=(write_fd,) if wanted else ())
            group = _OwnedGroup(process)
            last_inventory = time.monotonic()
            if write_fd is not None:
                os.close(write_fd); write_fd = None
            streams = [('edges', _edge_reader, process.stdout, expected_frames, threshold)]
            if wanted:
                stream = os.fdopen(read_fd, 'rb'); read_fd = None
                streams.append(('captions', _caption_reader, stream, wanted, res * 16 // 9, res, 320))
            for args in streams:
                thread = threading.Thread(target=worker, args=args, daemon=True)
                threads.append(thread); thread.start()
            while process.poll() is None or any(t.is_alive() for t in threads):
                if failed.is_set():
                    raise RuntimeError('shared decode stream failed') from errors[0]
                if time.monotonic() - start > timeout:
                    raise TimeoutError('shared decode deadline exceeded')
                if time.monotonic() - last_inventory >= 1:
                    group.observe()
                    last_inventory = time.monotonic()
                failed.wait(0.01)
            if errors:
                raise RuntimeError('shared decode stream failed') from errors[0]
            if process.wait(timeout=1) != 0:
                stderr.seek(0)
                raise RuntimeError('shared decoder failed: ' + stderr.read(65536).decode(errors='replace'))
        result = {**outputs['edges'], 'caption_tiles': outputs.get('captions', {}),
                'caption_cues': caps, 'caption_mids': mids, 'caption_unique_frames': wanted,
                'caption_count': len(caps), 'clock_checked': False, 'command': command,
                'wall_s': time.monotonic() - start}
        return result
    finally:
        primary = sys.exc_info()[1]
        cleanup_error = None
        cleanup = None
        try:
            if process is not None:
                if group is None:
                    group = _OwnedGroup(process)
                cleanup = _stop_owned(process, group)
                if result is not None:
                    result['owned_cleanup'] = cleanup
        except Exception as exc:
            cleanup_error = exc
        finally:
            for fd in (read_fd, write_fd):
                if fd is not None:
                    os.close(fd)
            for thread in threads:
                thread.join(timeout=1)
        readers_joined = not any(thread.is_alive() for thread in threads)
        if not readers_joined or cleanup_error is not None:
            message = 'shared decoder cleanup left live reader threads' if not readers_joined else f'owned cleanup failed: {cleanup_error}'
            if primary is not None:
                message = f'{primary}; {message}'
            raise SharedDecodeFailure(message, cleanup=cleanup, readers_joined=readers_joined,
                                      primary_type=type(primary).__name__ if primary else None) from (primary or cleanup_error)
        if result is not None:
            result['processing_s'] = result['wall_s']
            result['wall_s'] = time.monotonic() - start
            result['timing_scope'] = 'wall through owned cleanup; excludes caller/import/report serialization'
        if isinstance(primary, Exception):
            raise SharedDecodeFailure(str(primary), cleanup=cleanup, readers_joined=True,
                                      primary_type=type(primary).__name__) from primary


def shared_final_review(path, captions, out_path, expected_frames, *, res=1080, timeout=60, threshold=25):
    """Standalone strict wrapper retained for finite proof callers."""
    start = time.monotonic()
    result = decode_final_samples(path, captions, expected_frames, res=res, timeout=timeout, threshold=threshold)
    artifact = _write_caption_sheet(result.pop('caption_cues'), result.pop('caption_mids'),
                                    result.pop('caption_tiles'), out_path)
    result.update(caption_sheet=artifact, wall_s=time.monotonic() - start)
    return result


def eligible_captions(captions, total, res):
    """Pure prelaunch qualification. Unsupported input stays on the legacy path."""
    if os.name != 'posix':
        return False, 'platform_without_posix_pipes'
    if type(total) is not int or total < 1 or type(res) is not int or res < 12 or res % 2 or (res * 16 // 9) % 2:
        return False, 'unsupported_frame_geometry'
    if not isinstance(captions, (tuple, list)):
        return False, 'unsupported_captions'
    count = 0
    for cue in captions:
        if not isinstance(cue, dict):
            return False, 'unsupported_caption_mapping'
        start, end = cue.get('start', 0), cue.get('end', 0)
        if type(start) is not int or type(end) is not int:
            return False, 'unsupported_caption_clock'
        if end <= start:
            continue
        if start < 0 or end > total or not 0 <= (start + end - 1) // 2 < total:
            return False, 'caption_outside_scheduled_clock'
        count += 1
    return (True, None) if count else (False, 'no_valid_captions')


def strict_edge_only(path, expected_frames, *, res=1080, timeout=60):
    """One fresh strict all-frame edge decode; no caption pipe and no model/encode."""
    result = decode_final_samples(path, [], expected_frames, res=res, timeout=timeout)
    return {key: value for key, value in result.items()
            if key not in ('caption_tiles', 'caption_cues', 'caption_mids')}


def movie_identity(path):
    """Same owned finished file must survive a recovery; do not hide in-place writes."""
    import stat
    info = os.stat(path)
    if not stat.S_ISREG(info.st_mode):
        raise RuntimeError('finished movie is not a regular file')
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def check_final(final, captions, scheduled_total, expected_frames, *, res=1080):
    """Actual cut's postfinish QA seam; never writes or re-encodes the movie.

    Independent clock uses spec expectation; strict stream length uses scheduled total.
    Recovery requires typed cleanup proof and unchanged source, and is attempted once.
    """
    from . import qa
    clock_result = qa.clock(final, expected_frames)
    eligible, reason = eligible_captions(captions, scheduled_total, res)
    shared_samples = None
    decode_s = None
    if eligible:
        shared_start = time.perf_counter()
        original_clock = dict(clock_result)
        movie_before = movie_identity(final)
        try:
            shared_samples = decode_final_samples(final, captions, scheduled_total, res=res)
        except SharedDecodeFailure as failure:
            if not failure.recovery_safe:
                raise
            if movie_identity(final) != movie_before:
                raise SharedRecoveryFailure('finished movie changed after failed shared decode; recovery refused', failure) from failure
            try:
                recovered = strict_edge_only(final, scheduled_total, res=res)
            except SharedDecodeFailure as strict_failure:
                raise SharedRecoveryFailure('strict edge recovery failed', failure, strict_failure) from strict_failure
            if movie_identity(final) != movie_before:
                raise SharedRecoveryFailure('finished movie changed during strict edge recovery', failure) from failure
            fresh_clock = qa.clock(final, expected_frames)
            if movie_identity(final) != movie_before:
                raise SharedRecoveryFailure('finished movie changed during recovery clock', failure) from failure
            clock_result = dict(fresh_clock, clock_ok=(original_clock.get('clock_ok') is True
                                                     and fresh_clock.get('clock_ok') is True))
            edge_result = {key: recovered[key] for key in ('dark_top_frames', 'dark_bottom_frames')}
            final_decode = dict(recovered, mode='strict_recovery', shared_failure=failure.diagnostic(),
                                original_clock=original_clock, fresh_clock=fresh_clock,
                                recovery_attempts=1, source_unchanged=True)
        else:
            edge_result = {key: shared_samples[key] for key in ('dark_top_frames', 'dark_bottom_frames')}
            final_decode = {key: value for key, value in shared_samples.items()
                            if key not in ('caption_tiles', 'caption_cues', 'caption_mids')}
            final_decode.update(mode='shared', scope='all-frame edges plus caption samples; independent clock retained')
        decode_s = time.perf_counter() - shared_start
    else:
        edge_result = qa.dark_edge_frames(final, res)
        final_decode = {'mode': 'legacy', 'reason': reason}
    return {'clock': clock_result, 'edges': edge_result, 'diagnostics': final_decode,
            'samples': shared_samples, 'shared_decode_s': decode_s}
