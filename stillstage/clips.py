"""Video clip shots: play `clip_seconds` of the source, then hold `after_still` (or the last frame) to an exact frame count."""
import subprocess


def render_clip(shot, out, fps=24, res=1080):
    RW, RH = res * 16 // 9, res
    n = shot['frames']
    cf = min(n, int(round(shot.get('clip_seconds', n / fps) * fps)))
    sc = f'scale={RW}:{RH}:force_original_aspect_ratio=increase,crop={RW}:{RH},setsar=1'
    if shot.get('after_still'):
        fc = (f'[0:v]fps={fps},{sc},trim=end_frame={cf},setpts=PTS-STARTPTS[a];'
              f'[1:v]{sc},fps={fps},trim=end_frame={n - cf},setpts=PTS-STARTPTS[b];[a][b]concat=n=2:v=1,setsar=1[o]')
        cmd = ['ffmpeg', '-v', 'error', '-y', '-i', shot['src'], '-loop', '1', '-framerate', str(fps), '-i', shot['after_still'],
               '-filter_complex', fc, '-map', '[o]']
    else:
        cmd = ['ffmpeg', '-v', 'error', '-y', '-i', shot['src'], '-vf',
               f'fps={fps},{sc},trim=end_frame={cf},setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop={n - cf},setsar=1']
    subprocess.run(cmd + ['-frames:v', str(n), '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', out], check=True)
    return out
