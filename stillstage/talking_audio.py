"""Bounded explicit WAV bytes to film-frame RMS; no historical audio attestation."""
import hashlib
import io
import math
from numbers import Real

MAX_ENCODED_BYTES = 128*1024**2
MAX_DECODED_BYTES = 256*1024**2  # conservative decoded/temporary eligibility estimate
MAX_WINDOWS = 1024
MAX_OUTPUT_FRAMES = 100_000


def frame_envelopes(vocal_bytes, fps, windows):
    """Decode the same captured WAV bytes; never pad/resample missing frame time.

    Windows are global film half-open frame intervals. Audio sample zero is
    assumed to be film zero by the caller; this function cannot establish that
    historical alignment. RMS is computed after one global absolute-peak scale
    and channel averaging, preventing finite high-amplitude overflow. Stereo
    cancellation remains possible and is disclosed. Bounds are eligibility
    estimates, not a measured RSS guarantee. No paths or output writes occur.
    """
    if not isinstance(fps,Real) or isinstance(fps,bool):
        raise ValueError('fps must be finite and positive')
    try:
        fps=float(fps)
    except (ValueError,TypeError,OverflowError) as error:
        raise ValueError('fps must be representable') from error
    if not math.isfinite(fps) or fps<=0:
        raise ValueError('fps must be finite and positive')
    if not isinstance(vocal_bytes,bytes) or not 0 < len(vocal_bytes) <= MAX_ENCODED_BYTES:
        raise ValueError('explicit bounded immutable WAV bytes required')
    if not isinstance(windows,(list,tuple)) or not 0 < len(windows) <= MAX_WINDOWS:
        raise ValueError('bounded nonempty frame windows required')
    selected=[];output_frames=0
    for window in windows:
        if not isinstance(window,(list,tuple)) or len(window)!=2 or any(type(x) is not int for x in window) or not 0<=window[0]<window[1]<=MAX_OUTPUT_FRAMES:
            raise ValueError('windows need bounded nonnegative half-open frame indices')
        selected.append(tuple(window));output_frames+=window[1]-window[0]
    if output_frames>MAX_OUTPUT_FRAMES:
        raise ValueError('aggregate requested frame limit exceeded')
    # Lazy optional decoder. No library import or decoding occurs for bad byte/window controls.
    import soundfile as sf
    import numpy as np
    from .visemes import audio_frame_boundaries, MAX_AUDIO_VALUES
    try:
        with sf.SoundFile(io.BytesIO(vocal_bytes)) as stream:
            frames,channels,sr=stream.frames,stream.channels,stream.samplerate
            if stream.format != 'WAV' or type(frames) is not int or frames<0 or channels not in (1,2):
                raise ValueError('bounded mono/stereo WAV required')
            if frames*channels>MAX_AUDIO_VALUES:
                raise ValueError('decoded audio value limit exceeded')
            estimate=(frames+1)*channels*8*3+frames*8*2+output_frames*8
            if estimate>MAX_DECODED_BYTES:
                raise ValueError('decoded working estimate exceeded')
            boundaries=audio_frame_boundaries(frames,sr,fps)
            full_frames=len(boundaries)-1
            if any(end>full_frames for _,end in selected):
                raise ValueError('vocal does not cover complete requested frame windows')
            subtype=stream.subtype
            samples=stream.read(frames=frames+1,dtype='float64',always_2d=True)
    except (RuntimeError, OSError) as error:
        raise ValueError('WAV could not be decoded') from error
    if samples.shape!=(frames,channels) or np.iscomplexobj(samples) or not np.isfinite(samples).all():
        raise ValueError('decoded WAV samples are incomplete or nonfinite')
    peak=float(np.max(np.abs(samples))) if samples.size else 0.
    if peak:
        samples/=peak
    mono=samples.mean(axis=1)
    rows=[]
    for start,end in selected:
        activity=[]
        for frame in range(start,end):
            segment=mono[boundaries[frame]:boundaries[frame+1]]
            value=float(np.sqrt(np.mean(segment*segment)))
            if not np.isfinite(value):
                raise ValueError('RMS activity is not representable')
            activity.append(value)
        rows.append({'frames':[start,end],'sample_window':[boundaries[start],boundaries[end]],'activity':activity})
    return {'schema':'talking-audio-v1','vocal_sha256':hashlib.sha256(vocal_bytes).hexdigest(),
            'encoded_bytes':len(vocal_bytes),'sample_rate':sr,'samples':frames,'channels':channels,
            'subtype':subtype,'fps':float(fps),'full_frames':full_frames,'windows':rows,
            'binding_scope':'supplied_vocal_unbound_to_historical_cut',
            'alignment_scope':'sample_zero_assumed_film_zero_by_caller',
            'normalization':'global_absolute_peak_then_channel_mean_before_RMS','observed_peak':peak,
            'limitations':['activity proxy not phoneme or rendered-mouth evidence',
                           'stereo channel averaging can cancel anti-phase audio',
                           'working budget is an eligibility estimate not measured RSS']}
