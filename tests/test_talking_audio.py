"""Tiny deterministic nonmusical PCM bursts in memory only."""
import io,wave
import numpy as np
import pytest
pytest.importorskip("soundfile", reason="optional lipsync decoder is not installed")
from stillstage.talking_audio import frame_envelopes


def wav(values,sr=48000,channels=1):
 data=np.asarray(values,dtype='<i2')
 stream=io.BytesIO()
 with wave.open(stream,'wb') as out:
  out.setnchannels(channels);out.setsampwidth(2);out.setframerate(sr);out.writeframes(data.tobytes())
 return stream.getvalue()


def test_complete_title_offset_window():
 payload=wav([0]*2000+[8000]*2000+[0]*2000)
 r=frame_envelopes(payload,24,[(1,3)])
 assert r['windows'][0]['frames']==[1,3]
 assert r['windows'][0]['activity']==pytest.approx([1,0])
 assert r['binding_scope']=='supplied_vocal_unbound_to_historical_cut'
 assert r['sample_rate']==48000 and r['full_frames']==3


def test_rational_44100_windows():
 payload=wav([0]*1837+[9000]*1838,sr=44100)
 r=frame_envelopes(payload,24,[(0,2)])
 assert r['windows'][0]['activity']==pytest.approx([0,1])


def test_no_padding_missing_full_time_frame():
 with pytest.raises(ValueError):frame_envelopes(wav([0]*1837,sr=44100),24,[(0,1)])


def test_silence_and_stereo():
 r=frame_envelopes(wav(np.zeros((4000,2)),channels=2),24,[(0,2)])
 assert r['windows'][0]['activity']==[0,0]
 assert r['channels']==2


@pytest.mark.parametrize('windows',[[(0,4)],[(-1,1)],[(1,1)],[(False,1)],[(0,float('inf'))]])
def test_bad_windows(windows):
 with pytest.raises(ValueError):frame_envelopes(wav([0]*4000),24,windows)


def test_encoded_limit_precedes_decoder(monkeypatch):
 from stillstage import talking_audio as m
 monkeypatch.setattr(m,'MAX_ENCODED_BYTES',1)
 with pytest.raises(ValueError):frame_envelopes(b'not WAV',24,[(0,1)])


def test_header_limits_before_read(monkeypatch):
 from stillstage import talking_audio as m
 monkeypatch.setattr(m,'MAX_DECODED_BYTES',1)
 with pytest.raises(ValueError):frame_envelopes(wav([0]*4000),24,[(0,1)])


def test_three_channels_refused():
 with pytest.raises(ValueError):frame_envelopes(wav(np.zeros((4000,3)),channels=3),24,[(0,1)])


def test_nonfinite_float_wav_is_rejected():
 import soundfile as sf
 stream=io.BytesIO();sf.write(stream,np.full(4000,np.nan),48000,format='WAV',subtype='FLOAT')
 with pytest.raises(ValueError):frame_envelopes(stream.getvalue(),24,[(0,2)])


def test_large_double_is_scaled_before_squaring():
 import soundfile as sf
 stream=io.BytesIO();sf.write(stream,np.full(4000,1e308),48000,format='WAV',subtype='DOUBLE')
 result=frame_envelopes(stream.getvalue(),24,[(0,2)])
 assert result['windows'][0]['activity']==pytest.approx([1,1])
 assert np.isfinite(result['observed_peak'])


def test_resource_preflight_does_not_call_decoder_read(monkeypatch):
 import soundfile as sf
 from stillstage import talking_audio as m
 calls=[]
 monkeypatch.setattr(sf.SoundFile,'read',lambda *a,**kw:calls.append(True))
 monkeypatch.setattr(m,'MAX_DECODED_BYTES',1)
 with pytest.raises(ValueError):frame_envelopes(wav([0]*4000),24,[(0,2)])
 assert calls==[]


@pytest.mark.parametrize('fps',[True,0,float('nan'),10**1000])
def test_bad_fps_is_value_error(fps):
 with pytest.raises(ValueError):frame_envelopes(b'not WAV',fps,[(0,1)])


def test_supplied_hash_and_finite_json():
 import hashlib,json
 payload=wav([0]*2000+[8000]*2000)
 result=frame_envelopes(payload,24,[(0,2)])
 assert result['vocal_sha256']==hashlib.sha256(payload).hexdigest()
 json.dumps(result,allow_nan=False)
