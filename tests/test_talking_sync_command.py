"""Neutral bounded capture orchestration, never historical audio attestation."""
import hashlib,json
import pytest
from test_talking_sync_io import fixture
from stillstage import talking_sync_command as command


def inputs(tmp_path):
 s,r,t=fixture();cut=tmp_path/'cut';cut.mkdir();(cut/'report.json').write_text(json.dumps(r))
 spec=tmp_path/'spec.json';spec.write_bytes(s);(tmp_path/'p.json').write_bytes(t['/fixture/p.json'])
 vocal=tmp_path/'vocal.wav';vocal.write_bytes(b'fake neutral audio');return cut,spec,vocal


def fake_envelopes(payload,fps,windows):
 return {'windows':[{'frames':list(w),'sample_window':[w[0]*2000,w[1]*2000],'activity':[.2,.8]} for w in windows],
         'vocal_sha256':hashlib.sha256(payload).hexdigest()}


def test_orchestrates_global_windows_without_writes(tmp_path,monkeypatch):
 cut,spec,vocal=inputs(tmp_path);seen=[]
 def envelope(payload,fps,windows):seen.extend(windows);return fake_envelopes(payload,fps,windows)
 monkeypatch.setattr(command,'frame_envelopes',envelope)
 before={str(p):p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
 result=command.analyze_cut_timing(cut,spec_path=spec,vocals_path=vocal)
 assert seen==[[5,7]] and result['shots'][0]['film_window']==[5,7]
 assert result['vocal_binding']=='user_supplied_vocal_unbound_to_historical_cut'
 assert result['picture_scoring']=='unavailable' and result['alignment_assumption']=='supplied_vocal_sample0_is_film0_including_title'
 assert before=={str(p):p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
 json.dumps(result,allow_nan=False)


@pytest.mark.parametrize('fault',['prefix','clock','mode','spec','rows'])
def test_invalid_prefix_refused_before_track_or_vocal_capture(tmp_path,monkeypatch,fault):
 cut,spec,vocal=inputs(tmp_path);r=json.loads((cut/'report.json').read_bytes())
 if fault=='prefix':r['shots']=True
 elif fault=='clock':r['encoded_frames']=8
 elif fault=='mode':r['mode']='storyboard'
 elif fault=='spec':spec.write_bytes(spec.read_bytes()+b' ')
 elif fault=='rows':r['talking_poses']=[]
 (cut/'report.json').write_text(json.dumps(r));(tmp_path/'p.json').unlink();vocal.unlink()
 with pytest.raises(ValueError):command.analyze_cut_timing(cut,spec_path=spec,vocals_path=vocal)


def test_track_hash_mismatch_precedes_decoder(tmp_path,monkeypatch):
 cut,spec,vocal=inputs(tmp_path);(tmp_path/'p.json').write_bytes(b'{}')
 monkeypatch.setattr(command,'frame_envelopes',lambda *a:pytest.fail('decoder reached'))
 with pytest.raises(ValueError):command.analyze_cut_timing(cut,spec_path=spec,vocals_path=vocal)


def test_vocal_mutation_during_analysis_refused(tmp_path,monkeypatch):
 cut,spec,vocal=inputs(tmp_path)
 def mutate(*a):result=fake_envelopes(*a);vocal.write_bytes(b'changed');return result
 monkeypatch.setattr(command,'frame_envelopes',mutate)
 with pytest.raises(ValueError,match='changed'):command.analyze_cut_timing(cut,spec_path=spec,vocals_path=vocal)


def test_actual_neutral_wav_global_boundaries(tmp_path):
 pytest.importorskip("soundfile", reason="optional lipsync decoder is not installed")
 import io,math,struct,wave
 cut,spec,vocal=inputs(tmp_path);stream=io.BytesIO()
 with wave.open(stream,'wb') as wav:
  wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(48000)
  wav.writeframes(b''.join(struct.pack('<h',int((1000+100*(i//2000))*math.sin(i*.1))) for i in range(14000)))
 vocal.write_bytes(stream.getvalue())
 result=command.analyze_cut_timing(cut,spec_path=spec,vocals_path=vocal)
 assert result['audio']['vocal_sha256']==hashlib.sha256(stream.getvalue()).hexdigest()
 assert result['shots'][0]['sample_window']==[10000,14000]
 assert result['audio']['sample_rate']==48000 and result['audio']['channels']==1
 assert result['audio']['full_frames']==7 and result['picture_scoring']=='unavailable'


def test_no_talking_prefix_is_explicit_unavailable_without_decoder(tmp_path,monkeypatch):
 cut,spec,vocal=inputs(tmp_path);r=json.loads((cut/'report.json').read_bytes())
 r.update(shots=1,frames=5,encoded_frames=5,expected_frames=5,talking_poses=[]);(cut/'report.json').write_text(json.dumps(r))
 monkeypatch.setattr(command,'frame_envelopes',lambda *a:pytest.fail('empty decode'))
 result=command.analyze_cut_timing(cut,spec_path=spec,vocals_path=vocal)
 assert result['status']=='unavailable_no_talking_shots' and result['shots']==[]


@pytest.mark.parametrize('fault',['missing','wrong_hash','wrong_frames','wrong_activity'])
def test_incomplete_audio_adapter_output_refused(tmp_path,monkeypatch,fault):
 cut,spec,vocal=inputs(tmp_path)
 def bad(*args):
  output=fake_envelopes(*args)
  if fault=='missing':output['windows']=[]
  elif fault=='wrong_hash':output['vocal_sha256']='a'*64
  elif fault=='wrong_frames':output['windows'][0]['frames']=[0,2]
  else:output['windows'][0]['activity']=[1]
  return output
 monkeypatch.setattr(command,'frame_envelopes',bad)
 with pytest.raises(ValueError):command.analyze_cut_timing(cut,spec_path=spec,vocals_path=vocal)
