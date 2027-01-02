"""Read-only supplied-vocal timing diagnostic; no historical audio binding."""
import hashlib
import json
import os
import posixpath
from .caption_zone_io import _Capture
from .talking_sync_io import _object, _integer, _fps, _MAX_BYTES, reconstruct_used_windows
from .talking_audio import frame_envelopes, MAX_ENCODED_BYTES
from .talking_sync import analyze_activity


def _required_tracks(spec_bytes,report,spec_directory):
    """Validate the whole rendered prefix before returning any track read path."""
    spec=_object(spec_bytes)
    provenance=report.get('provenance')
    if (not isinstance(provenance,dict) or not isinstance(provenance.get('spec'),dict) or
            provenance['spec'].get('sha256')!=hashlib.sha256(spec_bytes).hexdigest()):raise ValueError('spec provenance mismatch')
    if report.get('mode') not in ('normal','draft') or report.get('clock_ok') is not True:raise ValueError('completed normal/draft clock required')
    _fps(spec.get('fps',24));shots=spec.get('shots')
    if not isinstance(shots,list) or not 0<len(shots)<=1024:raise ValueError('bounded shots required')
    count=_integer(report.get('shots'),1,len(shots));title=spec.get('title')
    if title is not None and not isinstance(title,dict):raise ValueError('invalid title')
    at=_integer((title or {}).get('frames',0));names=set();expected=[]
    for shot in shots[:count]:
        if not isinstance(shot,dict):raise ValueError('invalid shot')
        name=shot.get('name');kind=shot.get('kind','still')
        if not isinstance(name,str) or not name or name in names:raise ValueError('missing/ambiguous shot name')
        names.add(name);frames=_integer(shot.get('frames'),1)
        if kind not in ('still','clip','rig','talking'):raise ValueError('unknown kind')
        if kind=='talking':
            path=shot.get('poses')
            if not isinstance(path,str) or not path or '\x00' in path:raise ValueError('missing poses path')
            if 'poses_start' in shot and 'poses_align' in shot:raise ValueError('conflicting alignment')
            if 'poses_start' in shot:_integer(shot['poses_start'])
            if 'poses_align' in shot and shot['poses_align']!='film':raise ValueError('unknown alignment')
            expected.append((name,posixpath.normpath(posixpath.join(spec_directory,path)),at))
        at=_integer(at+frames)
    for key in ('frames','expected_frames','encoded_frames'):
        if _integer(report.get(key))!=at:raise ValueError('report frame clock mismatch')
    rows=report.get('talking_poses')
    if not isinstance(rows,list) or len(rows)!=len(expected):raise ValueError('missing/extra talking rows')
    for row,(name,path,start) in zip(rows,expected):
        if not isinstance(row,dict) or row.get('shot')!=name or row.get('track')!=posixpath.basename(path):raise ValueError('talking row mismatch')
        if _integer(row.get('film_start'))!=start:raise ValueError('talking row start mismatch')
    return list(dict.fromkeys(path for _,path,_ in expected))


def analyze_cut_timing(cut_dir, *, spec_path, vocals_path):
    """Capture current inputs, reconstruct used poses, and compare each shot.

    The caller explicitly supplies film-aligned vocals. No soundtrack fallback,
    vocal separation, resampling, padding, concatenation or historical assertion.
    This function writes nothing and invokes no subprocess or model.
    """
    try:
        capture=_Capture();spec_path=os.path.abspath(os.fspath(spec_path));base=os.path.dirname(spec_path)
        report_bytes,report_sha=capture.read(os.path.join(os.fspath(cut_dir),'report.json'),_MAX_BYTES)
        report=_object(report_bytes);spec_bytes,_=capture.read(spec_path,_MAX_BYTES)
        paths=_required_tracks(spec_bytes,report,base)
        tracks={};total=0
        for path in paths:
            payload,_=capture.read(path,_MAX_BYTES);total+=len(payload)
            if total>32*1024**2:raise ValueError('aggregate track bytes exceeded')
            tracks[path]=payload
        reconstructed=reconstruct_used_windows(spec_bytes,report,tracks,spec_directory=base)
        vocal_bytes,vocal_sha=capture.read(vocals_path,MAX_ENCODED_BYTES)
        rows=reconstructed['shots'];windows=[row['film_window'] for row in rows]
        try:
            audio=frame_envelopes(vocal_bytes,reconstructed['fps'],windows) if rows else {'windows':[],'vocal_sha256':vocal_sha}
        except ImportError as error:raise ValueError('optional soundfile audio decoder is unavailable; install it with: pip install "stillstage[lipsync]"') from error
        if not isinstance(audio,dict) or audio.get('vocal_sha256')!=vocal_sha:raise ValueError('vocal byte identity mismatch')
        envelopes=audio.get('windows')
        if not isinstance(envelopes,list) or len(envelopes)!=len(rows):raise ValueError('incomplete audio windows')
        results=[]
        for row,envelope in zip(rows,envelopes):
            if not isinstance(envelope,dict) or envelope.get('frames')!=row['film_window']:raise ValueError('audio window mismatch')
            activity=envelope.get('activity');sample_window=envelope.get('sample_window')
            if not isinstance(activity,list) or len(activity)!=len(row['poses']):raise ValueError('incomplete audio frame coverage')
            if (not isinstance(sample_window,list) or len(sample_window)!=2 or
                    any(type(v) is not int or v<0 for v in sample_window) or sample_window[0]>=sample_window[1]):raise ValueError('invalid audio sample window')
            score=analyze_activity(activity,row['activity'],reconstructed['fps'],pose_labels=row['poses'])
            results.append({key:row[key] for key in ('shot','shot_index','track','track_sha256','alignment','film_start','window','film_window')}
                           | {'sample_window':sample_window,'timing':score})
        capture.verify()
        result={'schema':1,'spec_sha256':reconstructed['spec_sha256'],'report_sha256':report_sha,
            'fps':reconstructed['fps'],'frames':reconstructed['frames'],'rendered_shot_count':reconstructed['rendered_shot_count'],
            'shots':results,'status':'measured' if rows else 'unavailable_no_talking_shots','audio':{k:v for k,v in audio.items() if k!='windows'},
            'vocal_binding':'user_supplied_vocal_unbound_to_historical_cut',
            'alignment_assumption':'supplied_vocal_sample0_is_film0_including_title','picture_scoring':'unavailable',
            'activity_policy':reconstructed['activity_policy'],'binding_scope':reconstructed['binding_scope'],'inputs_stable':True}
        json.dumps(result,allow_nan=False)
        return result
    except (OSError,TypeError,OverflowError,RecursionError) as error:
        raise ValueError('timing diagnostic input capture or structure is invalid') from error
