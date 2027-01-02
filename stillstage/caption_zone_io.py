"""Bounded read-only capture for explicitly selected caption-zone layers."""
import copy
import hashlib
import io
import json
import os
import stat
import numpy as np
from PIL import Image
from .caption_zones import analyze_zones, MAX_INTEGER

JSON_BYTES=4*1024**2
IMAGE_BYTES=128*1024**2
MAX_PIXELS=16777216
MAX_ACTORS=64
MAX_REGIONS=256
WORKING_BYTES=512*1024**2


def _stamp(v):
    return (v.st_dev,v.st_ino,v.st_mode,v.st_size,v.st_mtime_ns,v.st_ctime_ns)


class _Capture:
    def __init__(self):self.files={};self.total=0

    def read(self,path,limit):
        path=os.path.abspath(os.fspath(path));parent,name=os.path.split(path)
        parent_before=os.lstat(parent)
        if not stat.S_ISDIR(parent_before.st_mode):raise ValueError('input parent must be a nonsymlink directory')
        dfd=os.open(parent,os.O_RDONLY|os.O_NONBLOCK|os.O_DIRECTORY|getattr(os,'O_NOFOLLOW',0))
        try:
            if _stamp(parent_before)!=_stamp(os.fstat(dfd)):raise ValueError('input parent changed')
            before=os.stat(name,dir_fd=dfd,follow_symlinks=False)
            if not stat.S_ISREG(before.st_mode):raise ValueError('input must be a regular nonsymlink file')
            fd=os.open(name,os.O_RDONLY|os.O_NONBLOCK|getattr(os,'O_NOFOLLOW',0),dir_fd=dfd)
            with os.fdopen(fd,'rb') as stream:
                opened=os.fstat(stream.fileno())
                if not stat.S_ISREG(opened.st_mode) or _stamp(before)!=_stamp(opened):raise ValueError('input changed before capture')
                if opened.st_size>limit:raise ValueError('encoded input limit exceeded')
                payload=stream.read(limit+1);after=os.fstat(stream.fileno())
            if len(payload)>limit:raise ValueError('encoded input limit exceeded')
            if (_stamp(opened)!=_stamp(after) or _stamp(after)!=_stamp(os.stat(name,dir_fd=dfd,follow_symlinks=False))
                    or _stamp(after)!=_stamp(os.lstat(path)) or _stamp(parent_before)!=_stamp(os.lstat(parent))):
                raise ValueError('input changed during capture')
        finally:os.close(dfd)
        digest=hashlib.sha256(payload).hexdigest()
        if path in self.files:
            if self.files[path]['stamp']!=_stamp(after) or self.files[path]['sha256']!=digest:raise ValueError('input changed between captures')
        else:
            self.total+=len(payload)
            if self.total>WORKING_BYTES:raise ValueError('aggregate encoded input limit exceeded')
            self.files[path]={'stamp':_stamp(after),'sha256':digest,'bytes':len(payload),'limit':limit}
        return payload,digest

    def verify(self):
        for path,expected in list(self.files.items()):self.read(path,expected['limit'])


def _parse(payload):
    with io.TextIOWrapper(io.BytesIO(payload)) as stream:value=json.load(stream)
    if not isinstance(value,dict):raise ValueError('JSON input must be an object')
    return value


def _external_regions(payload):
    message='--regions JSON must be an object shaped {"regions": [...]}; bare lists are not accepted'
    try:
        record=_parse(payload)
    except (ValueError,UnicodeError,RecursionError) as error:
        raise ValueError(message) from error
    if not isinstance(record.get('regions'),list):
        raise ValueError(message)
    return record


def _absolute_asset(value):
    if not isinstance(value,str) or not value or not os.path.isabs(value):
        raise ValueError('prepared assets require absolute paths; renderer working directory is unknown')
    return os.path.abspath(value)


def _decode(payload, *, size=None, alpha=False):
    # Pillow mode RGBA can hide a 16-bit-to-8-bit PNG conversion. Authenticate
    # the captured IHDR precision before decoding any actor alpha.
    if alpha and (len(payload)<33 or payload[:8]!=b'\x89PNG\r\n\x1a\n' or
            payload[8:16]!=b'\x00\x00\x00\rIHDR' or payload[24:26]!=bytes((8,6))):
        raise ValueError('actor PNG IHDR must declare 8-bit RGBA')
    with Image.open(io.BytesIO(payload)) as image:
        W,H=image.size
        if image.format!='PNG' or W<=0 or H<=0 or W*H>MAX_PIXELS:raise ValueError('image must be bounded PNG')
        if size is not None and [W,H]!=size:raise ValueError('image dimensions differ from source')
        if alpha and image.mode!='RGBA':raise ValueError('actor layer must be 8-bit RGBA PNG')
        image.load()
        return np.array(image.getchannel('A'),dtype=np.uint8,copy=True) if alpha else [W,H]


def analyze_caption_zones(spec_path, shot_name, *, layers, regions_path=None):
    """Return an unaccepted diagnostic, with no writes, prep, cache or tools.

    Relative shot sources use the spec-directory base. Prepared assets require
    absolute paths; no renderer cwd is guessed. Limits estimate eligibility,
    not actual RSS. All image decodes use the same bytes whose SHA is reported.
    """
    capture=_Capture();spec_path=os.path.abspath(os.fspath(spec_path))
    raw,spec_sha=capture.read(spec_path,JSON_BYTES);spec=_parse(raw);shots=spec.get('shots')
    if not isinstance(shots,list) or not isinstance(shot_name,str) or not shot_name:raise ValueError('shots and exact shot name required')
    matches=[(i,s) for i,s in enumerate(shots) if isinstance(s,dict) and s.get('name')==shot_name]
    if len(matches)!=1:raise ValueError('shot name must select exactly one shot')
    index,shot=matches[0]
    if shot.get('kind','still')!='still' or any(k in shot for k in ('talking','poses','manifest')):raise ValueError('only ordinary still shots supported')
    frames=shot.get('frames')
    if type(frames) is not int or not 0<frames<=MAX_INTEGER:raise ValueError('shot needs bounded positive frames')
    source=shot.get('src')
    if not isinstance(source,str) or not source:raise ValueError('shot source required')
    source=os.path.abspath(os.path.join(os.path.dirname(spec_path),source))
    declared=shot.get('caption_protection')
    if regions_path is not None:
        if declared is not None:raise ValueError('inline and external regions conflict')
        declared=_external_regions(capture.read(regions_path,JSON_BYTES)[0])
    if not isinstance(declared,dict) or not isinstance(declared.get('regions'),list):raise ValueError('explicit proposed regions required')
    if len(declared['regions'])>MAX_REGIONS:raise ValueError('region count limit exceeded')
    directory=os.path.abspath(os.fspath(layers));directory_before=os.lstat(directory)
    if not stat.S_ISDIR(directory_before.st_mode):raise ValueError('layers must be a nonsymlink directory')
    scene_bytes,scene_sha=capture.read(os.path.join(directory,'scene.json'),JSON_BYTES);scene=_parse(scene_bytes)
    source_bytes,source_sha=capture.read(source,IMAGE_BYTES)
    actual_source=_absolute_asset(scene.get('source'));_,actual_sha=capture.read(actual_source,IMAGE_BYTES)
    if actual_sha!=source_sha:raise ValueError('scene source differs from selected shot')
    with Image.open(io.BytesIO(source_bytes)) as image:size=list(image.size)
    W,H=size;actors=scene.get('actors')
    if not isinstance(actors,list) or len(actors)>MAX_ACTORS:raise ValueError('actor count limit exceeded')
    if scene.get('W')!=W or scene.get('H')!=H:raise ValueError('scene dimensions differ from source')
    def working_set():
        if W*H>MAX_PIXELS or W*H*(96+len(actors))+capture.total>WORKING_BYTES:raise ValueError('decoded/kernel working-set estimate exceeded')
    working_set();_decode(source_bytes,size=size)
    for key,observed in [('source_size',size),('source_sha256',source_sha),('prepared_scene_sha256',scene_sha)]:
        if key in declared and (declared[key].lower() if isinstance(declared[key],str) else declared[key])!=observed:
            raise ValueError('authored '+key+' differs from observed inputs')
    plate_bytes,plate_sha=capture.read(os.path.join(directory,'plate.png'),IMAGE_BYTES);working_set();_decode(plate_bytes,size=size)
    metadata=[];arrays=[]
    for i,actor in enumerate(actors):
        if not isinstance(actor,dict):raise ValueError('actor must be an object')
        payload,sha=capture.read(_absolute_asset(actor.get('png')),IMAGE_BYTES);working_set()
        if 'layer_sha256' in actor and actor['layer_sha256']!=sha:raise ValueError('declared layer identity changed')
        metadata.append({'index':i,'layer_sha256':sha,'bbox':copy.deepcopy(actor.get('bbox')),
                         'base':copy.deepcopy(actor.get('base')),'prop':actor.get('prop',False)})
        arrays.append(_decode(payload,size=size,alpha=True))
    for region in declared['regions']:
        if not isinstance(region,dict):raise ValueError('region must be an object')
        owner=region.get('owner')
        if isinstance(owner,dict):
            i=owner.get('actor_index')
            if type(i) is not int or not 0<=i<len(metadata):raise ValueError('authored actor index unavailable')
            expected={k:metadata[i][k] for k in ('layer_sha256','bbox','base')}
            if set(owner)!={'actor_index',*expected} or any(owner[k]!=v for k,v in expected.items()):raise ValueError('authored owner differs from observed layer')
    record=dict(copy.deepcopy(declared),source_size=size,source_sha256=source_sha,prepared_scene_sha256=scene_sha)
    result=analyze_zones(record,metadata,arrays,frames=frames)
    capture.verify()
    if _stamp(directory_before)!=_stamp(os.lstat(directory)):raise ValueError('selected layers directory changed')
    report={'schema':'caption-zone-inputs-v1','selection_scope':'author_selected_layers_not_verified_final_cut',
        'shot':{'name':shot_name,'index':index,'frames':frames},'spec_sha256':spec_sha,
        'observed':{'source_sha256':source_sha,'source_size':size,'prepared_scene_sha256':scene_sha,'plate_sha256':plate_sha,'actors':metadata},
        'authored_binding_status':'matching_where_declared_not_new_author_acceptance',
        'limits_scope':'eligibility_estimate_not_measured_RSS','inputs_stable':True,'diagnostics':result}
    json.dumps(report,allow_nan=False)
    return report
