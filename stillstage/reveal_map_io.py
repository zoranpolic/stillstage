"""Read-only source-grid guides and captured-byte native critical QA.

Library diagnostics publish no files and never execute reveal-policy actions.
"""
from dataclasses import dataclass, field
import hashlib
import io
import json
import math
import os
import stat
import time

from .caption_zone_io import (_Capture, _parse, _decode, _absolute_asset,
                              JSON_BYTES, IMAGE_BYTES, _stamp)

MAX_FRAMES = 240
MAX_ACTORS = 32
MAX_PIXELS = 8_000_000
WORKING_BYTES = 2*1024**3  # this helper only; capture encoded-input cap stays512MiB
MAX_WARP_WORK = 20_000_000_000  # estimated pixel-warps, not measured runtime
MAX_SHOTS = 1024
MAX_SECONDS = 60.0          # cooperative checks between bounded operations


@dataclass(frozen=True)
class RevealInputs:
    """Immutable captured payloads; freshness closure remains private to capture."""
    spec_path: str
    spec_bytes: bytes
    scene_bytes: bytes
    shot_bytes: bytes
    source_bytes: bytes
    plate_bytes: bytes
    actor_bytes: tuple
    layers: str
    directory_stamp: tuple
    shot_index: int
    source_path: str
    _capture: object = field(repr=False, compare=False)

    @property
    def protected_paths(self):
        return tuple(self._capture.files) + (self.layers,)


def _sha(payload):
    return hashlib.sha256(payload).hexdigest()


def _scales(scale):
    if scale is None:
        return (1., .6, .35)
    try:
        valid=type(scale) in (int,float) and math.isfinite(scale) and 0 <= scale <= 1
    except OverflowError:
        valid=False
    if not valid:
        raise ValueError('scale must be finite in [0,1]')
    return (float(scale),)


# Conservative simultaneous-buffer ledger, not measured RSS:
# 3 encoded copies; fixed source/canvas/conversion128 B/pixel;
# per actor40 B/sourcepixel including native float32 premultRGBA16, decoded
# RGBA/alpha/support copies and conversion scratch; output192 B/pixel for
# two float RGB renders, uint8 frames, coverage/diffs/blocks/warp scratch;
# plus16 MiB interpreter/native-allocation headroom.
def _working_estimate(W,H,actors,encoded,output_pixels=0):
    return encoded*3 + W*H*(128+40*actors) + output_pixels*192 + 16*1024**2


def _admit(scene, shot, count, encoded_bytes):
    W,H=scene.get('W'),scene.get('H')
    actors=scene.get('actors')
    frames=shot.get('frames')
    if (type(W) is not int or type(H) is not int or W <= 0 or H <= 0
            or W*H > MAX_PIXELS or not isinstance(actors,list) or len(actors)>MAX_ACTORS
            or type(frames) is not int or not 0 < frames <= MAX_FRAMES):
        raise ValueError('source/actor/frame eligibility exceeded')
    framing=scene.get('framing_actors',[])
    extras=scene.get('framing_extra',[])
    if (not isinstance(framing,list) or not isinstance(extras,list)
            or len(framing)+len(extras)+len(actors)>MAX_ACTORS):
        raise ValueError('framing actor eligibility exceeded')
    def finite(value):
        try:
            return type(value) in (int,float) and math.isfinite(value) and abs(value)<=2**31-1
        except OverflowError:
            return False
    for actor in actors+framing+extras:
        if not isinstance(actor,dict):
            raise ValueError('invalid actor metadata')
        base,box=actor.get('base'),actor.get('bbox')
        if (not isinstance(base,list) or len(base)!=2 or not all(finite(v) for v in base)
                or not isinstance(box,list) or len(box)!=4 or not all(finite(v) for v in box)
                or box[2]<=0 or box[3]<=0):
            raise ValueError('invalid actor geometry')
        if actor in actors and (not finite(actor.get('area')) or not 0<=actor['area']<=W*H):
            raise ValueError('invalid actor area')
        if 'prop' in actor and type(actor['prop']) is not bool:
            raise ValueError('invalid actor prop flag')
    # Two support warps plus combined canvases; include output/staging headroom.
    work=W*H*frames*count*(2*max(1,len(actors))+2)
    estimate=_working_estimate(W,H,len(actors),encoded_bytes)
    if work > MAX_WARP_WORK or estimate > WORKING_BYTES:
        raise ValueError('combined reveal work/working estimate exceeded')


def capture_reveal_inputs(spec_path, shot_name, *, layers):
    """Capture explicit existing still layers, without prep or semantic owners.

    Prepared asset paths are absolute; relative shot source uses spec directory.
    The bytes of source and declared scene source must match exactly.
    """
    capture=_Capture()
    spec_path=os.path.abspath(os.fspath(spec_path))
    spec_bytes,_=capture.read(spec_path,JSON_BYTES)
    spec=_parse(spec_bytes)
    shots=spec.get('shots')
    if (not isinstance(shots,list) or len(shots)>MAX_SHOTS
            or not isinstance(shot_name,str) or not shot_name):
        raise ValueError('bounded shots and exact shot name required')
    matches=[(i,s) for i,s in enumerate(shots) if isinstance(s,dict) and s.get('name')==shot_name]
    if len(matches)!=1:
        raise ValueError('shot must select exactly one still')
    index,shot=matches[0]
    if shot.get('kind','still')!='still' or any(k in shot for k in ('poses','talking','manifest')):
        raise ValueError('only ordinary still shots supported')
    source=shot.get('src')
    if not isinstance(source,str) or not source:
        raise ValueError('shot source required')
    source=os.path.abspath(os.path.join(os.path.dirname(spec_path),source))
    directory=os.path.abspath(os.fspath(layers))
    directory_before=os.lstat(directory)
    if not stat.S_ISDIR(directory_before.st_mode):
        raise ValueError('layers must be nonsymlink directory')
    scene_bytes,_=capture.read(os.path.join(directory,'scene.json'),JSON_BYTES)
    scene=_parse(scene_bytes)
    _admit(scene,shot,3,len(spec_bytes)+len(scene_bytes))
    source_bytes,source_sha=capture.read(source,IMAGE_BYTES)
    declared_bytes,declared_sha=capture.read(_absolute_asset(scene.get('source')),IMAGE_BYTES)
    if declared_sha!=source_sha or declared_bytes!=source_bytes:
        raise ValueError('scene source differs from selected shot')
    size=[scene['W'],scene['H']]
    _decode(source_bytes,size=size)
    plate_bytes,_=capture.read(os.path.join(directory,'plate.png'),IMAGE_BYTES)
    _decode(plate_bytes,size=size)
    payloads=[]
    for actor in scene['actors']:
        if not isinstance(actor,dict):
            raise ValueError('actor must be an object')
        payload,digest=capture.read(_absolute_asset(actor.get('png')),IMAGE_BYTES)
        if 'layer_sha256' in actor and actor['layer_sha256']!=digest:
            raise ValueError('declared layer identity mismatch')
        # Header/dimensions checked now; alpha arrays are private per computation.
        _decode(payload,size=size,alpha=True)
        payloads.append(payload)
        _admit(scene,shot,3,capture.total)
    capture.verify()
    if _stamp(directory_before)!=_stamp(os.lstat(directory)):
        raise ValueError('layers directory changed')
    return RevealInputs(spec_path,spec_bytes,scene_bytes,
                        json.dumps(shot,allow_nan=False).encode(),source_bytes,plate_bytes,
                        tuple(payloads),directory,_stamp(directory_before),index,source,capture)



def _verify_capsule(capsule):
    if not isinstance(capsule._capture,_Capture):
        raise ValueError('invalid capture closure')
    if capsule.directory_stamp!=_stamp(os.lstat(capsule.layers)):
        raise ValueError('layers directory changed')
    capsule._capture.verify()
    scene=_parse(capsule.scene_bytes)
    spec=_parse(capsule.spec_bytes)
    if (type(capsule.shot_index) is not int or capsule.shot_index<0
            or not isinstance(spec.get('shots'),list) or capsule.shot_index>=len(spec['shots'])
            or spec['shots'][capsule.shot_index]!=_parse(capsule.shot_bytes)):
        raise ValueError('captured shot differs from spec')
    pairs=[(capsule.spec_path,capsule.spec_bytes),
           (os.path.join(capsule.layers,'scene.json'),capsule.scene_bytes),
           (capsule.source_path,capsule.source_bytes),
           (os.path.join(capsule.layers,'plate.png'),capsule.plate_bytes)]
    actors=scene.get('actors')
    if not isinstance(actors,list) or len(actors)!=len(capsule.actor_bytes):
        raise ValueError('captured actors differ from scene')
    pairs.extend((_absolute_asset(a.get('png')),p) for a,p in zip(actors,capsule.actor_bytes))
    for path,payload in pairs:
        observed=capsule._capture.files.get(path)
        if not isinstance(payload,bytes) or observed is None or _sha(payload)!=observed['sha256']:
            raise ValueError('capsule differs from captured bytes')

def reveal_map_guide(capsule, *, scale=None):
    """Return (PNG bytes, finite report); never write files or run viewport QA.

    Default scales match existing QA policy. Source mask threshold127 ignores
    camera and fractional alpha. Critical policy is explicitly unavailable in
    this first slice until staged-byte owner/proof transport is reviewed.
    """
    if not isinstance(capsule,RevealInputs):
        raise ValueError('captured reveal inputs required')
    steps=_scales(scale)
    scene=_parse(capsule.scene_bytes);shot=_parse(capsule.shot_bytes)
    spec=_parse(capsule.spec_bytes)
    fps=spec.get('fps',24)
    try:
        valid_fps=type(fps) in (int,float) and math.isfinite(fps) and 0 < fps <= 120
    except OverflowError:
        valid_fps=False
    if not valid_fps:
        raise ValueError('finite bounded fps required')
    encoded=sum(len(p) for p in (capsule.spec_bytes,capsule.scene_bytes,capsule.shot_bytes,
                                capsule.source_bytes,capsule.plate_bytes,*capsule.actor_bytes))
    _admit(scene,shot,len(steps),encoded)
    _verify_capsule(capsule)
    import numpy as np
    from PIL import Image, ImageDraw, PngImagePlugin
    from .motion import build_plan
    from .reveal_map import source_reveal_union
    start=time.monotonic()
    size=[scene['W'],scene['H']]
    arrays=[_decode(p,size=size,alpha=True) for p in capsule.actor_bytes]
    if len(arrays)!=len(scene['actors']):
        raise ValueError('captured actor count mismatch')
    union=np.zeros((scene['H'],scene['W']),bool)
    reports=[]
    for amount in steps:
        if time.monotonic()-start > MAX_SECONDS:
            raise ValueError('cooperative reveal deadline exceeded')
        plan=build_plan(scene,capsule.layers,shot['frames'],os.path.join(capsule.layers,'.unused-reveal-output'),
                        preset=shot.get('preset'),fps=fps,res=1080,motion_scale=amount)
        plan['interp']='cubic'
        row=source_reveal_union(plan,arrays,threshold=127)
        mask=row.pop('mask')
        union |= mask
        reports.append(dict(row,scale=amount,raw_mask_sha256=_sha(mask.astype(np.uint8).tobytes()),
                            preset_choice=plan['preset_choice']))
    with Image.open(io.BytesIO(capsule.source_bytes)) as source:
        pixels=np.array(source.convert('RGB'),copy=True)
    pixels[union]=(pixels[union].astype(np.uint16)//2 + np.array([127,0,0],np.uint16)).astype(np.uint8)
    image=Image.fromarray(pixels)
    draw=ImageDraw.Draw(image)
    for x in range(64,image.width,64):draw.line((x,0,x,image.height-1),fill=(0,180,255))
    for y in range(64,image.height,64):draw.line((0,y,image.width-1,y),fill=(0,180,255))
    # PNG text labels preserve native source coordinates even for tiny fixtures.
    metadata=PngImagePlugin.PngInfo()
    metadata.add_text('Scope','candidate source-grid locating guide; not verified final cut or viewport clearance')
    output=io.BytesIO();image.save(output,format='PNG',pnginfo=metadata)
    png=output.getvalue()
    if time.monotonic()-start > MAX_SECONDS:
        raise ValueError('cooperative reveal deadline exceeded')
    _verify_capsule(capsule)
    report={'schema':'reveal-guide-v1','candidate_scope':'candidate_plan_not_verified_final_cut',
            'interpolation':'normal_cubic','shot_index':capsule.shot_index,'shot':shot['name'],
            'source_size':size,'source_sha256':_sha(capsule.source_bytes),
            'scene_sha256':_sha(capsule.scene_bytes),'spec_sha256':_sha(capsule.spec_bytes),
            'actor_sha256':[_sha(p) for p in capsule.actor_bytes],'plate_sha256':_sha(capsule.plate_bytes),
            'steps':reports,'union_pixels':int(union.sum()),'source_union_fraction':float(union.mean()),
            'raw_union_sha256':_sha(union.astype(np.uint8).tobytes()),'png_sha256':_sha(png),
            'critical_metrics':{'status':'unavailable','reason':'staged_byte_QA_transport_not_implemented'},
            'inputs_stable':True,'publication':'none_in_memory_only',
            'limits_scope':'eligibility_estimates_and_cooperative_deadline_not_measured_RSS',
            'limitations':['source grid ignores viewport/camera and fractional compositing',
                           'no owner acceptance, reveal budget or final-cut clearance',
                           'PNG scope label is metadata; grid coordinates remain source pixels']}
    json.dumps(report,allow_nan=False)
    return png,report


MAX_QA_WORK = 20_000_000_000
MAX_QA_REGIONS = 16
MAX_QA_HEIGHT = 1080


def _proof_reader(capsule):
    """Only previously captured roles, with the original byte size as read cap."""
    def read(path):
        path=os.path.abspath(os.fspath(path))
        expected=capsule._capture.files.get(path)
        if expected is None:
            raise ValueError('proof attempted an uncaptured path')
        payload,digest=capsule._capture.read(path,expected['bytes'])
        if digest!=expected['sha256']:
            raise ValueError('proof input differs from capture')
        return payload,digest
    return read


class _StagedInputs:
    """FD-anchored exact-byte staging and replacement-safe owned cleanup."""
    def __init__(self,capsule):
        self.capsule=capsule;self.paths={};self.expected={}
        self.directory=None;self.identity=None;self.fd=None;self.cleanup_faults=[]

    def _directory_current(self):
        if self.fd is None or self.identity is None:
            raise ValueError('staging directory is not pinned')
        opened=os.fstat(self.fd);current=os.lstat(self.directory)
        wanted=(self.identity.st_dev,self.identity.st_ino)
        if ((opened.st_dev,opened.st_ino)!=wanted or (current.st_dev,current.st_ino)!=wanted
                or not stat.S_ISDIR(current.st_mode)):
            raise ValueError('staging directory ownership lost')

    def __enter__(self):
        import tempfile
        self.directory=tempfile.mkdtemp(prefix='stillstage-reveal-')
        self.identity=os.lstat(self.directory)
        roles=[('source',self.capsule.source_bytes),('plate',self.capsule.plate_bytes)]
        roles += [('actor'+str(i),p) for i,p in enumerate(self.capsule.actor_bytes)]
        try:
            if not stat.S_ISDIR(self.identity.st_mode):
                raise ValueError('staging directory is not a directory')
            self.fd=os.open(self.directory,os.O_RDONLY|os.O_DIRECTORY|getattr(os,'O_NOFOLLOW',0))
            self._directory_current()
            for role,payload in roles:
                self._directory_current()
                name=role+'.png';path=os.path.join(self.directory,name)
                fd=os.open(name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600,dir_fd=self.fd)
                # Register ownership BEFORE fdopen/write so partial failures are tracked.
                stamp=os.fstat(fd)
                self.paths[role]=path
                self.expected[role]=(stamp.st_dev,stamp.st_ino,_sha(payload),len(payload))
                stream=None
                try:
                    self._directory_current()
                    stream=os.fdopen(fd,'wb')
                    with stream:
                        stream.write(payload);stream.flush()
                finally:
                    if stream is None:
                        os.close(fd)
                self._directory_current()
            self.verify()
            return self
        except BaseException:
            self.__exit__(*__import__('sys').exc_info())
            raise

    def verify(self):
        self._directory_current()
        for role,path in self.paths.items():
            dev,ino,digest,size=self.expected[role];name=os.path.basename(path)
            fd=os.open(name,os.O_RDONLY|os.O_NONBLOCK|getattr(os,'O_NOFOLLOW',0),dir_fd=self.fd)
            with os.fdopen(fd,'rb') as stream:
                before=os.fstat(stream.fileno())
                if not stat.S_ISREG(before.st_mode) or (before.st_dev,before.st_ino)!=(dev,ino) or before.st_size!=size:
                    raise ValueError('staged input replaced or resized')
                payload=stream.read(size+1);after=os.fstat(stream.fileno())
            current=os.stat(name,dir_fd=self.fd,follow_symlinks=False)
            if len(payload)!=size or _sha(payload)!=digest or _stamp(before)!=_stamp(after) or _stamp(after)!=_stamp(current):
                raise ValueError('staged bytes changed')
            self._directory_current()

    def __exit__(self,kind,error,tb):
        faults=[]
        def note(phase,exc):
            faults.append({'phase':phase,'error_type':type(exc).__name__,'recovery_directory':self.directory})
        path_current=False
        try:
            self._directory_current();path_current=True
        except (OSError,ValueError) as exc:
            note('directory_identity',exc)
        if self.fd is not None:
            # Unlink only registered inodes, relative to the originally pinned FD.
            for role,path in self.paths.items():
                try:
                    name=os.path.basename(path)
                    value=os.stat(name,dir_fd=self.fd,follow_symlinks=False)
                    if not stat.S_ISREG(value.st_mode) or (value.st_dev,value.st_ino)!=self.expected[role][:2]:
                        raise ValueError('staged replacement retained')
                    os.unlink(name,dir_fd=self.fd)
                except (OSError,ValueError) as exc:
                    note('owned_file_cleanup',exc)
            if path_current:
                try:
                    self._directory_current()
                    os.rmdir(self.directory)
                except (OSError,ValueError) as exc:
                    note('owned_directory_cleanup',exc)
            try:
                os.close(self.fd)
            except OSError as exc:
                note('directory_fd_close',exc)
            self.fd=None
        self.cleanup_faults.extend(faults)
        if faults:
            if error is None:
                error=ValueError('owned staging cleanup failed')
                error.cleanup_faults=list(faults)
                raise error
            previous=getattr(error,'cleanup_faults',[])
            error.cleanup_faults=list(previous)+faults
            if callable(getattr(error,'add_note',None)):
                error.add_note('owned staging cleanup faults retained in cleanup_faults')
        return False


def _transport_plan(original,capsule,stage):
    import copy
    copied=copy.deepcopy(original)
    copied['plate']=stage.paths['plate']
    scene=_parse(capsule.scene_bytes)
    for i,actor in enumerate(scene['actors']):
        if (original['actors'][i]['png']!=actor['png'] or original['actors'][i]['base']!=actor['base']
                or original['framing_actors'][i]['png']!=actor['png']
                or original['framing_actors'][i]['base']!=actor['base']
                or original['framing_actors'][i]['bbox']!=actor['bbox']):
            raise ValueError('original rendered/framing role mismatch')
        copied['actors'][i]['png']=stage.paths['actor'+str(i)]
        copied['framing_actors'][i]['png']=stage.paths['actor'+str(i)]
    # Non-rendered extras are geometry-only. They must not name uncaptured assets.
    for row in copied['framing_actors'][len(scene['actors']):]:
        if 'png' in row:
            raise ValueError('unbound framing extra asset')
    return copied


def _verify_bridge(original,staged,capsule,stage):
    import copy
    stage.verify()
    _verify_capsule(capsule)
    expected=_transport_plan(original,capsule,stage)
    # Exact whole-plan equality proves all non-path geometry/trajectory fields.
    if staged!=expected:
        raise ValueError('QA byte transport changed plan geometry or roles')
    size=[original['W'],original['H']]
    _decode(capsule.source_bytes,size=size);_decode(capsule.plate_bytes,size=size)
    for payload in capsule.actor_bytes:
        _decode(payload,size=size,alpha=True)


def _qa_admit(scene,shot,steps,res,regions,encoded,*,policy_present=True):
    if type(res) is not int or not 18<=res<=MAX_QA_HEIGHT:
        raise ValueError('QA output height must be integer18..1080')
    if type(regions) is not int or not 0<=regions<=MAX_QA_REGIONS:
        raise ValueError('critical region count exceeded')
    if policy_present and res<32:
        raise ValueError('existing QA block metric requires output height at least32')
    pixels=res*(res*16//9)
    # One native trajectory pass; six conservative pixel-mask aggregation
    # units per region plus aggregate, not repeated full native renders.
    work=pixels*shot['frames']*len(steps)*(2*len(scene['actors'])+4+6*(regions+1))
    memory=_working_estimate(scene['W'],scene['H'],len(scene['actors']),encoded,pixels)
    if work>MAX_QA_WORK or memory>WORKING_BYTES:
        raise ValueError('QA output work/working estimate exceeded')
    return [res*16//9,res]


def reveal_map_diagnostic(capsule, *, scale=None, res=None):
    """In-memory guide plus existing native critical QA, on exact staged bytes.

    Resolution is explicit or spec.res/default1080, never silently lowered.
    No source preparation, models, codecs, publication or policy action occurs.
    """
    import copy
    from .reveal_policy import validate
    from .caption_bindings import prepared_identity
    from .motion import build_plan
    from . import qa
    if not isinstance(capsule,RevealInputs):
        raise ValueError('captured reveal inputs required')
    _verify_capsule(capsule)
    scene=_parse(capsule.scene_bytes);shot=_parse(capsule.shot_bytes);spec=_parse(capsule.spec_bytes)
    steps=_scales(scale)
    resolution=spec.get('res',1080) if res is None else res
    policy=shot.get('reveal_policy')
    if policy is not None:
        if not isinstance(policy,dict) or not isinstance(policy.get('regions'),list) or len(policy['regions'])>MAX_QA_REGIONS:
            raise ValueError('bounded explicit critical policy required')
        try:
            policy=validate(policy,[scene['W'],scene['H']],_sha(capsule.source_bytes))
        except OverflowError as error:
            raise ValueError('critical policy values must be representable') from error
        if any(row['frames']!='all' and row['frames'][1]>shot['frames'] for row in policy['regions']):
            raise ValueError('critical policy window exceeds shot')
    regions=len(policy['regions']) if policy is not None else 0
    encoded=sum(len(p) for p in (capsule.spec_bytes,capsule.scene_bytes,capsule.shot_bytes,
                                capsule.source_bytes,capsule.plate_bytes,*capsule.actor_bytes))
    _admit(scene,shot,len(steps),encoded)
    output_size=_qa_admit(scene,shot,steps,resolution,regions,encoded,policy_present=policy is not None)
    png,report=reveal_map_guide(capsule,scale=scale)
    report['schema']='reveal-diagnostic-v1'
    report['qa_output_size']=output_size
    report['qa_resolution_source']='spec_or_default' if res is None else 'explicit_library_argument'
    report['critical_metrics']={'status':'unavailable' if policy is None else 'measured_per_scale',
                                'scope':'existing_QA_raw_viewport_metrics_not_source_union_fraction'}
    report['qa_scope']='candidate_plan_not_verified_final_cut; on_exceeded_not_executed'
    reader=_proof_reader(capsule)
    started=time.monotonic()
    for row,amount in zip(report['steps'],steps):
        row['per_region']=[]
        if policy is None:
            row['critical']={'status':'unavailable','reason':'no_authored_reveal_policy'}
            row['prepared_binding']={'status':'unknown','reason':'no_authored_reveal_policy'}
            continue
        if time.monotonic()-started>MAX_SECONDS:
            raise ValueError('cooperative critical QA deadline exceeded')
        original=build_plan(scene,capsule.layers,shot['frames'],os.path.join(capsule.layers,'.unused-reveal-output'),
                            preset=shot.get('preset'),fps=spec.get('fps',24),res=resolution,motion_scale=amount)
        original['interp']='cubic'
        # This proof is obtained on ORIGINAL bytes/paths before staging.
        proof=prepared_identity(policy,original,reader=reader)
        _verify_capsule(capsule)
        with _StagedInputs(capsule) as stage:
            transported=_transport_plan(original,capsule,stage)
            _verify_bridge(original,transported,capsule,stage)
            checked=copy.deepcopy(transported)
            if proof.get('status')=='verified':
                checked['_caption_prepared_identity']=copy.deepcopy(proof)
            metrics=qa.show_through(checked,stage.paths['source'],reveal_policy=policy,
                                    batch_frames=True,per_region=True)
            stage.verify();_verify_bridge(original,transported,capsule,stage)
            expected_checked=copy.deepcopy(transported)
            if proof.get('status')=='verified':
                expected_checked['_caption_prepared_identity']=copy.deepcopy(proof)
            if checked!=expected_checked:
                raise ValueError('QA changed transported plan')
            aggregate=dict(metrics)
            table=aggregate.pop('per_region',None)
            if (not isinstance(table,list) or len(table)!=len(policy['regions']) or
                    any(not isinstance(value,dict) or value.get('id')!=region['id'] or
                        not isinstance(value.get('metrics'),dict) for value,region in zip(table,policy['regions']))):
                raise ValueError('QA returned incomplete per-region metrics')
            row['critical']=aggregate
            row['per_region']=table
            row['prepared_binding']=proof
        _verify_capsule(capsule)
    if time.monotonic()-started>MAX_SECONDS:
        raise ValueError('cooperative critical QA deadline exceeded')
    report['critical_transport']='exclusive_captured_PNG_copies_with_original_proof_and_plan_bridge'
    report['limits_scope']='source_and_output_work_estimates_with_cooperative_deadline_not_measured_RSS'
    report['working_estimate_ledger']={'encoded_copies':3,'fixed_source_bytes_per_pixel':128,
        'actor_source_bytes_per_pixel':40,'output_bytes_per_pixel':192,'headroom_bytes':16*1024**2,
        'helper_working_limit_bytes':WORKING_BYTES,
        'source_work_limit':MAX_WARP_WORK,'qa_work_limit':MAX_QA_WORK,
        'qa_native_passes_per_scale':1,'qa_region_aggregation_units':6,
        'cooperative_seconds_per_phase':MAX_SECONDS,
        'estimated_bytes':_working_estimate(scene['W'],scene['H'],len(scene['actors']),encoded,output_size[0]*output_size[1])}
    json.dumps(report,allow_nan=False)
    _verify_capsule(capsule)
    return png,report
