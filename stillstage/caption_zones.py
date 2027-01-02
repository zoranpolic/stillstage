"""Pure source-space alpha diagnostics for manually accepted caption owners.

Bindings are caller-supplied metadata, not hashes computed from these arrays.
Coverage and alpha support do not establish semantic or visible ownership.
"""
import copy
import math
from numbers import Real
import numpy as np


# Portable JSON/report bounds; no global interpreter integer-limit changes.
MAX_INTEGER = 2**31 - 1


def _number(value):
    if not isinstance(value,Real) or isinstance(value,(bool,np.bool_)):return False
    try:return math.isfinite(float(value))
    except (OverflowError,ValueError,TypeError):return False


def _sha(value):
    if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdefABCDEF' for c in value):
        raise ValueError('binding needs full SHA256 metadata')
    return value.lower()


def _vector(value,length):
    if not isinstance(value,(list,tuple)) or len(value)!=length or not all(_number(x) for x in value):
        raise ValueError('geometry needs finite numeric coordinates')
    return [float(x) for x in value]


def analyze_zones(record, actors, layers, *, frames=None):
    """Return diagnostics without IO, mutation, preparation or ownership acceptance.

    ``layers`` is ordered like scene.actors: uint8 HxW alpha or HxWx4 RGBA.
    Regions use source-pixel half-open XYXY rectangles, including fractional edges.
    ``frames=None`` validates bounded window shape only; the caller must check shot length.
    Dimensions, frame counts and window endpoints are limited to signed 32-bit integers.
    """
    if not isinstance(record,dict):raise ValueError('record must be an object')
    size=record.get('source_size')
    if not isinstance(size,(list,tuple)) or len(size)!=2 or any(type(x) is not int or not 0<x<=MAX_INTEGER for x in size):
        raise ValueError('source_size needs positive integer width and height')
    W,H=size
    source_sha=_sha(record.get('source_sha256'));scene_sha=_sha(record.get('prepared_scene_sha256'))
    coverage=record.get('coverage','unknown')
    if coverage not in ('complete','partial','unknown'):raise ValueError('invalid coverage')
    if frames is not None and (type(frames) is not int or not 0<frames<=MAX_INTEGER):raise ValueError('frames needs positive integer')
    if not isinstance(actors,(list,tuple)) or not isinstance(layers,(list,tuple)) or len(actors)!=len(layers):
        raise ValueError('actors and layers must have matching ordered entries')
    metadata=[];alphas=[]
    for i,(actor,layer) in enumerate(zip(actors,layers)):
        if not isinstance(actor,dict):raise ValueError('actor must be an object')
        if 'index' in actor and (type(actor['index']) is not int or actor['index']!=i):raise ValueError('actor index/order mismatch')
        bbox=_vector(actor.get('bbox'),4);base=_vector(actor.get('base'),2)
        x,y,w,h=bbox
        if not 0<=x<x+w<=W or not 0<=y<y+h<=H:raise ValueError('actor bbox must fit source')
        if 'prop' in actor and type(actor['prop']) is not bool:raise ValueError('prop metadata must be boolean')
        if not isinstance(layer,np.ndarray) or layer.dtype!=np.uint8 or layer.shape not in ((H,W),(H,W,4)):
            raise ValueError('layers need same-size uint8 alpha or RGBA arrays')
        alpha=layer if layer.ndim==2 else layer[:,:,3]
        metadata.append({'index':i,'layer_sha256':_sha(actor.get('layer_sha256')),'bbox':bbox,'base':base,
                         'prop':actor.get('prop',False)})
        alphas.append(alpha)
    regions=record.get('regions')
    if not isinstance(regions,list):raise ValueError('regions must be a list')
    rows=[];ids=set()
    for region in regions:
        if not isinstance(region,dict):raise ValueError('region must be an object')
        name=region.get('id')
        if not isinstance(name,str) or not name or name in ids:raise ValueError('region IDs must be unique nonempty strings')
        kind=region.get('kind')
        if kind is not None and (not isinstance(kind,str) or not kind):raise ValueError('kind must be a nonempty string or None')
        ids.add(name);rect=_vector(region.get('rect'),4);x0,y0,x1,y1=rect
        if not 0<=x0<x1<=W or not 0<=y0<y1<=H:raise ValueError('region must fit source')
        window=region.get('frames','all')
        if window!='all' and (not isinstance(window,(list,tuple)) or len(window)!=2 or
                any(type(v) is not int for v in window) or not 0<=window[0]<window[1]<=MAX_INTEGER or
                frames is not None and window[1]>frames):raise ValueError('invalid local frame window')
        ix0,iy0=math.floor(x0),math.floor(y0);ix1,iy1=math.ceil(x1),math.ceil(y1)
        xs=np.arange(ix0,ix1,dtype=np.float64);ys=np.arange(iy0,iy1,dtype=np.float64)
        weights=np.multiply.outer(np.minimum(ys+1,y1)-np.maximum(ys,y0),np.minimum(xs+1,x1)-np.maximum(xs,x0))
        area=float(weights.sum())
        if not math.isfinite(area) or area<=0:raise ValueError('region area is not representable')
        cropped=[alpha[iy0:iy1,ix0:ix1] for alpha in alphas]
        support_count=np.zeros(weights.shape,np.uint32)
        for alpha in cropped:support_count+=(alpha>0)
        fraction=lambda mask:float(np.sum(weights*mask,dtype=np.float64)/area)
        overlap=fraction(support_count>1);uncovered=fraction(support_count==0)
        measurements=[];full=[]
        for meta,alpha in zip(metadata,cropped):
            owner={'actor_index':meta['index'],'layer_sha256':meta['layer_sha256'],'bbox':list(meta['bbox']),'base':list(meta['base'])}
            candidate={'owner':owner,'prepared_scene_sha256':scene_sha,'source_sha256':source_sha,
                       'source_size':[W,H],'needs_author_acceptance':True,'accepted':False}
            measurements.append(dict(copy.deepcopy(meta),alpha_mass_fraction=float(np.sum(weights*(alpha.astype(np.float64)/255),dtype=np.float64)/area),
                support_fraction=fraction(alpha>0),opaque_fraction=fraction(alpha==255),fractional_fraction=fraction((alpha>0)&(alpha<255)),
                overlap_fraction=fraction((alpha>0)&(support_count>1)),candidate=candidate))
            if np.all(alpha==255) and np.all(support_count==1):full.append(candidate)
        measurements.sort(key=lambda item:(-item['alpha_mass_fraction'],item['index']))
        ties=([m['index'] for m in measurements if m['alpha_mass_fraction']==measurements[0]['alpha_mass_fraction']]
              if measurements and measurements[0]['alpha_mass_fraction']>0 else [])
        reasons=[]
        if uncovered>0:reasons.append('uncovered')
        if overlap>0:reasons.append('overlapping_layers')
        if sum(m['support_fraction']>0 for m in measurements)>1:reasons.append('mixed_support')
        if any(m['fractional_fraction']>0 for m in measurements):reasons.append('fractional_alpha')
        if len(ties)>1:reasons.append('tied_candidates')
        if not full and not reasons:reasons.append('no_unique_opaque_full_support')
        rows.append({'id':name,'rect':rect,'frames':copy.deepcopy(window),'kind':kind,
                     'area':area,'layers':measurements,'overlap_fraction':overlap,'uncovered_fraction':uncovered,
                     'plate_candidate_uncovered_fraction':uncovered,'tied_top_candidates':ties,
                     'suggestion':copy.deepcopy(full[0]) if len(full)==1 else None,'reasons':reasons})
    return {'schema':'caption-zones-v1','source_size':[W,H],'source_sha256':source_sha,'prepared_scene_sha256':scene_sha,
            'coverage':coverage,'frame_window_validation':'bounded' if frames is not None else 'shape_only',
            'binding_scope':'caller_supplied_metadata_not_verified_array_or_file_hashes',
            'ownership_scope':'alpha_support_not_semantic_or_visible_ownership','regions':rows}
