"""Source-space threshold-support locating guide, never a reveal-budget verdict."""
import math
from numbers import Real
import numpy as np
from .fast2d import _actor_matrix


def _finite(value):
    if not isinstance(value, Real) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError, TypeError):
        return False


def source_reveal_union(plan, alpha_arrays, threshold=127):
    """Union of untransformed rest support minus combined moved support.

    Arrays are source-sized uint8 alpha in exact plan actor order. Nearest-neighbor
    source-canvas warps use the renderer's actor matrix/pivot and border zero.
    Camera values are deliberately ignored; camera count only binds the timeline.
    Fractional coverage/compositing, filled pixels, critical regions and viewport
    visibility are not measured. There is no source-file access or policy action.
    """
    import cv2
    if not isinstance(plan, dict) or any(type(plan.get(k)) is not int or plan[k] <= 0 for k in ('W','H')):
        raise ValueError('plan needs positive integer source dimensions')
    if type(threshold) is not int or not 0 <= threshold <= 255:
        raise ValueError('threshold must be an integer from 0 to 255')
    actors, motions = plan.get('actors'), plan.get('motion')
    if not isinstance(actors, (list,tuple)) or not isinstance(motions,(list,tuple)):
        raise ValueError('plan needs actor and motion lists')
    try:
        alphas=list(alpha_arrays)
    except TypeError as error:
        raise ValueError('alpha arrays must match actors') from error
    if len(alphas)!=len(actors) or len(motions)!=len(actors):
        raise ValueError('alpha and motion counts must match actors')
    shape=(plan['H'],plan['W']);union=np.zeros(shape,bool)
    result={'mask':union,'scope':'source_space_locating_guide','status':'measured',
            'source_union_pixels':0,'source_union_fraction':0.,'bbox':None,'threshold':threshold,
            'limitations':['camera and viewport deliberately ignored',
                           'threshold support discards fractional alpha and compositing',
                           'not raw visible fill, critical-zone percentage, quality or clearance']}
    if not actors:
        result['status']='no_moving_layers';return result
    if any(not isinstance(m,(list,tuple)) for m in motions):
        raise ValueError('motion windows must be sequences')
    n=len(motions[0])
    if n<=0 or any(len(m)!=n for m in motions):
        raise ValueError('motion windows must be nonempty and equal')
    if 'camera' in plan and (not isinstance(plan['camera'],(list,tuple)) or len(plan['camera'])!=n):
        raise ValueError('motion and camera windows differ')
    supports=[]
    for actor,alpha,motion in zip(actors,alphas,motions):
        if not isinstance(actor,dict) or not isinstance(actor.get('base'),(list,tuple)) or len(actor['base'])!=2 or not all(_finite(v) for v in actor['base']):
            raise ValueError('actor base must contain two finite coordinates')
        if 'bbox' in actor:
            box=actor['bbox']
            if not isinstance(box,(list,tuple)) or len(box)!=4 or not all(_finite(v) for v in box) or box[2]<=0 or box[3]<=0:
                raise ValueError('actor bbox must have finite positive geometry')
        if not isinstance(alpha,np.ndarray) or alpha.dtype!=np.uint8 or alpha.shape!=shape:
            raise ValueError('alpha must be source-sized uint8')
        for state in motion:
            if not isinstance(state,(list,tuple)) or len(state)!=4 or not all(_finite(v) for v in state) or state[1]<=0 or state[2]<=0:
                raise ValueError('motion states need finite rotation, positive scales and displacement')
        supports.append(np.ascontiguousarray(alpha>threshold,dtype=np.uint8))
    rest=np.logical_or.reduce(supports)
    for frame in range(n):
        moved=np.zeros(shape,bool)
        for actor,motion,support in zip(actors,motions,supports):
            try:
                matrix=_actor_matrix(actor['base'],motion[frame])
            except (OverflowError, FloatingPointError) as error:
                raise ValueError('unrepresentable actor transform') from error
            if not np.isfinite(matrix).all():
                raise ValueError('unrepresentable actor transform')
            warped=cv2.warpAffine(support,matrix,(plan['W'],plan['H']),flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT,borderValue=0)
            moved |= warped>0
        union |= rest & ~moved
    pixels=int(union.sum());ys,xs=np.nonzero(union)
    result.update(source_union_pixels=pixels,source_union_fraction=pixels/(plan['W']*plan['H']),
                  bbox=[int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1] if pixels else None)
    return result
