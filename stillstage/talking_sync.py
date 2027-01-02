"""Pure advisory activity timing, not phoneme recognition or lip-sync approval."""
import math
from numbers import Real
from statistics import median


def _values(values, name, upper=None):
    try:
        result = list(values)
    except TypeError as error:
        raise ValueError(name + ' must be a finite numeric sequence') from error
    normalized = []
    for value in result:
        if not isinstance(value, Real) or isinstance(value, bool):
            raise ValueError(name + ' contains invalid values')
        try:
            number = float(value)
        except (OverflowError, ValueError, TypeError) as error:
            raise ValueError(name + ' contains unrepresentable values') from error
        if not math.isfinite(number) or number < 0 or (upper is not None and number > upper):
            raise ValueError(name + ' contains invalid values')
        normalized.append(number)
    return normalized



def _correlation(a, b):
    ma, mb = math.fsum(a)/len(a), math.fsum(b)/len(b)
    da, db = [v-ma for v in a], [v-mb for v in b]
    va, vb = math.fsum(v*v for v in da), math.fsum(v*v for v in db)
    if va <= 1e-24 or vb <= 1e-24:
        return None
    return max(-1., min(1., math.fsum(x*y for x,y in zip(da,db))/math.sqrt(va*vb)))


def analyze_activity(audio_activity, pose_openings, fps, *, max_lag=12, pose_labels=None):
    """Compare already aligned arrays; positive lag means the mouth is later.

    max_lag is an explicit portable integer in 1..2**31-1; it is never
    silently clamped in the report. Unsupported or unreportable controls fail.
    Each lag uses its real overlap, independently centered Pearson correlation,
    with at least eight samples and half the full input. No padding, interpolation
    or concatenation across cuts occurs here. Audio is peak-scaled to avoid numeric
    overflow. Loud samples exceed both the median and ten percent of peak; any
    positive opening counts open. These are explicit advisory heuristics.

    Non-dead open fractions below .1 or above .9, exact/near tied peaks
    (within .01 correlation), and maxima within one frame of the requested or
    effective support-limited search edge are
    unknown. Constant/silent/short data cannot produce a lag PASS. A dead mouth
    over varying active voice still fails, with correlation/lag unavailable.
    Weak correlation below .5 is unknown, never a confirmed defect. A loud-open
    ratio below .6 is a warning only. Apart from dead_mouth, failure requires
    correlation at least .5 and absolute lag above one frame, after uncertainty
    guards. Warnings alone do not change status.
    Labels count actual short label runs only; equal opening values never imply
    REST versus MBP. Boundary runs are counted without claiming authored flicker.
    No file, audio, video, rendering, alignment-binding or release decision occurs.
    """
    if not isinstance(fps, Real) or isinstance(fps, bool):
        raise ValueError('fps must be finite and positive')
    try:
        fps = float(fps)
    except (OverflowError, ValueError, TypeError) as error:
        raise ValueError('fps must be representable') from error
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError('fps must be finite and positive')
    if type(max_lag) is not int or not 1 <= max_lag <= 2**31-1:
        raise ValueError('max_lag must be an integer from 1 to 2**31-1')
    audio = _values(audio_activity, 'audio activity')
    opening = _values(pose_openings, 'pose openings', 1)
    if len(audio) != len(opening):
        raise ValueError('activity arrays must have equal length')
    n = len(audio)
    labels = None
    if pose_labels is not None:
        try:
            labels = list(pose_labels)
        except TypeError as error:
            raise ValueError('pose_labels must be a sequence') from error
        if len(labels) != n or any(not isinstance(v, str) or not v for v in labels):
            raise ValueError('pose_labels must have one nonempty label per frame')
    short = None
    if labels is not None:
        short = 0
        start = 0
        for end in range(1,n+1):
            if end == n or labels[end] != labels[start]:
                short += int(end-start < 2)
                start = end
    result = {'status':'unknown','advisory':True,'qualification':'activity proxy only; not lip-sync approval',
              'fps':float(fps),'frames':n,'lag_frames':None,'correlation':None,
              'loud_open_ratio':None,'opening_fraction':sum(v>0 for v in opening)/n if n else None,
              'short_pose_runs':short,'reasons':[],'warnings':[],
              'lag_convention':'positive means mouth later than audio','max_lag':max_lag,
              'thresholds':{'absolute_lag_frames':1,'correlation':.5,'loud_open_ratio':.6,
                            'opening_fraction_min':.1,'opening_fraction_max':.9,'edge_margin_frames':1},
              'min_support':max(8,(n+1)//2),'candidates':[]}
    if n < 8:
        result['reasons']=['insufficient_samples'];return result
    peak = max(audio, default=0.)
    if peak == 0:
        result['reasons']=['silent_audio'];return result
    audio = [v/peak for v in audio]
    if max(audio)-min(audio) <= 1e-12:
        result['reasons']=['constant_audio'];return result
    loud_threshold = max(median(audio),.1)
    loud = [i for i,v in enumerate(audio) if v > loud_threshold]
    if len(loud) < 2:
        result['reasons']=['insufficient_active_samples'];return result
    ratio = sum(opening[i]>0 for i in loud)/len(loud)
    result['loud_open_ratio']=ratio
    if ratio < .6:result['warnings'].append('low_loud_open_ratio')
    if max(opening)==0:
        result.update(status='fail', reasons=['dead_mouth']);return result
    opening_fraction=sum(value>0 for value in opening)/n
    result['opening_fraction']=opening_fraction
    low_variance=opening_fraction < .1 or opening_fraction > .9
    if low_variance:result['reasons'].append('low_opening_variance')
    limit = min(max_lag, n-result['min_support'])
    result['effective_max_lag']=limit
    for lag in range(-limit,limit+1):
        a,b = (audio[:-lag],opening[lag:]) if lag>0 else ((audio[-lag:],opening[:lag]) if lag<0 else (audio,opening))
        correlation = _correlation(a,b)
        if correlation is not None:
            result['candidates'].append({'lag':lag,'correlation':correlation,'support':len(a)})
    if not result['candidates']:
        result['reasons'].append('constant_opening_or_overlap');return result
    best = max(result['candidates'],key=lambda r:r['correlation'])
    result.update(lag_frames=best['lag'],correlation=best['correlation'])
    if sum(r['correlation'] >= best['correlation']-.01 for r in result['candidates'])>1:
        result['reasons'].append('ambiguous_lag')
    if abs(best['lag'])>=max(0,max_lag-1):
        result['reasons'].append('lag_search_boundary')
    elif limit < max_lag and abs(best['lag']) >= max(0,limit-1):
        result['reasons'].append('lag_support_boundary')
    if best['correlation']<.5:result['reasons'].append('weak_correlation')
    if result['reasons']:
        return result
    if abs(best['lag'])>1:result['reasons'].append('lag_exceeds_threshold')
    result['status']='fail' if result['reasons'] else 'pass'
    return result
