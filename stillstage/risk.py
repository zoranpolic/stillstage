"""Conservative cutout heuristics, not calibrated probabilities or visual QA.

Callers must zero excluded regions in alpha BEFORE alpha_risk: excluded pixels
are intentional background, not discarded foreground. All alpha is byte scale.
"""
import copy
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

# Explicit policy knobs. A score of 1 means either threshold is reached.
SEMI_FRACTION_THRESHOLD = 0.35
DROPPED_MASS_THRESHOLD = 0.08
FOREGROUND_ALPHA = 8
OPAQUE_ALPHA = 247


def alpha_risk(alpha, kept_mask):
    """Summarize pre-fill alpha against retained components, without mutating it.

    Dropped mass is sum(alpha outside kept)/sum(alpha), including faint alpha.
    Semitransparency counts only 8 < alpha < 247 among alpha > 8 pixels.
    Missing arrays yield unavailable metadata; malformed arrays raise ValueError.
    """
    if alpha is None or kept_mask is None:
        return {'available': False}
    a, kept = np.asarray(alpha), np.asarray(kept_mask)
    if a.ndim != 2 or a.shape != kept.shape:
        raise ValueError('alpha and kept_mask must have matching 2D shapes')
    if (not np.issubdtype(a.dtype, np.number) or np.iscomplexobj(a)
            or not np.isfinite(a).all() or np.any(a < 0) or np.any(a > 255)):
        raise ValueError('alpha must contain finite byte-scale values (0..255)')
    if not (np.issubdtype(kept.dtype, np.number) or kept.dtype == np.bool_) or not np.isfinite(kept).all():
        raise ValueError('kept_mask must contain finite numeric or boolean values')
    kept = kept != 0
    fg = a > FOREGROUND_ALPHA
    semi = fg & (a < OPAQUE_ALPHA)
    mass = float(a.sum(dtype=np.float64))
    dropped_mass = float(a[~kept].sum(dtype=np.float64))
    count = int(fg.sum())
    return {'available': True, 'foreground_pixels': count,
            'semi_pixels': int(semi.sum()), 'kept_pixels': int((fg & kept).sum()),
            'dropped_pixels': int((fg & ~kept).sum()), 'alpha_mass': mass,
            'dropped_alpha_mass': dropped_mass,
            'semi_fraction': float(semi.sum() / count) if count else 0.0,
            'dropped_mass_fraction': dropped_mass / mass if mass else 0.0}


def risk_decision(stats, safe='auto', smear=False):
    """Choose camera-only fallback; True forces it and False explicitly disables it.

    Auto falls back for unknown stats, a smear flag, or either policy threshold.
    Score is max(metric/threshold), clipped to [0,1], NOT a probability.
    Module constants are configurable policy thresholds, not learned calibration.
    Legacy soft_fraction/dropped_fraction stats use foreground pixel fractions;
    their dropped fraction is never interpreted or reported as alpha mass.
    """
    if not (safe is True or safe is False or (isinstance(safe, str) and safe == 'auto')):
        raise ValueError("safe must be True, False, or 'auto'")
    if not isinstance(smear, (bool, np.bool_)):
        raise ValueError('smear must be boolean')
    reasons = []
    metric_basis = 'unknown'
    unknown = not isinstance(stats, dict)
    if not unknown:
        # Prefer the richer alpha schema if present; never hide malformed alpha
        # stats by silently retrying a legacy metric in the same dictionary.
        alpha_schema = any(k in stats for k in ('semi_fraction', 'dropped_mass_fraction', 'foreground_pixels'))
        legacy_schema = 'soft_fraction' in stats or 'dropped_fraction' in stats
        metric_basis = ('alpha_mass' if alpha_schema else
                        'foreground_pixel_fractions' if legacy_schema else 'unknown')
        try:
            if alpha_schema:
                semi = float(stats['semi_fraction'])
                dropped = float(stats['dropped_mass_fraction'])
                count = float(stats['foreground_pixels'])
                known = bool(stats.get('available', False)) and math.isfinite(count) and count > 0
            elif legacy_schema:
                semi = float(stats['soft_fraction'])
                dropped = float(stats['dropped_fraction'])
                known = stats.get('available', True) is not False
            else:
                known = False
                semi = dropped = 0.0
            unknown = not (known and math.isfinite(semi) and math.isfinite(dropped)
                           and 0 <= semi <= 1 and 0 <= dropped <= 1)
        except (KeyError, TypeError, ValueError, OverflowError):
            unknown = True
    if unknown:
        score = 1.0
        reasons.append('unknown_cutout_stats')
    else:
        score = min(1.0, max(semi / SEMI_FRACTION_THRESHOLD, dropped / DROPPED_MASS_THRESHOLD))
        if semi >= SEMI_FRACTION_THRESHOLD:
            reasons.append('high_semitransparency')
        if dropped >= DROPPED_MASS_THRESHOLD:
            reasons.append('dropped_foreground_mass' if metric_basis == 'alpha_mass'
                           else 'dropped_foreground_pixels')
    if smear:
        score = 1.0
        reasons.append('smear_detected')
    fallback = bool(score >= 1)
    if safe is True:
        fallback = True
        reasons.append('safe_forced')
    elif safe is False:
        fallback = False
        reasons.append('safe_disabled')
    return {'score': float(score), 'reasons': reasons, 'fallback': fallback,
            'unknown': bool(unknown), 'mode': safe, 'metric_basis': metric_basis}


def stage_original_scene(source, scene, outdir):
    """Stage original decoded pixels as plate.png, with no moving actor layers.

    Requires a fresh directory: never replaces any existing output. Actor metadata
    remains available to camera/caption framing via framing_actors. No inpainting,
    resampling, compositing, or generated imagery is used.
    """
    source = Path(source).resolve()
    result = copy.deepcopy(scene)
    with Image.open(source) as image:
        image.load()
        original = image.copy()
    result.update(W=original.width, H=original.height, source=str(source), actors=[])
    result['framing_actors'] = copy.deepcopy(scene.get('framing_actors', scene.get('actors', [])))
    # Validate JSON before claiming an output directory.
    payload = json.dumps(result, indent=1)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=False)
    with (outdir / 'plate.png').open('xb') as output:
        original.save(output, format='PNG')
    with (outdir / 'scene.json').open('x') as output:
        output.write(payload)
    return result
