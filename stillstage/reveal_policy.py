"""Validation for an explicitly requested critical-fill reveal budget."""
import math
from numbers import Real
from .caption_protection import validate as validate_regions


def validate(record, source_size, source_sha256=None):
    result = validate_regions(record, source_size, source_sha256)
    budget = result.get('max_critical_revealed_pct')
    if (not isinstance(budget, Real) or isinstance(budget, bool)
            or not math.isfinite(budget) or not 0 <= budget <= 100):
        raise ValueError('max_critical_revealed_pct must be finite from 0 to 100')
    if result.get('on_exceeded') not in ('safe_original', 'report'):
        raise ValueError('on_exceeded must be safe_original or report')
    return result
