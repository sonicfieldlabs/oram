"""oram.dsp.reverse — buffer reversal."""

from __future__ import annotations

import numpy as np


def reverse(buffer: np.ndarray) -> np.ndarray:
    """reverse audio buffer along the time axis.

    preserves channel layout. returns a new finite array.
    """
    result = np.flip(buffer, axis=0).copy()
    if result.size > 0 and not np.isfinite(result).all():
        np.nan_to_num(result, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return result
