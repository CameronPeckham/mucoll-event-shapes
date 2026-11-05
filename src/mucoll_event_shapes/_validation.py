"""Shared preparation of single-event momentum arrays."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _validate_momenta(momenta: ArrayLike) -> NDArray[np.float64]:
    """Validate the shared momentum contract without rescaling or filtering."""
    try:
        raw = np.asarray(momenta)
    except (TypeError, ValueError) as exc:
        raise ValueError("momenta must be a real numeric array with shape (N, 3)") from exc
    if raw.ndim != 2 or raw.shape[1] != 3:
        raise ValueError("momenta must have shape (N, 3)")
    if raw.dtype.kind not in "iuf":
        raise ValueError("momenta must contain real numeric components")
    with np.errstate(over="ignore", invalid="ignore"):
        p = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(p)):
        raise ValueError("momenta must contain only finite components")
    return p


def _prepare_momenta(
    momenta: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:
    """Validate, rescale, and remove zero vectors without changing the input.

    Event shapes are invariant under a common positive momentum scale. Scaling
    by the largest component before taking norms avoids overflow and underflow
    for events expressed in very large or very small units. The third return
    value counts nonzero input vectors before scaling: numerically negligible
    rows may underflow to zero without changing the event's multiplicity.
    """
    p = _validate_momenta(momenta)
    if len(p) == 0:
        return p, np.empty(0, dtype=np.float64), 0

    nonzero_count = int(np.count_nonzero(np.any(p != 0.0, axis=1)))
    scale = np.max(np.abs(p))
    if scale == 0.0:
        return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.float64), 0
    p = p / scale
    norms = np.hypot.reduce(p, axis=1)
    nonzero = norms > 0.0
    return p[nonzero], norms[nonzero], nonzero_count
