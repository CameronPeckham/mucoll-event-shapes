"""Linearized three-dimensional tensor observables for a single event.

Adapted from mucoll-plotting, which credits the Rivet ATLAS_2020_I1808726
analysis by Javier Llorente and Deepak Kar. See NOTICE for provenance.
SPDX-License-Identifier: GPL-3.0-or-later
"""

from typing import Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._validation import _prepare_momenta


def compute_linearized_sphericity_tensor_xyz(
    momenta: ArrayLike,
) -> Optional[NDArray[np.float64]]:
    """Return the symmetric, trace-one linearized momentum tensor.

    ``momenta`` has shape ``(N, 3)`` with columns ``px, py, pz``. The tensor is
    ``sum(outer(p, p) / |p|) / sum(|p|)``. Zero vectors are ignored; no nonzero
    momenta gives ``None``. Invalid shapes or nonfinite/nonreal components raise
    ``ValueError``. The input is never modified.
    """
    p, norms, _ = _prepare_momenta(momenta)
    if len(p) == 0:
        return None

    directions = p / norms[:, None]
    weights = norms / np.sum(norms)
    tensor = (directions.T * weights) @ directions
    return (tensor + tensor.T) / 2.0


def compute_sphericity_eigenvalues_xyz(
    momenta: ArrayLike,
) -> Optional[NDArray[np.float64]]:
    """Return linearized tensor eigenvalues in descending order, or ``None``.

    Roundoff outside the nonnegative domain is clipped and the eigenvalues are
    normalized to sum to one. These are not quadratic sphericity eigenvalues.
    """
    tensor = compute_linearized_sphericity_tensor_xyz(momenta)
    if tensor is None:
        return None
    eigenvalues = np.maximum(np.linalg.eigvalsh(tensor)[::-1], 0.0)
    return eigenvalues / np.sum(eigenvalues)


def compute_tensor_event_shapes(momenta: ArrayLike) -> Optional[dict[str, float]]:
    """Return linearized S, A, C, and D from one eigendecomposition.

    The keys are ``sphericity``, ``aplanarity``, ``c_parameter``, and
    ``d_parameter``. S and A use the linearized tensor, matching mucoll-plotting;
    conventional quadratic S and A are different observables. An event without
    nonzero momenta returns ``None``; one nonzero momentum gives four zeros
    up to floating-point roundoff.
    """
    eigenvalues = compute_sphericity_eigenvalues_xyz(momenta)
    if eigenvalues is None:
        return None
    l1, l2, l3 = eigenvalues
    return {
        "sphericity": float(1.5 * (l2 + l3)),
        "aplanarity": float(1.5 * l3),
        "c_parameter": float(3.0 * (l1 * l2 + l1 * l3 + l2 * l3)),
        "d_parameter": float(27.0 * l1 * l2 * l3),
    }
