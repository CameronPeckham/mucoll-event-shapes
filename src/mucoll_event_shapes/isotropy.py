"""Spherical event isotropy using unregularized optimal transport.

Implements Cesarotti and Thaler, arXiv:2004.06125, with the conventions of
Matt LeBlanc's iso.py gist. See NOTICE for references and implementation changes.
SPDX-License-Identifier: GPL-3.0-or-later
"""

from functools import lru_cache
import operator
from typing import Optional

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._validation import _validate_momenta

__all__ = ["compute_spherical_isotropy", "make_sphere_reference"]


def _positive_integer(value: int, name: str) -> int:
    try:
        if isinstance(value, (bool, np.bool_)):
            raise TypeError
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return result


@lru_cache(maxsize=4)
def _sphere_reference(nside: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Construct HEALPix RING pixel centres, grouped by latitude ring."""
    rings = []
    for ring in range(1, 4 * nside):
        if ring < nside:
            count = 4 * ring
            z = 1.0 - ring**2 / (3.0 * nside**2)
            offset = 0.5
        elif ring <= 3 * nside:
            count = 4 * nside
            z = (2 * nside - ring) * 2.0 / (3.0 * nside)
            offset = 1.0 - 0.5 * (1 + (ring + nside) % 2)
        else:
            polar_ring = 4 * nside - ring
            count = 4 * polar_ring
            z = -1.0 + polar_ring**2 / (3.0 * nside**2)
            offset = 0.5
        phi = (np.arange(count) + offset) * (2.0 * np.pi / count)
        radius = np.sqrt((1.0 - z) * (1.0 + z))
        rings.append(np.column_stack((radius * np.cos(phi), radius * np.sin(phi),
                                      np.full(count, z))))
    directions = np.concatenate(rings)
    weights = np.full(len(directions), 1.0 / len(directions))
    weights.setflags(write=False)
    directions.setflags(write=False)
    return weights, directions


def make_sphere_reference(
    nside: int = 16,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return equal weights and HEALPix RING unit directions for a sphere.

    ``nside`` must be a positive power of two. There are ``12 * nside**2``
    points (3072 by default); the gist's ``nval`` corresponds to
    ``nside = 2**nval``. No healpy dependency is required. Construction is cached;
    returned arrays are independent copies, so callers cannot corrupt the cache.
    Build once and reuse the tuple across events.
    """
    nside = _positive_integer(nside, "nside")
    if nside & (nside - 1):
        raise ValueError("nside must be a positive power of two")
    weights, directions = _sphere_reference(nside)
    return weights.copy(), directions.copy()


def _real_array(value: ArrayLike, name: str) -> NDArray[np.float64]:
    try:
        raw = np.asarray(value)
        if raw.dtype.kind not in "iuf":
            raise ValueError
        with np.errstate(over="ignore", invalid="ignore"):
            result = np.asarray(raw, dtype=np.float64)
        if not np.all(np.isfinite(result)):
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain finite real numeric values") from exc
    return result


def _validate_reference(
    reference: tuple[ArrayLike, ArrayLike],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    try:
        raw_weights, raw_directions = reference
    except (TypeError, ValueError) as exc:
        raise ValueError("reference must be a (weights, directions) pair") from exc
    weights = _real_array(raw_weights, "reference weights")
    directions = _real_array(raw_directions, "reference directions")
    if weights.ndim != 1 or len(weights) == 0:
        raise ValueError("reference weights must have nonempty shape (M,)")
    if directions.shape != (len(weights), 3):
        raise ValueError("reference directions must have shape (M, 3)")
    # Values greater than one cannot be probability weights; checking before
    # summing also avoids overflow for malformed inputs.
    if np.any(weights < 0.0) or np.any(weights > 1.0):
        raise ValueError("reference weights must be nonnegative and sum to one")
    total = weights.sum()
    if not np.isclose(total, 1.0, rtol=1e-12, atol=1e-12):
        raise ValueError("reference weights must sum to one")
    lengths = np.hypot.reduce(directions, axis=1)
    if not np.allclose(lengths, 1.0, rtol=1e-12, atol=1e-12):
        raise ValueError("reference directions must be unit vectors")
    keep = weights > 0.0
    return weights[keep] / total, directions[keep] / lengths[keep, None]


def _event_distribution(
    p: NDArray[np.float64],
    energies: Optional[NDArray[np.float64]],
    recoil: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    keep = np.any(p != 0.0, axis=1)
    if energies is not None:
        keep &= energies > 0.0
        energies = energies[keep]
    p = p[keep]
    if len(p) == 0:
        return np.empty(0), np.empty((0, 3))

    # Normalize directions one row at a time. Common rescaling alone can erase
    # a tiny momentum whose explicit energy still gives it substantial weight.
    row_scales = np.max(np.abs(p), axis=1)
    row_vectors = p / row_scales[:, None]
    directions = row_vectors / np.hypot.reduce(row_vectors, axis=1)[:, None]
    momentum_scale = np.max(row_scales)
    scaled_p = p / momentum_scale
    if energies is None:
        weights = np.hypot.reduce(scaled_p, axis=1)
    else:
        weights = energies / np.max(energies)

    if recoil:
        recoil_p = -np.sum(scaled_p, axis=0)
        recoil_norm = np.hypot.reduce(recoil_p)
        if recoil_norm > 0.0:
            if energies is not None:
                # Recoil energy and supplied energies must use the same units.
                common_scale = max(momentum_scale, np.max(energies))
                weights = energies / common_scale
                recoil_weight = recoil_norm * (momentum_scale / common_scale)
            else:
                recoil_weight = recoil_norm
            weights = np.append(weights, recoil_weight)
            directions = np.vstack((directions, recoil_p / recoil_norm))

    keep = weights > 0.0
    weights = weights[keep]
    return weights / weights.sum(), directions[keep]


def compute_spherical_isotropy(
    momenta: ArrayLike,
    *,
    energies: Optional[ArrayLike] = None,
    reference: Optional[tuple[ArrayLike, ArrayLike]] = None,
    recoil: bool = False,
    max_iterations: int = 1_000_000,
) -> float:
    """Return spherical event isotropy I_sph for one event of shape ``(N, 3)``.

    Minimize ``sum(flow_ij * 2 * (1 - direction_i dot reference_j))`` with
    event and reference weights as transport marginals. Lower values are more
    isotropic. The continuum massless, momentum-balanced limits are 0 for a
    uniform sphere and 1 for an equal back-to-back pair. ``1 - I_sph`` is iota.
    Finite reference resolution introduces orientation dependence and can give
    I_sph > 1; unbalanced events can also exceed 1. Results are not clipped.

    ``energies`` optionally supplies finite nonnegative weights with shape
    ``(N,)``, normalized by their sum. Otherwise use |p| (the massless
    convention). Zero momentum or zero energy particles are ignored, including
    in recoil construction. No remaining weight returns NaN; one particle is
    defined. Inputs are never modified. Energies need not equal |p|, but massive
    energy weighting does not generally preserve the massless [0, 1] bound.

    ``reference`` is a (weights, unit directions) pair with shapes (M,) and
    (M, 3); weights must be nonnegative and sum to one. Defaults to the cached
    nside=16 sphere. Use ``make_sphere_reference`` for another resolution.

    ``recoil=True`` appends a massless particle with momentum -sum(p) and
    energy |sum(p)| before normalization. This changes the measured event;
    explicit energies must use the same units as the momenta. No boost or
    particle selection is performed; choose the measurement frame beforehand.

    Requires the optional POT dependency (``pip install
    'mucoll-event-shapes[isotropy]'``), imported only for defined calculations.
    Uses an unregularized CPU transport solver with O(N*M) cost-matrix memory.
    Invalid inputs raise ValueError. A solver failure or iteration limit raises
    RuntimeError rather than returning a partial optimization result.
    """
    iterations = _positive_integer(max_iterations, "max_iterations")
    if not isinstance(recoil, (bool, np.bool_)):
        raise ValueError("recoil must be a boolean")
    p = _validate_momenta(momenta)
    e = None
    if energies is not None:
        e = _real_array(energies, "energies")
        if e.shape != (len(p),) or np.any(e < 0.0):
            raise ValueError("energies must have shape (N,) and be nonnegative")
    ref_weights, ref_directions = _validate_reference(
        _sphere_reference(16) if reference is None else reference
    )
    weights, directions = _event_distribution(p, e, recoil)
    if len(weights) == 0:
        return float("nan")

    try:
        import ot
    except ModuleNotFoundError as exc:
        if exc.name != "ot":
            raise
        raise ImportError(
            "Spherical isotropy requires POT; install "
            "'mucoll-event-shapes[isotropy]'"
        ) from exc

    cosines = np.clip(directions @ ref_directions.T, -1.0, 1.0)
    cost = np.ascontiguousarray(2.0 * (1.0 - cosines), dtype=np.float64)
    value, log = ot.emd2(
        weights, ref_weights, cost, numItermax=iterations, log=True
    )
    if log["result_code"] != 1 or log["warning"] is not None or not np.isfinite(value):
        raise RuntimeError(
            "Spherical isotropy transport solver failed: "
            f"{log['warning'] or 'invalid result'} "
            f"(result_code={log['result_code']}, max_iterations={iterations})"
        )
    return float(value)
