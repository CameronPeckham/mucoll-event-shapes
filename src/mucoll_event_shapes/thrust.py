"""Candidate enumeration and iterative thrust maximization for one event.

Adapted from mucoll-plotting, which credits Rivet 1.1.3 (Andy Buckley) and the
Herwig++/HERWIG tasso implementation. The exact hemisphere enumeration is
modified to handle coplanar and collinear momenta. See NOTICE for provenance.
SPDX-License-Identifier: GPL-3.0-or-later
"""

import operator
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._validation import _prepare_momenta


def _canonical_axis(axis: NDArray[np.float64]) -> NDArray[np.float64]:
    """Choose one of the equivalent signs of a unit axis."""
    return -axis if axis[np.argmax(np.abs(axis))] < 0.0 else axis


def _exact_thrust(
    p: NDArray[np.float64], norms: NDArray[np.float64]
) -> tuple[float, NDArray[np.float64]]:
    """Enumerate hemisphere cells by sweeping each particle's boundary circle.

    For signs s_i, the candidate axis is parallel to sum(s_i p_i). Every
    hemisphere cell touches a boundary perpendicular to at least one momentum.
    On that circle, the other particles change hemisphere only at pair-defined
    crossing angles. Sampling the intervening arcs and both sides of the
    boundary covers all cells, including coincident boundaries in planar events.
    The time complexity is O(N**3), with O(N**2) temporary storage.
    """
    directions = p / norms[:, None]
    denominator = np.sum(norms)
    best_thrust = -1.0
    best_axis = directions[0].copy()
    roundoff = 32.0 * np.finfo(float).eps

    for pivot in directions:
        reference = np.eye(3)[np.argmin(np.abs(pivot))]
        x = np.cross(pivot, reference)
        x /= np.linalg.norm(x)
        y = np.cross(pivot, x)
        basis = np.column_stack((x, y))
        projected = directions @ basis
        parallel = np.hypot(projected[:, 0], projected[:, 1]) <= roundoff

        # Parallel and antiparallel momenta cross this boundary together.
        parallel_signs = np.where(directions[parallel] @ pivot >= 0.0, 1.0, -1.0)
        parallel_sum = parallel_signs @ p[parallel]
        if np.all(parallel):
            candidates = parallel_sum[None, :]
        else:
            projected = projected[~parallel]
            angles = np.arctan2(projected[:, 1], projected[:, 0]) + np.pi / 2.0
            boundaries = np.unique(
                np.mod(np.concatenate((angles, angles + np.pi)), 2.0 * np.pi)
            )
            ends = np.concatenate((boundaries[1:], boundaries[:1] + 2.0 * np.pi))
            midpoints = boundaries + (ends - boundaries) / 2.0
            arc_axes = np.cos(midpoints)[:, None] * x + np.sin(midpoints)[:, None] * y
            signs = np.where(p[~parallel] @ arc_axes.T >= 0.0, 1.0, -1.0)
            base_sums = signs.T @ p[~parallel]
            candidates = np.concatenate(
                (base_sums + parallel_sum, base_sums - parallel_sum)
            )

        lengths = np.hypot.reduce(candidates, axis=1)
        axes = candidates[lengths > 0.0] / lengths[lengths > 0.0, None]
        # Score the actual objective, including in nearly degenerate events.
        values = np.sum(np.abs(p @ axes.T), axis=0) / denominator
        index = np.argmax(values)
        if values[index] > best_thrust:
            best_thrust = float(values[index])
            best_axis = axes[index].copy()

    return float(np.clip(best_thrust, 0.0, 1.0)), _canonical_axis(best_axis)


def _iterative_thrust_fallback(
    p: NDArray[np.float64],
    norms: NDArray[np.float64],
    max_iterations: int,
    tolerance: float,
) -> tuple[float, NDArray[np.float64]]:
    """Maximize from leading-particle seeds; a global optimum is not guaranteed."""
    denominator = np.sum(norms)
    order = np.argsort(-norms, kind="stable")[:25]
    seeds = [p[i] / norms[i] for i in order]
    total = np.sum(p, axis=0)
    total_norm = np.hypot.reduce(total)
    if total_norm > 0.0:
        seeds.append(total / total_norm)

    best_thrust = -1.0
    best_axis = seeds[0].copy()
    for seed in seeds:
        axis = seed.copy()
        for _ in range(max_iterations):
            signs = np.where(p @ axis >= 0.0, 1.0, -1.0)
            updated = signs @ p
            length = np.hypot.reduce(updated)
            if length == 0.0:
                break
            updated /= length
            if np.dot(updated, axis) < 0.0:
                updated = -updated
            difference = np.linalg.norm(updated - axis)
            axis = updated
            if difference < tolerance:
                break

        value = float(np.sum(np.abs(p @ axis)) / denominator)
        if value > best_thrust:
            best_thrust, best_axis = value, axis.copy()
    return float(np.clip(best_thrust, 0.0, 1.0)), _canonical_axis(best_axis)


def _integer_option(value: int, name: str, minimum: int) -> int:
    try:
        if isinstance(value, (bool, np.bool_)):
            raise TypeError
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}") from exc
    if result < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return result


def compute_thrust_and_axis(
    momenta: ArrayLike,
    exact_particle_limit: int = 30,
    *,
    max_iterations: int = 100,
    tolerance: float = 1e-12,
) -> tuple[float, NDArray[np.float64] | None]:
    """Return thrust T and its unit axis for momenta with shape ``(N, 3)``.

    T = max_n sum_i |p_i dot n| / sum_i |p_i|, with |n| = 1.

    Zero vectors are ignored. Fewer than two nonzero momenta returns
    ``(float('nan'), None)``, matching mucoll-plotting. Invalid input raises
    ``ValueError``. The calculation uses the supplied frame and does not mutate
    the input. Axis sign is chosen so its largest absolute component is positive;
    tied maxima can have multiple valid axes.

    Up to ``exact_particle_limit`` nonzero momenta, enumerate hemisphere
    candidates. Larger events use an approximate multistart iteration, seeded
    with up to 25 leading momentum directions and the total momentum direction.
    Set the limit to 0 to force iteration, or at least N to force enumeration.
    ``max_iterations`` is a positive integer per seed; ``tolerance`` is a finite
    positive change in axis norm used to stop iteration. All calculations use
    float64 precision, including the exact branch's geometric decisions.
    """
    limit = _integer_option(exact_particle_limit, "exact_particle_limit", 0)
    iterations = _integer_option(max_iterations, "max_iterations", 1)
    if isinstance(tolerance, (bool, np.bool_)) or not isinstance(tolerance, Real):
        raise ValueError("tolerance must be a finite positive real number")
    try:
        tolerance = float(tolerance)
    except (OverflowError, ValueError) as exc:
        raise ValueError("tolerance must be a finite positive real number") from exc
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be a finite positive real number")
    p, norms = _prepare_momenta(momenta)
    if len(p) < 2:
        return float("nan"), None
    if len(p) > limit:
        return _iterative_thrust_fallback(p, norms, iterations, tolerance)
    return _exact_thrust(p, norms)
