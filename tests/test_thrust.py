"""Validate thrust against analytic and independently enumerated optima."""

from itertools import product

import numpy as np
import pytest

from mucoll_event_shapes import compute_thrust_and_axis


def brute_force_thrust(p):
    """All sign sums, independent of the production hemisphere geometry."""
    signs = np.array(list(product((-1.0, 1.0), repeat=len(p) - 1)))
    signs = np.column_stack((np.ones(len(signs)), signs))
    return np.linalg.norm(signs @ p, axis=1).max() / np.linalg.norm(p, axis=1).sum()


def assert_valid_axis(p, value, axis):
    assert isinstance(value, float)
    assert axis.shape == (3,)
    assert np.linalg.norm(axis) == pytest.approx(1.0, abs=2e-14)
    assert axis[np.argmax(np.abs(axis))] > 0.0
    objective = np.abs(p @ axis).sum() / np.linalg.norm(p, axis=1).sum()
    assert value == pytest.approx(objective, abs=2e-14)
    assert 0.5 - 1e-14 <= value <= 1.0


@pytest.mark.parametrize("limit", [0, 30])
def test_back_to_back_and_collinear(limit):
    direction = np.array([1.0, -2.0, 3.0])
    p = np.array([3.0, -2.0, 1.0, -5.0])[:, None] * direction
    value, axis = compute_thrust_and_axis(p, limit)
    assert value == pytest.approx(1.0)
    assert_valid_axis(p, value, axis)


def test_two_nonparallel_particles_do_not_assume_momentum_conservation():
    p = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    value, axis = compute_thrust_and_axis(p)
    assert value == pytest.approx(1.0 / np.sqrt(2.0))
    assert_valid_axis(p, value, axis)


@pytest.mark.parametrize("limit", [0, 30])
def test_planar_hexagon_regression(limit):
    angles = np.arange(6) * np.pi / 3.0
    p = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(6)))
    rotation, _ = np.linalg.qr(np.random.default_rng(19).normal(size=(3, 3)))
    for event in (p, p @ rotation):
        value, axis = compute_thrust_and_axis(event, limit)
        assert value == pytest.approx(2.0 / 3.0, abs=2e-14)
        assert_valid_axis(event, value, axis)


def test_isotropic_axes():
    p = np.vstack((np.eye(3), -np.eye(3)))
    value, axis = compute_thrust_and_axis(p)
    assert value == pytest.approx(1.0 / np.sqrt(3.0))
    assert_valid_axis(p, value, axis)


@pytest.mark.parametrize("n", range(2, 11))
@pytest.mark.parametrize("geometry", ["3d", "planar", "collinear", "mixed", "near_planar"])
def test_exact_matches_exhaustive_sign_enumeration(n, geometry):
    rng = np.random.default_rng(100 + n)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    for _ in range(4):
        p = rng.normal(size=(n, 3))
        if geometry == "planar":
            p[:, 2] = 0.0
        elif geometry == "collinear":
            p[:, 1:] = 0.0
        elif geometry == "mixed":
            p[:-1, 2] = 0.0
        elif geometry == "near_planar":
            p[:, 2] *= 1e-12
        p = p @ rotation
        value, axis = compute_thrust_and_axis(p)
        assert value == pytest.approx(brute_force_thrust(p), abs=3e-14)
        assert_valid_axis(p, value, axis)


def test_duplicate_and_antiparallel_directions():
    p = np.array([[1, 2, 3], [2, 4, 6], [-1, -2, -3], [1, 0, 0],
                  [0, 1, 0], [-2, 0, 0], [0, -2, 0], [0, 0, 1]], dtype=float)
    value, axis = compute_thrust_and_axis(p)
    assert value == pytest.approx(brute_force_thrust(p), abs=2e-14)
    assert_valid_axis(p, value, axis)


@pytest.mark.parametrize("limit", [0, 30])
def test_rotation_permutation_and_scale_invariance(limit):
    rng = np.random.default_rng(137)
    p = rng.normal(size=(12, 3))
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    expected, _ = compute_thrust_and_axis(p, limit)
    for event in (p @ rotation, p[rng.permutation(len(p))], p * 17.0, -p):
        value, axis = compute_thrust_and_axis(event, limit)
        assert value == pytest.approx(expected, abs=2e-14)
        assert_valid_axis(event, value, axis)


def test_collinear_splitting_preserves_exact_thrust():
    p = np.random.default_rng(22).normal(size=(7, 3))
    split = np.vstack((0.2 * p[0], 0.8 * p[0], p[1:]))
    assert compute_thrust_and_axis(split)[0] == pytest.approx(compute_thrust_and_axis(p)[0])


def test_default_high_multiplicity_fallback():
    p = np.random.default_rng(64).normal(size=(80, 3))
    default, axis = compute_thrust_and_axis(p)
    forced, _ = compute_thrust_and_axis(p, 0)
    assert default == forced
    assert_valid_axis(p, default, axis)
    assert compute_thrust_and_axis(p, 0, max_iterations=1, tolerance=1e-8)[0] <= default + 1e-14


@pytest.mark.parametrize("limit", [0, 30])
@pytest.mark.parametrize("counts", [(13, 50, 0), (13, 25, 25)])
def test_iteration_finds_mixed_axes_for_balanced_particle_groups(limit, counts):
    # The 25 leading particles all lie on x, and the total momentum is zero.
    # Pure particle-axis seeds stay trapped on individual coordinate axes.
    magnitudes = np.array([1.0, 0.5, 0.5])
    p = np.concatenate([
        np.tile(sign * magnitude * axis, (count, 1))
        for count, magnitude, axis in zip(counts, magnitudes, np.eye(3))
        for sign in (-1.0, 1.0)
    ])
    total_axis_weights = 2 * np.asarray(counts) * magnitudes
    expected = np.linalg.norm(total_axis_weights) / total_axis_weights.sum()
    rotation, _ = np.linalg.qr(np.random.default_rng(815).normal(size=(3, 3)))
    for event in (p, p @ rotation):
        value, axis = compute_thrust_and_axis(event, limit)
        assert value == pytest.approx(expected, abs=2e-14)
        assert_valid_axis(event, value, axis)


@pytest.mark.parametrize("n", [30, 31])
def test_particle_threshold_counts_only_nonzero_vectors(n):
    p = np.random.default_rng(90 + n).normal(size=(n, 3))
    with_zeros = np.vstack((np.zeros((5, 3)), p, np.zeros((5, 3))))
    assert compute_thrust_and_axis(with_zeros)[0] == pytest.approx(compute_thrust_and_axis(p)[0])


@pytest.mark.parametrize("limit", [0, 30])
def test_iteration_is_bounded_by_exact_optimum(limit):
    p = np.random.default_rng(781).normal(size=(9, 3))
    value, axis = compute_thrust_and_axis(p, limit, max_iterations=1)
    assert value <= brute_force_thrust(p) + 2e-14
    assert_valid_axis(p, value, axis)


@pytest.mark.parametrize("kwargs", [
    {"exact_particle_limit": -1}, {"exact_particle_limit": 3.5},
    {"exact_particle_limit": True}, {"exact_particle_limit": np.nan},
    {"max_iterations": 0}, {"max_iterations": 1.5}, {"max_iterations": False},
    {"tolerance": 0.0}, {"tolerance": -1.0}, {"tolerance": np.nan},
    {"tolerance": np.inf}, {"tolerance": True}, {"tolerance": "1e-12"},
    {"tolerance": 1j}, {"tolerance": 10**1000},
])
def test_invalid_algorithm_controls(kwargs):
    with pytest.raises(ValueError):
        compute_thrust_and_axis([[1, 0, 0], [-1, 0, 0]], **kwargs)


def test_numpy_integer_algorithm_controls():
    value, _ = compute_thrust_and_axis(
        [[1, 0, 0], [-1, 0, 0]], np.int64(0), max_iterations=np.int64(10)
    )
    assert value == 1.0
