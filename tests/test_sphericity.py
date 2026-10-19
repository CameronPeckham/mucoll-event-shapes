"""Analytic references and invariances for linearized tensor observables."""

from itertools import combinations

import numpy as np
import pytest

from mucoll_event_shapes import (
    compute_linearized_sphericity_tensor_xyz,
    compute_sphericity_eigenvalues_xyz,
    compute_tensor_event_shapes,
)


def test_back_to_back():
    p = np.array([[5.0, 0.0, 0.0], [-2.0, 0.0, 0.0]])
    np.testing.assert_allclose(compute_linearized_sphericity_tensor_xyz(p), np.diag([1, 0, 0]))
    np.testing.assert_allclose(compute_sphericity_eigenvalues_xyz(p), [1, 0, 0])
    assert compute_tensor_event_shapes(p) == {
        "sphericity": 0.0, "aplanarity": 0.0, "c_parameter": 0.0, "d_parameter": 0.0
    }


def test_isotropic_axes():
    p = np.vstack((np.eye(3), -np.eye(3)))
    np.testing.assert_allclose(compute_linearized_sphericity_tensor_xyz(p), np.eye(3) / 3.0)
    assert compute_tensor_event_shapes(p) == pytest.approx({
        "sphericity": 1.0, "aplanarity": 0.5, "c_parameter": 1.0, "d_parameter": 1.0
    })


def test_planar_axes():
    p = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]])
    np.testing.assert_allclose(compute_sphericity_eigenvalues_xyz(p), [0.5, 0.5, 0])
    assert compute_tensor_event_shapes(p) == pytest.approx({
        "sphericity": 0.75, "aplanarity": 0.0, "c_parameter": 0.75, "d_parameter": 0.0
    })


def test_unequal_momenta_use_linearized_weights():
    p = np.diag([3.0, 2.0, 1.0])
    np.testing.assert_allclose(compute_sphericity_eigenvalues_xyz(p), [1 / 2, 1 / 3, 1 / 6])
    assert compute_tensor_event_shapes(p) == pytest.approx({
        "sphericity": 0.75, "aplanarity": 0.25,
        "c_parameter": 11 / 12, "d_parameter": 0.75,
    })


def test_direct_outer_product_reference():
    p = np.random.default_rng(17).normal(size=(45, 3))
    norms = np.linalg.norm(p, axis=1)
    reference = sum(np.outer(vec, vec) / norm for vec, norm in zip(p, norms)) / norms.sum()
    np.testing.assert_allclose(compute_linearized_sphericity_tensor_xyz(p), reference, atol=2e-15)


def test_tensor_rotation_and_scalar_invariances():
    rng = np.random.default_rng(96)
    p = rng.normal(size=(25, 3))
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    tensor = compute_linearized_sphericity_tensor_xyz(p)
    rotated = compute_linearized_sphericity_tensor_xyz(p @ rotation)
    np.testing.assert_allclose(rotated, rotation.T @ tensor @ rotation, atol=2e-15)
    expected = compute_tensor_event_shapes(p)
    for event in (p @ rotation, p[rng.permutation(len(p))], p * 17, -p):
        assert compute_tensor_event_shapes(event) == pytest.approx(expected, abs=2e-14)


def test_collinear_splitting_preserves_linearized_observables():
    p = np.random.default_rng(4).normal(size=(8, 3))
    split = np.vstack((0.25 * p[0], 0.75 * p[0], p[1:]))
    np.testing.assert_allclose(
        compute_linearized_sphericity_tensor_xyz(split),
        compute_linearized_sphericity_tensor_xyz(p), atol=2e-15,
    )
    assert compute_tensor_event_shapes(split) == pytest.approx(compute_tensor_event_shapes(p))


def test_eigenvalues_and_observable_bounds():
    rng = np.random.default_rng(80)
    for n in (1, 2, 3, 10, 200):
        p = rng.normal(size=(n, 3))
        tensor = compute_linearized_sphericity_tensor_xyz(p)
        np.testing.assert_allclose(tensor, tensor.T, atol=0)
        assert np.trace(tensor) == pytest.approx(1.0, abs=2e-15)
        eigenvalues = compute_sphericity_eigenvalues_xyz(p)
        assert np.all(np.diff(eigenvalues) <= 0)
        assert np.all(eigenvalues >= 0)
        assert eigenvalues.sum() == pytest.approx(1.0, abs=2e-15)
        shapes = compute_tensor_event_shapes(p)
        for key, upper in (("sphericity", 1), ("aplanarity", 0.5),
                           ("c_parameter", 1), ("d_parameter", 1)):
            assert isinstance(shapes[key], float)
            assert 0.0 <= shapes[key] <= upper + 2e-15


def test_single_nonzero_momentum():
    p = [[1.0, 2.0, 3.0]]
    np.testing.assert_allclose(compute_sphericity_eigenvalues_xyz(p), [1, 0, 0], atol=2e-15)
    assert compute_tensor_event_shapes(p) == pytest.approx({
        "sphericity": 0.0, "aplanarity": 0.0, "c_parameter": 0.0, "d_parameter": 0.0
    }, abs=2e-15)


@pytest.mark.parametrize("n", [3, 5, 9, 17])
@pytest.mark.parametrize("geometry", ["3d", "planar", "weighted"])
def test_c_and_d_against_independent_particle_invariants(n, geometry):
    # The pair/triple sums avoid forming a tensor or using its eigenvalues.
    rng = np.random.default_rng(270 + n)
    p = rng.normal(size=(n, 3))
    if geometry == "planar":
        p[:, 2] = 0.0
    elif geometry == "weighted":
        p *= np.exp(rng.uniform(-20, 20, size=(n, 1)))
    norms = np.linalg.norm(p, axis=1)
    directions = p / norms[:, None]
    weights = norms / norms.sum()

    c_reference = 3.0 * sum(
        weights[i] * weights[j]
        * np.linalg.norm(np.cross(directions[i], directions[j])) ** 2
        for i, j in combinations(range(n), 2)
    )
    d_reference = 27.0 * sum(
        weights[i] * weights[j] * weights[k]
        * np.dot(directions[i], np.cross(directions[j], directions[k])) ** 2
        for i, j, k in combinations(range(n), 3)
    )
    shapes = compute_tensor_event_shapes(p)
    assert shapes["c_parameter"] == pytest.approx(c_reference, abs=2e-15)
    assert shapes["d_parameter"] == pytest.approx(d_reference, abs=2e-15)
