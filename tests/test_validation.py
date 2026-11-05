"""Exercise the shared public input contract, including extreme unit scales."""

import numpy as np
import pytest

from mucoll_event_shapes import (
    compute_thrust_and_axis,
    compute_linearized_sphericity_tensor_xyz,
    compute_sphericity_eigenvalues_xyz,
    compute_tensor_event_shapes,
    compute_spherical_isotropy,
)

FUNCTIONS = [compute_thrust_and_axis, compute_linearized_sphericity_tensor_xyz,
             compute_sphericity_eigenvalues_xyz, compute_tensor_event_shapes,
             compute_spherical_isotropy]


@pytest.mark.parametrize("function", FUNCTIONS)
@pytest.mark.parametrize("invalid", [
    [], [1, 2, 3], np.zeros((3, 2)), np.zeros((2, 3, 1)), 1.0, None,
    [[1, 2], [3, 4, 5]], [[1, 2, np.nan]], [[1, np.inf, 0]],
    [[-np.inf, 0, 0]], [[1 + 0j, 0, 0]], [[True, False, False]],
    [["1", "2", "3"]], np.array([[1, 2, 3]], dtype=object),
])
def test_invalid_input(function, invalid):
    with pytest.raises(ValueError):
        function(invalid)


@pytest.mark.parametrize("p", [np.empty((0, 3)), np.zeros((4, 3))])
def test_undefined_events(p):
    value, axis = compute_thrust_and_axis(p)
    assert np.isnan(value)
    assert axis is None
    assert compute_linearized_sphericity_tensor_xyz(p) is None
    assert compute_sphericity_eigenvalues_xyz(p) is None
    assert compute_tensor_event_shapes(p) is None


def test_one_nonzero_momentum_has_undefined_thrust():
    value, axis = compute_thrust_and_axis([[0, 0, 0], [1, 2, 3]])
    assert np.isnan(value)
    assert axis is None


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float32, np.float64])
def test_numeric_dtypes_and_lists(dtype):
    p = np.diag([3, 2, 1]).astype(dtype)
    assert compute_tensor_event_shapes(p) == pytest.approx(compute_tensor_event_shapes(p.tolist()))
    assert compute_thrust_and_axis(p)[0] == pytest.approx(compute_thrust_and_axis(p.tolist())[0])


@pytest.mark.parametrize("function", FUNCTIONS)
def test_read_only_noncontiguous_input_is_not_modified(function):
    if function is compute_spherical_isotropy:
        pytest.importorskip("ot")
    original = np.arange(36, dtype=float).reshape(6, 6)
    saved = original.copy()
    p = original[:, ::2]
    p.setflags(write=False)
    function(p)
    np.testing.assert_array_equal(original, saved)


def test_zero_vectors_do_not_change_results():
    p = np.random.default_rng(47).normal(size=(8, 3))
    with_zeros = np.vstack((np.zeros((3, 3)), p, np.zeros((3, 3))))
    assert compute_thrust_and_axis(with_zeros)[0] == pytest.approx(compute_thrust_and_axis(p)[0])
    assert compute_tensor_event_shapes(with_zeros) == pytest.approx(compute_tensor_event_shapes(p))


@pytest.mark.parametrize("scale", [1e-300, 1e-200, 1e200, 1e300])
@pytest.mark.parametrize("limit", [0, 30])
def test_extreme_unit_scales(scale, limit):
    p = np.array([[1.0, 0.2, -0.5], [0.0, 2.0, 0.0], [-0.1, 0.3, 3.0]])
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        value, axis = compute_thrust_and_axis(p * scale, limit)
        shapes = compute_tensor_event_shapes(p * scale)
    assert np.isfinite(axis).all()
    assert value == pytest.approx(compute_thrust_and_axis(p, limit)[0], abs=2e-14)
    assert shapes == pytest.approx(compute_tensor_event_shapes(p), abs=2e-14)


@pytest.mark.parametrize("limit", [0, 30])
@pytest.mark.parametrize("large, small", [(1e308, 1e-308), (4.0, np.nextafter(0.0, 1.0))])
def test_underflow_does_not_make_two_nonzero_momenta_undefined(limit, large, small):
    # The second row disappears after common rescaling. Its contribution is
    # below float64 precision, but it is still a nonzero input particle.
    p = np.array([[large, 0.0, 0.0], [0.0, small, 0.0], [0.0, 0.0, 0.0]])
    saved = p.copy()
    value, axis = compute_thrust_and_axis(p, exact_particle_limit=limit)
    assert value == 1.0
    np.testing.assert_array_equal(axis, [1.0, 0.0, 0.0])
    assert compute_tensor_event_shapes(p) == {
        "sphericity": 0.0, "aplanarity": 0.0, "c_parameter": 0.0, "d_parameter": 0.0
    }
    np.testing.assert_array_equal(p, saved)
