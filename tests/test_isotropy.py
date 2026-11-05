"""Analytic transport references, numerical stability, and input contracts."""

import builtins
import subprocess
import sys

import numpy as np
import pytest

from mucoll_event_shapes import compute_spherical_isotropy, make_sphere_reference


@pytest.fixture
def pot():
    return pytest.importorskip("ot", reason="install .[isotropy,test] for transport tests")


@pytest.mark.parametrize("nside", [1, 2, 4, 16])
def test_reference_geometry(nside):
    weights, directions = make_sphere_reference(nside)
    assert weights.shape == (12 * nside**2,)
    assert directions.shape == (len(weights), 3)
    np.testing.assert_allclose(weights, 1.0 / len(weights))
    np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1.0, atol=3e-16)
    np.testing.assert_allclose(weights @ directions, 0.0, atol=5e-16)
    assert len(np.unique(np.round(directions, decimals=14), axis=0)) == len(weights)
    assert len(np.unique(directions[:, 2])) == 4 * nside - 1


def test_nside_one_pixel_centres_and_cache_isolation():
    weights, directions = make_sphere_reference(1)
    # Base HEALPix: four pixels at z=+/-2/3, offset by pi/4 in phi,
    # and four equatorial pixels at phi=0, pi/2, pi, 3pi/2.
    radius = np.sqrt(5.0) / 3.0
    np.testing.assert_allclose(directions[0], [radius / np.sqrt(2), radius / np.sqrt(2), 2/3])
    np.testing.assert_allclose(directions[4:8],
                               [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], atol=3e-16)
    saved = directions.copy()
    directions[:] = 0
    weights[:] = 0
    fresh_weights, fresh_directions = make_sphere_reference(1)
    np.testing.assert_array_equal(fresh_directions, saved)
    np.testing.assert_allclose(fresh_weights, 1/12)


@pytest.mark.parametrize("invalid", [True, False, 0, -1, 3, 6, 1.0, "2", None])
def test_invalid_nside(invalid):
    with pytest.raises(ValueError, match="nside"):
        make_sphere_reference(invalid)


def test_package_import_does_not_load_pot():
    code = "import sys, mucoll_event_shapes; assert 'ot' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_missing_optional_dependency(monkeypatch):
    original_import = builtins.__import__

    def without_pot(name, *args, **kwargs):
        if name == "ot":
            raise ModuleNotFoundError("No module named 'ot'", name="ot")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_pot)
    with pytest.raises(ImportError, match=r"mucoll-event-shapes\[isotropy\]"):
        compute_spherical_isotropy([[1, 0, 0]])
    assert np.isnan(compute_spherical_isotropy(np.empty((0, 3))))


@pytest.mark.parametrize("nside", [1, 2, 4, 8])
def test_reference_against_itself(pot, nside):
    reference = make_sphere_reference(nside)
    assert compute_spherical_isotropy(reference[1], reference=reference) == pytest.approx(0, rel=0, abs=2e-15)


def test_polar_dijet_discretization_and_convergence(pot):
    p = [[0, 0, 50], [0, 0, -50]]
    values = []
    for nside in (1, 2, 4, 8, 16):
        reference = make_sphere_reference(nside)
        # An equal dijet sends each reference pixel to its nearest pole.
        expected = np.sum(reference[0] * 2.0 * (1.0 - np.abs(reference[1][:, 2])))
        value = compute_spherical_isotropy(p, reference=reference)
        assert value == pytest.approx(expected, rel=0, abs=2e-13)
        assert value == pytest.approx(1 + 4 / (3 * len(reference[0])), rel=0, abs=2e-13)
        assert value > 1.0  # preserve the finite-grid excess
        values.append(value)
    assert np.all(np.diff(values) < 0)


def test_rotation_effects_and_joint_rotation_invariance(pot):
    p = np.array([[0., 0., 1.], [0., 0., -1.]])
    coarse = make_sphere_reference(1)
    fine = make_sphere_reference(16)
    axis = np.array([1., 2., 3.]) / np.sqrt(14)
    rotated = np.array([axis, -axis])
    coarse_spread = abs(compute_spherical_isotropy(p, reference=coarse)
                        - compute_spherical_isotropy(rotated, reference=coarse))
    fine_spread = abs(compute_spherical_isotropy(p, reference=fine)
                      - compute_spherical_isotropy(rotated, reference=fine))
    assert coarse_spread > 1e-3
    assert fine_spread < coarse_spread / 10

    rng = np.random.default_rng(56)
    p = rng.normal(size=(8, 3))
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rotated_ref = coarse[0], coarse[1] @ rotation
    assert compute_spherical_isotropy(p @ rotation, reference=rotated_ref) == pytest.approx(
        compute_spherical_isotropy(p, reference=coarse), rel=0, abs=3e-14)


@pytest.mark.parametrize("recoil", [False, True])
def test_permutation_splitting_and_massless_weights(pot, recoil):
    rng = np.random.default_rng(24)
    p = rng.normal(size=(9, 3))
    reference = make_sphere_reference(2)
    kwargs = dict(reference=reference, recoil=recoil)
    expected = compute_spherical_isotropy(p, **kwargs)
    assert compute_spherical_isotropy(p[rng.permutation(len(p))], **kwargs) == pytest.approx(expected)
    split = np.vstack((p[0] * 0.25, p[0] * 0.75, p[1:]))
    assert compute_spherical_isotropy(split, **kwargs) == pytest.approx(expected)
    assert compute_spherical_isotropy(p, energies=np.linalg.norm(p, axis=1), **kwargs) == pytest.approx(expected)
    energies = np.linalg.norm(p, axis=1) + 1.0
    weighted = compute_spherical_isotropy(p, energies=energies, **kwargs)
    order = rng.permutation(len(p))
    assert compute_spherical_isotropy(p[order], energies=energies[order], **kwargs) == pytest.approx(weighted)
    split_energies = np.concatenate(([energies[0] * .25, energies[0] * .75], energies[1:]))
    assert compute_spherical_isotropy(split, energies=split_energies, **kwargs) == pytest.approx(weighted)


@pytest.mark.parametrize("recoil, expected", [
    (False, 0.8396602045429071), (True, 0.5723820433322836),
])
def test_gist_four_vector_regression(pot, recoil, expected):
    # Outputs from Matt LeBlanc's iso.py, revision
    # 85f61c1d8b9759988d5782cc30527e84427a9774, using sphere_reference(nval=1).
    particles = np.array([[5., 1., 2., 3.], [3., -2., 0., 1.], [4., 0., -3., -1.]])
    value = compute_spherical_isotropy(
        particles[:, 1:], energies=particles[:, 0],
        reference=make_sphere_reference(2), recoil=recoil,
    )
    assert value == pytest.approx(expected, rel=0, abs=2e-14)


@pytest.mark.parametrize("recoil", [False, True])
@pytest.mark.parametrize("scale", [1e-300, 1e-200, 1e200, 1e300])
def test_extreme_units_with_explicit_energies(pot, scale, recoil):
    p = np.array([[1., .2, -.5], [0., 2., 0.], [-.1, .3, 3.]])
    energies = np.array([2., 3., 4.])
    kwargs = dict(reference=make_sphere_reference(2), recoil=recoil)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for e in (None, energies):
            scaled_e = None if e is None else e * scale
            assert compute_spherical_isotropy(p * scale, energies=scaled_e, **kwargs) == pytest.approx(
                compute_spherical_isotropy(p, energies=e, **kwargs), rel=0, abs=3e-14)


def test_explicit_weights_recoil_and_zero_particle_masks(pot):
    reference = (np.array([.5, .5]), np.array([[1., 0., 0.], [-1., 0., 0.]]))
    # Only the excess energy at +x must move across the diameter (cost=4).
    p = np.array([[1., 0., 0.], [-1., 0., 0.]])
    assert compute_spherical_isotropy(p, energies=[3, 1], reference=reference) == pytest.approx(1.)
    augmented = np.vstack(([0., 0., 0.], p, [0., 0., 2.]))
    for recoil in (False, True):
        assert compute_spherical_isotropy(augmented, energies=[99, 3, 1, 0],
                                          reference=reference, recoil=recoil) == pytest.approx(1.)
    assert compute_spherical_isotropy([[2, 0, 0]], recoil=True, reference=reference) == pytest.approx(0.)
    # Explicit E=6 plus a recoil with E=2 -> weights 3/4 and 1/4.
    assert compute_spherical_isotropy([[2, 0, 0]], energies=[6], recoil=True,
                                      reference=reference) == pytest.approx(1.)


def test_single_particle_and_unbalanced_events_are_defined(pot):
    assert compute_spherical_isotropy([[1, 0, 0]]) == pytest.approx(2., rel=0, abs=2e-13)
    p = [[2, 0, 0], [-1, 0, 0]]
    assert compute_spherical_isotropy(p, recoil=True) == pytest.approx(
        compute_spherical_isotropy([[1, 0, 0], [-1, 0, 0]]), rel=0, abs=2e-13)


def test_extreme_momentum_ratios_preserve_explicit_energy_directions(pot):
    reference = (np.array([.5, .5]), np.array([[1., 0., 0.], [-1., 0., 0.]]))
    p = [[1e308, 0., 0.], [-1e-308, 0., 0.]]
    assert compute_spherical_isotropy(p, energies=[1, 1], reference=reference) == pytest.approx(0.)
    assert compute_spherical_isotropy(p, reference=reference) == pytest.approx(2.)


def test_inputs_and_reference_are_not_modified(pot):
    original = np.arange(36, dtype=float).reshape(6, 6)
    saved = original.copy()
    p = original[:, ::2]
    p.setflags(write=False)
    energies = np.arange(1., 7.)
    saved_e = energies.copy()
    energies.setflags(write=False)
    reference = make_sphere_reference(2)
    saved_ref = tuple(x.copy() for x in reference)
    for array in reference:
        array.setflags(write=False)
    compute_spherical_isotropy(p, energies=energies, recoil=True, reference=reference)
    np.testing.assert_array_equal(original, saved)
    np.testing.assert_array_equal(energies, saved_e)
    for array, expected in zip(reference, saved_ref):
        np.testing.assert_array_equal(array, expected)


@pytest.mark.parametrize("p, energies", [
    (np.empty((0, 3)), []), (np.zeros((3, 3)), [1, 2, 3]),
    ([[1, 0, 0], [0, 1, 0]], [0, 0]),
])
def test_no_weight_is_undefined(p, energies):
    assert np.isnan(compute_spherical_isotropy(p, energies=energies, recoil=True))


@pytest.mark.parametrize("energies", [
    [1], [1, 2, 3], [[1, 2]], [-1, 2], [np.nan, 1], [np.inf, 1],
    [1j, 2], [True, False], ["1", "2"], np.array([1, 2], dtype=object),
])
def test_invalid_energies(energies):
    with pytest.raises(ValueError, match="energies"):
        compute_spherical_isotropy([[1, 0, 0], [-1, 0, 0]], energies=energies)


@pytest.mark.parametrize("reference", [
    (), ([],), ([], [], []), ([], []), ([1], [[0, 0, 0]]),
    ([1], [[2, 0, 0]]), ([1], [[np.inf, 0, 0]]), ([1], [[1, 0]]),
    ([[1]], [[1, 0, 0]]), ([.5], [[1, 0, 0]]),
    ([-.5, 1.5], [[1, 0, 0], [-1, 0, 0]]),
    ([np.nan], [[1, 0, 0]]), ([True], [[1, 0, 0]]),
    ([1], [[1j, 0, 0]]), (["1"], [[1, 0, 0]]),
])
def test_invalid_references(reference):
    with pytest.raises(ValueError, match="reference"):
        compute_spherical_isotropy([[1, 0, 0]], reference=reference)


@pytest.mark.parametrize("option", [0, -1, True, 1.2, "100", None])
def test_invalid_iteration_limit(option):
    with pytest.raises(ValueError, match="max_iterations"):
        compute_spherical_isotropy([[1, 0, 0]], max_iterations=option)


@pytest.mark.parametrize("option", [0, 1, "yes", None])
def test_invalid_recoil(option):
    with pytest.raises(ValueError, match="recoil"):
        compute_spherical_isotropy([[1, 0, 0]], recoil=option)


def test_custom_reference_with_zero_weights_and_integer_inputs(pot):
    reference = ([1, 0], [[1, 0, 0], [-1, 0, 0]])
    assert compute_spherical_isotropy([[-1, 0, 0]], energies=[1], reference=reference) == 4.


def test_iteration_limit_raises_instead_of_returning_partial_result(pot):
    p = np.random.default_rng(3).normal(size=(15, 3))
    with pytest.warns(UserWarning, match="numItermax"), pytest.raises(RuntimeError, match="solver failed"):
        compute_spherical_isotropy(p, reference=make_sphere_reference(4), max_iterations=1)


@pytest.mark.parametrize("value, code, warning", [
    (float("nan"), 1, None), (0., 0, "infeasible"), (0., 3, "iteration limit"),
])
def test_solver_failure_status(pot, monkeypatch, value, code, warning):
    def failed_solver(*args, **kwargs):
        return value, {"result_code": code, "warning": warning}

    monkeypatch.setattr(pot, "emd2", failed_solver)
    with pytest.raises(RuntimeError, match="solver failed"):
        compute_spherical_isotropy([[1, 0, 0]])
