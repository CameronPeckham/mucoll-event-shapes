"""Gist compatibility and analytic checks for spherical event isotropy."""

import builtins
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from mucoll_event_shapes import add_recoil, event_isotropy, healpix_directions, sphere_reference


@pytest.fixture
def pot():
    return pytest.importorskip("ot", reason="install .[isotropy,test] for transport tests")


@pytest.fixture(scope="module")
def gist_reference():
    # Captured directly from iso.py at the revision recorded in this fixture.
    filename = Path(__file__).parent / "data" / "isotropy_gist_reference.json"
    return json.loads(filename.read_text())


@pytest.mark.parametrize("nside", [1, 2, 3, 4, 16])
def test_reference_geometry(nside):
    directions = healpix_directions(nside)
    assert directions.shape == (12 * nside**2, 3)
    np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1.0, rtol=0, atol=3e-16)
    np.testing.assert_allclose(directions.mean(axis=0), 0.0, rtol=0, atol=5e-16)
    assert len(np.unique(np.round(directions, decimals=14), axis=0)) == len(directions)


def test_pixel_order_matches_gist(gist_reference):
    # Preserve the gist's pixel ordering at polar cap and equatorial boundaries.
    for sample in gist_reference["pixel_samples"]:
        actual = healpix_directions(sample["nside"])[sample["indices"]]
        np.testing.assert_allclose(actual, sample["directions"], rtol=0, atol=2e-15)


@pytest.mark.parametrize("nval", [0, 1, 2, 4])
def test_sphere_reference_resolution(nval):
    weights, directions = sphere_reference(nval)
    assert weights.shape == (12 * (2**nval)**2,)
    np.testing.assert_array_equal(directions, healpix_directions(2**nval))
    np.testing.assert_array_equal(weights, np.full(len(directions), 1.0 / len(directions)))
    assert weights.sum() == pytest.approx(1.0)


def test_reference_arrays_are_independent():
    weights, directions = sphere_reference(nval=0)
    weights[:] = 0
    directions[:] = 0
    new_weights, new_directions = sphere_reference(nval=0)
    assert np.all(new_weights > 0)
    np.testing.assert_allclose(np.linalg.norm(new_directions, axis=1), 1.0)


def test_add_recoil_balances_momentum_without_modifying_input():
    particles = np.array([[5., 1., 2., 3.], [3., -2., 0., 1.]])
    saved = particles.copy()
    result = add_recoil(particles)
    np.testing.assert_array_equal(particles, saved)
    np.testing.assert_array_equal(result[:-1], particles)
    np.testing.assert_array_equal(result[-1, 1:], [1., -2., -4.])
    assert result[-1, 0] == pytest.approx(np.sqrt(21.))
    np.testing.assert_array_equal(result[:, 1:].sum(axis=0), np.zeros(3))


def test_add_recoil_returns_balanced_input_unchanged():
    particles = np.array([[2., 1., 0., 0.], [2., -1., 0., 0.]])
    assert add_recoil(particles) is particles


@pytest.mark.parametrize("recoil", [False, True])
def test_event_outputs_match_gist(pot, gist_reference, recoil):
    for example in gist_reference["events"]:
        reference = sphere_reference(example["nval"])
        expected = example["with_recoil" if recoil else "without_recoil"]
        actual = event_isotropy(example["particles"], reference, recoil)
        assert actual == pytest.approx(expected, rel=0, abs=2e-14), example["name"]


def test_default_reference_and_recoil_match_gist(pot):
    particles = np.array([[1., 1., 0., 0.]])
    expected = event_isotropy(particles, sphere_reference(nval=4), recoil=True)
    assert event_isotropy(particles) == expected
    assert event_isotropy(particles, recoil=False) == pytest.approx(2., rel=0, abs=2e-13)
    assert expected < 1.01


@pytest.mark.parametrize("nval", [0, 1, 2])
def test_reference_against_itself(pot, nval):
    reference = sphere_reference(nval)
    particles = np.column_stack((np.ones(len(reference[0])), reference[1]))
    assert event_isotropy(particles, reference, recoil=False) == pytest.approx(0., rel=0, abs=2e-15)


def test_polar_dijet_discretization_and_convergence(pot):
    particles = np.array([[50., 0., 0., 50.], [50., 0., 0., -50.]])
    values = []
    for nval in (0, 1, 2, 3, 4):
        reference = sphere_reference(nval)
        value = event_isotropy(particles, reference)
        # An equal dijet sends each reference pixel to its nearest pole.
        expected = np.sum(reference[0] * 2.0 * (1.0 - np.abs(reference[1][:, 2])))
        assert value == pytest.approx(expected, rel=0, abs=2e-13)
        assert value == pytest.approx(1 + 4 / (3 * len(reference[0])), rel=0, abs=2e-13)
        assert value > 1.0  # preserve the finite-grid excess
        values.append(value)
    assert np.all(np.diff(values) < 0)


@pytest.mark.parametrize("recoil", [False, True])
def test_permutation_scale_and_collinear_splitting(pot, recoil):
    particles = np.array([[5., 1., 2., 3.], [3., -2., 0., 1.], [4., 0., -3., -1.]])
    reference = sphere_reference(nval=1)
    expected = event_isotropy(particles, reference, recoil)
    split = np.vstack((particles[0] * .25, particles[0] * .75, particles[1:]))
    for event in (particles[::-1], particles * 17., split):
        assert event_isotropy(event, reference, recoil) == pytest.approx(expected, rel=0, abs=3e-14)


def test_energy_weights_are_not_replaced_with_momentum_magnitudes(pot):
    particles = np.array([[3., 1., 0., 0.], [1., -1., 0., 0.]])
    reference = (np.array([.5, .5]), np.array([[1., 0., 0.], [-1., 0., 0.]]))
    # The excess 1/4 of the weight at +x crosses the diameter at a cost of 4.
    assert event_isotropy(particles, reference, recoil=False) == pytest.approx(1.)


def test_zero_momentum_is_dropped_but_zero_energy_participates_in_recoil(pot):
    particles = np.array([[1., 1., 0., 0.], [0., 0., 1., 0.]])
    reference = sphere_reference(nval=1)
    with_stationary = np.vstack(([99., 0., 0., 0.], particles))
    assert event_isotropy(with_stationary, reference) == event_isotropy(particles, reference)
    assert event_isotropy(particles, reference) != pytest.approx(event_isotropy(particles[:1], reference))


def test_inputs_and_reference_are_not_modified(pot):
    original = np.arange(48., dtype=float).reshape(6, 8)
    saved = original.copy()
    particles = original[:, ::2]
    particles.setflags(write=False)
    reference = sphere_reference(nval=1)
    saved_ref = tuple(x.copy() for x in reference)
    for array in reference:
        array.setflags(write=False)
    event_isotropy(particles, reference)
    np.testing.assert_array_equal(original, saved)
    for array, expected in zip(reference, saved_ref):
        np.testing.assert_array_equal(array, expected)


def test_iteration_limit_uses_pot_warning_and_return_value(pot):
    p = np.random.default_rng(3).normal(size=(15, 3))
    particles = np.column_stack((np.linalg.norm(p, axis=1), p))
    with pytest.warns(UserWarning, match="numItermax"):
        value = event_isotropy(particles, sphere_reference(nval=2), max_iter=1)
    assert np.isfinite(value)


def test_package_import_does_not_load_pot():
    code = "import sys, mucoll_event_shapes; assert 'ot' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_optional_dependency_only_needed_for_transport(monkeypatch):
    original_import = builtins.__import__

    def without_pot(name, *args, **kwargs):
        if name == "ot":
            raise ModuleNotFoundError("No module named 'ot'", name="ot")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_pot)
    reference = sphere_reference(nval=0)
    particles = add_recoil(np.array([[1., 1., 0., 0.]]))
    with pytest.raises(ModuleNotFoundError, match="ot"):
        event_isotropy(particles, reference)
