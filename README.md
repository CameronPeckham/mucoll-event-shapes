# mucoll-event-shapes

NumPy calculations of thrust, linearized sphericity, linearized aplanarity,
C-parameter, and D-parameter for a single event. Input is an `(N, 3)` array
with columns `px, py, pz`. The tensor definitions and iterative thrust method
follow [mucoll-plotting](https://github.com/CameronPeckham/mucoll-plotting/tree/6ace7564af57b2240425806223179dce1b6c497f/plotting/observables);
the exact thrust enumeration corrects its handling of planar events.

## Installation

Requires Python 3.9 or later. The development environment is pinned to
Python **3.9.21** in `.python-version`. NumPy is the only runtime dependency.
From the repository root:

```sh
python -m pip install .
```

For development and tests:

```sh
python3.9 -m venv .venv  # use Python 3.9.21 to match .python-version
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest
```

## Usage

```python
import numpy as np
from mucoll_event_shapes import (
    compute_thrust_and_axis,
    compute_tensor_event_shapes,
    compute_linearized_sphericity_tensor_xyz,
    compute_sphericity_eigenvalues_xyz,
)

momenta = np.array([[100.0, 0.0, 0.0], [-100.0, 0.0, 0.0]])

thrust, axis = compute_thrust_and_axis(momenta)
# thrust = 1.0; axis = [1.0, 0.0, 0.0]
one_minus_thrust = 1.0 - thrust

shapes = compute_tensor_event_shapes(momenta)
# {"sphericity": 0.0, "aplanarity": 0.0,
#  "c_parameter": 0.0, "d_parameter": 0.0}

tensor = compute_linearized_sphericity_tensor_xyz(momenta)  # shape (3, 3)
eigenvalues = compute_sphericity_eigenvalues_xyz(momenta)   # descending
```

`compute_tensor_event_shapes` computes all four observables with one
eigendecomposition. Call the lower-level tensor and eigenvalue functions only
if you also need those outputs. All public functions are also available from
their `thrust` or `sphericity` modules.

## Definitions

The three-dimensional thrust is

\[
T = \max_{\|\mathbf n\|=1}
    \frac{\sum_i |\mathbf p_i\cdot\mathbf n|}{\sum_i |\mathbf p_i|}.
\]

The normalized **linearized** momentum tensor is

\[
\Theta^{ab} = \frac{\sum_i p_i^a p_i^b / |\mathbf p_i|}
                   {\sum_i |\mathbf p_i|}.
\]

Its ordered eigenvalues satisfy
\(\lambda_1 \geq \lambda_2 \geq \lambda_3 \geq 0\) and
\(\lambda_1+\lambda_2+\lambda_3=1\). The observables are:

| Output | Definition | Range |
| --- | --- | --- |
| `sphericity` | \(\frac32(\lambda_2+\lambda_3)\) | [0, 1] |
| `aplanarity` | \(\frac32\lambda_3\) | [0, 1/2] |
| `c_parameter` | \(3(\lambda_1\lambda_2+\lambda_1\lambda_3+\lambda_2\lambda_3)\) | [0, 1] |
| `d_parameter` | \(27\lambda_1\lambda_2\lambda_3\) | [0, 1] |

Sphericity and aplanarity here are **linearized**, matching mucoll-plotting.
Conventional quadratic sphericity and aplanarity instead use
\(S^{ab}=\sum_i p_i^a p_i^b/\sum_i|\mathbf p_i|^2\), and are not implemented.
C and D use the linearized tensor, as in Rivet's
[ParisiTensor](https://heprivet.gitlab.io/doxy/4.1.3/classRivet_1_1ParisiTensor.html).

## Thrust methods and accuracy

By default, events with at most **30 nonzero momenta** use hemisphere candidate
enumeration. For each particle, the algorithm sweeps the boundary circle
perpendicular to its momentum and tests the adjacent hemisphere assignments.
It handles collinear, coplanar, and general 3D configurations. It takes
O(N³) time and O(N²) temporary memory; it does not enumerate all 2ᴺ signs.
"Exact" means exhaustive geometric candidate coverage in real arithmetic;
the implementation uses float64, with a small roundoff tolerance for parallel
directions. Nearly degenerate configurations remain subject to floating-point
precision.

Larger events use repeated signed-momentum-sum updates, retaining the plotting
implementation's seeds from up to 25 leading momentum directions and the total
momentum. Additional seeds from the linearized tensor's principal axes and
mixed directions cover geometries where all leading particles are collinear
and the total momentum vanishes. The best result is returned. This method does
**not** guarantee the global maximum, and capped iterations may stop before
convergence. Equal-magnitude seed selection can depend on particle order.
Controls are:

```python
thrust, axis = compute_thrust_and_axis(
    momenta,
    exact_particle_limit=30,
    max_iterations=100,  # maximum updates per seed
    tolerance=1e-12,     # stop when the unit axis changes by less than this
)

# Force iteration, or force enumeration for this event:
approximate, _ = compute_thrust_and_axis(momenta, exact_particle_limit=0)
exact, _ = compute_thrust_and_axis(momenta, exact_particle_limit=len(momenta))
```

Force enumeration when a global maximum is required. The approximate branch
can settle on a local maximum even with the additional seeds. Switching methods
at the particle-count threshold can also make the numerical result change when
an arbitrarily soft particle is added. These are properties of the optimization
approximation, rather than the thrust observable.

Both axis signs describe the same thrust. The returned sign makes its largest
absolute component positive. Symmetric events can have several maximizing
axes, so comparisons should generally compare thrust values and the objective
evaluated at the returned axis.

## Input and undefined events

- Inputs must have shape `(N, 3)` and finite, real integer or floating-point
  components. Nested numeric lists are also accepted. Strings, booleans,
  complex arrays, and object arrays are rejected with `ValueError`.
- All components must use consistent units. The code calculates in the supplied
  frame; it does not boost, impose momentum conservation, or select particles.
- Zero vectors are ignored, and inputs are never modified. Float64 arithmetic
  and internal common rescaling make the results independent of overall units
  while avoiding overflow or underflow from the overall momentum scale.
  Contributions below representable precision can disappear when momentum
  magnitudes differ extremely, but the original nonzero count still determines
  whether thrust is defined and which method is used.
- Use `np.empty((0, 3))` for an empty event. An empty or all-zero event gives
  `(nan, None)` for thrust and `None` from each tensor function.
- One nonzero momentum also gives `(nan, None)` for thrust, preserving the
  plotting interface. Its tensor is defined, with eigenvalues `(1, 0, 0)` and
  zero tensor observables up to roundoff.
- Tiny negative tensor eigenvalues from roundoff are clipped to zero, and
  eigenvalues are renormalized to sum to one.

## Validation and provenance

Tests include analytic back-to-back, planar, and isotropic configurations;
exhaustive sign-enumeration references for small events; independent particle
pair/triple-product references for C and D; rotation, permutation, and scale
invariance; collinear splitting; invalid inputs; and both thrust branches.
Regressions cover finite nonzero particles lost to rescaling underflow, and
balanced multiaxis events that defeat the original iterative seeds. The planar
hexagon regression returns `T = 2/3`, correcting the approximately `0.57735`
value from mucoll-plotting's earlier candidate routine.

The upstream source attributes thrust to Rivet 1.1.3 (Andy Buckley, with earlier
Herwig++/HERWIG ancestry), and linearized tensor construction to the Rivet
[ATLAS_2020_I1808726 analysis](https://heprivet.org/analyses/ATLAS_2020_I1808726/)
by Javier Llorente and Deepak Kar. See [NOTICE](NOTICE) for attribution and the
changes made here. Distributed under [GPL-3.0-or-later](LICENSE).
