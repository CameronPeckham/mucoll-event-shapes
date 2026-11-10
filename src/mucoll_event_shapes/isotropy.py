"""
Spherical event isotropy (Cesarotti & Thaler, arXiv:2004.06125).

    I_sph = EMD(event, uniform sphere),   iota = 1 - I_sph

  - event weights:  w_i = E_i / sum(E)
  - reference:      N_ref HEALPix pixel centres, each with weight 1/N_ref
  - ground metric:  d_ij = 2 (1 - cos theta_ij)

With this normalisation I_sph is between 0 (isotropic) and 1 (back-to-back
pencil-like event), but ONLY if the event has zero net momentum. Detector
acceptance, missing neutrinos, ISR/beamstrahlung, etc. all break that, so by
default a massless "recoil" pseudo-particle carrying -sum(p) is appended.

Requires: numpy, POT  (pip install pot)

Source: Matt LeBlanc's iso.py gist, revision
85f61c1d8b9759988d5782cc30527e84427a9774. See NOTICE.
POT is imported inside event_isotropy to keep it optional for the package.
"""

import numpy as np

__all__ = ["healpix_directions", "sphere_reference", "add_recoil", "event_isotropy"]


def healpix_directions(nside):
    """Unit vectors at the centres of the 12*nside^2 HEALPix pixels (RING scheme).

    Same as healpy.pix2vec(nside, range(12*nside**2)), without needing healpy.
    """
    npix = 12 * nside**2
    ncap = 2 * nside * (nside - 1)
    vecs = np.empty((npix, 3))
    for p in range(npix):
        if p < ncap:  # north polar cap
            ph = (p + 1) / 2
            i = int(np.floor(np.sqrt(ph - np.sqrt(np.floor(ph))))) + 1
            j = p + 1 - 2 * i * (i - 1)
            z = 1.0 - i**2 / (3.0 * nside**2)
            phi = np.pi / (2 * i) * (j - 0.5)
        elif p < npix - ncap:  # equatorial belt
            pp = p - ncap
            i = pp // (4 * nside) + nside
            j = pp % (4 * nside) + 1
            s = (i - nside + 1) % 2
            z = 4.0 / 3.0 - 2.0 * i / (3.0 * nside)
            phi = np.pi / (2 * nside) * (j - s / 2.0)
        else:  # south polar cap
            pp = npix - p
            ph = pp / 2
            i = int(np.floor(np.sqrt(ph - np.sqrt(np.floor(ph))))) + 1
            j = 4 * i + 1 - (pp - 2 * i * (i - 1))
            z = -1.0 + i**2 / (3.0 * nside**2)
            phi = np.pi / (2 * i) * (j - 0.5)
        sth = np.sqrt(1.0 - z * z)
        vecs[p] = (sth * np.cos(phi), sth * np.sin(phi), z)
    return vecs


def sphere_reference(nval=4):
    """Uniform reference: 12 * (2**nval)**2 points (nval=4 -> 3072), equal weights."""
    dirs = healpix_directions(2**nval)
    weights = np.full(len(dirs), 1.0 / len(dirs))
    return weights, dirs


def add_recoil(particles):
    """Append a massless particle carrying -sum(p), so the event has zero net momentum."""
    p_sum = particles[:, 1:4].sum(axis=0)
    mag = np.linalg.norm(p_sum)
    if mag == 0:
        return particles
    return np.vstack([particles, [mag, *(-p_sum)]])


def event_isotropy(particles, reference=None, recoil=True, max_iter=1_000_000):
    """Spherical event isotropy I_sph of one event.

    particles : (N, 4) array of [E, px, py, pz] in the frame you want to measure in
                (the collision centre-of-mass frame).
    reference : output of sphere_reference(); build it ONCE and reuse it.
    recoil    : append the -sum(p) pseudo-particle (recommended unless sum(p) = 0).

    Returns I_sph. The observable usually plotted is iota = 1 - I_sph.
    """
    if reference is None:
        reference = sphere_reference()
    ref_w, ref_dirs = reference

    particles = np.asarray(particles, dtype=float)
    particles = particles[np.linalg.norm(particles[:, 1:4], axis=1) > 0]  # drop |p| = 0
    if recoil:
        particles = add_recoil(particles)

    w = particles[:, 0] / particles[:, 0].sum()
    dirs = particles[:, 1:4] / np.linalg.norm(particles[:, 1:4], axis=1, keepdims=True)

    cos_theta = np.clip(dirs @ ref_dirs.T, -1.0, 1.0)
    cost = 2.0 * (1.0 - cos_theta)  # (N_particles, N_ref)

    import ot

    return ot.emd2(w, ref_w, cost, numItermax=max_iter)
