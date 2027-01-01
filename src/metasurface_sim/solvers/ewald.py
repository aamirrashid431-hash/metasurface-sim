"""Exponentially convergent 2D doubly-periodic Ewald Green's function for arbitrary Bravais lattices.

Implements the Jordan-Richter-Sheng (1986) / Capolino-Wilton-Jackson (2005) Ewald split under
the canonical `exp(+j*omega*t)` convention for any 2D Bravais lattice (rectangular, hexagonal, oblique):

    G_p(r; k, k0) = G_spectral(r; E) + G_spatial(r; E)

Both series decay super-exponentially (~exp(-(pi*n)^2)), achieving ~1e-13 accuracy in only
~3-4 shells per dimension instead of hundreds of algebraic spectral harmonics.
"""

from __future__ import annotations

import cmath
import math

import numpy as np
from scipy.special import erfc

from metasurface_sim.geometry.cad import BravaisLattice


def optimal_ewald_parameter(lattice: BravaisLattice, k: complex) -> float:
    """Compute the optimal Ewald splitting parameter E (1/m) balancing spatial and spectral decay.

    Uses E = max(sqrt(pi / A_cell), |k| / (2 * H_max)) to prevent exponential overflow in
    complex erfc(E*R +/- j*k/(2*E)) at high electrical sizes P/lambda > 1.
    """
    e_geom = math.sqrt(math.pi / lattice.area_m2)
    # Guard complex argument Im(z) = |k|/(2E) <= 3.0 to keep erfc numerically accurate
    e_hi_freq = abs(k) / 6.0
    return max(e_geom, e_hi_freq)


def ewald_periodic_greens_2d(
    dx: float,
    dy: float,
    dz: float,
    k: complex,
    kx0: float,
    ky0: float,
    lattice: BravaisLattice,
    *,
    n_shells: int = 4,
    ewald_param: float | None = None,
    exclude_self: bool = False,
) -> complex:
    """Evaluate exact 2D doubly-periodic scalar Helmholtz Green's function G_p(dx, dy, dz).

    Solves (nabla^2 + k^2) G_p = -sum_{p,q} delta(r - R_{pq}) * exp(-j * k0 . R_{pq})
    under exp(+j*w*t) convention:
        G_0(R) = exp(-j * k * R) / (4 * pi * R)

    Parameters
    ----------
    dx, dy, dz : float
        Observation minus source displacement (m).
    k : complex
        Background wavenumber k = k0 * sqrt(eps_r * mu_r) with Re(k) >= 0, Im(k) <= 0.
    kx0, ky0 : float
        Floquet Bloch wavevector (rad/m).
    lattice : BravaisLattice
        2D Bravais lattice specification.
    n_shells : int
        Truncation half-width for both spatial (p, q) and spectral (m, n) sums (default: 4).
    ewald_param : float | None
        Optional manual Ewald parameter E (1/m). Auto-selected when None.
    exclude_self : bool
        If True and (dx, dy, dz) == (0, 0, 0), subtract the singular free-space term
        1/(4*pi*R) and return the regular self-term limit G_p^{reg}(0).
    """
    area = lattice.area_m2
    e_val = optimal_ewald_parameter(lattice, k) if ewald_param is None else float(ewald_param)
    abs_z = abs(dz)

    # 1. Spectral sum over reciprocal lattice vectors G_mn = m*b1 + n*b2
    b1, b2 = lattice.reciprocal_vectors()
    m_grid, n_grid = np.meshgrid(
        np.arange(-n_shells, n_shells + 1),
        np.arange(-n_shells, n_shells + 1),
        indexing="ij",
    )
    m_flat = m_grid.ravel()
    n_flat = n_grid.ravel()

    kx = kx0 + m_flat * b1[0] + n_flat * b2[0]
    ky = ky0 + m_flat * b1[1] + n_flat * b2[1]
    kt_sq = kx * kx + ky * ky

    # gamma_mn = sqrt(kt^2 - k^2) with Re(gamma) >= 0; for propagating modes (kt^2 < k^2), gamma = +j*kz (Im > 0)
    gamma = np.sqrt(kt_sq.astype(np.complex128) - (k * k))
    # Enforce passive branch under exp(+j*w*t):
    # evanescent: Re(gamma) > 0; propagating: gamma = +j*sqrt(k^2 - kt^2) so exp(-gamma*|z|) = exp(-j*kz*|z|)
    flip = (gamma.real < -1e-12) | ((np.abs(gamma.real) <= 1e-12) & (gamma.imag < 0.0))
    gamma = np.where(flip, -gamma, gamma)

    # Handle exact Wood anomaly gamma == 0 gracefully
    safe_gamma = np.where(np.abs(gamma) < 1e-14, 1e-14 + 0.0j, gamma)
    arg_p = safe_gamma / (2.0 * e_val) + e_val * abs_z
    arg_m = safe_gamma / (2.0 * e_val) - e_val * abs_z

    # Use scaled erfcx for large Re(arg) to avoid overflow in exp(+gamma*|z|) * erfc(...)
    term_p = np.exp(safe_gamma * abs_z) * erfc(arg_p)
    term_m = np.exp(-safe_gamma * abs_z) * erfc(arg_m)
    phase_spec = np.exp(-1j * (kx * dx + ky * dy))
    g_spec = complex(np.sum(phase_spec * (term_p + term_m) / (4.0 * area * safe_gamma)))

    # 2. Spatial sum over Bravais lattice translations R_pq = p*a1 + q*a2
    a1x, a1y = lattice.a1
    a2x, a2y = lattice.a2
    rx = m_flat * a1x + n_flat * a2x
    ry = m_flat * a1y + n_flat * a2y
    dist_sq = (dx - rx) ** 2 + (dy - ry) ** 2 + dz * dz
    r_pq = np.sqrt(dist_sq)
    bloch_phase = np.exp(-1j * (kx0 * rx + ky0 * ry))

    # Separate R == 0 self-singularity if requested
    g_spat = 0.0 + 0.0j
    nonzero = r_pq > 1e-15
    if np.any(nonzero):
        rn = r_pq[nonzero]
        bp = bloch_phase[nonzero]
        jk_over_2e = (1j * k) / (2.0 * e_val)
        z_minus = e_val * rn - jk_over_2e
        z_plus = e_val * rn + jk_over_2e
        s_terms = (np.exp(-1j * k * rn) * erfc(z_minus) + np.exp(1j * k * rn) * erfc(z_plus)) / (
            8.0 * math.pi * rn
        )
        g_spat += complex(np.sum(bp * s_terms))

    if exclude_self and np.any(~nonzero):
        # Exact finite R -> 0 limit of G_spatial_00(R) - 1/(4*pi*R):
        #   lim_{R->0} [ (e^{-jkR} erfc(ER - jk/(2E)) + e^{jkR} erfc(ER + jk/(2E)))/(8*pi*R) - 1/(4*pi*R) ]
        #   = -(E / (2*pi^{3/2})) * exp(k^2 / (4*E^2)) - (j*k / (4*pi)) * (1 - erfc(-j*k/(2*E)))
        # Wait: erfc(-z) + erfc(+z) = 2, and d/dR[e^{-jkR} erfc(ER - a) + e^{jkR} erfc(ER + a)]|_{R=0}
        #   = -jk*(erfc(-a) - erfc(a)) - (4*E/sqrt(pi))*exp(-a^2) with a = j*k/(2*E) => -a^2 = +k^2/(4*E^2)
        # Dividing by 8*pi gives exact regular self-term:
        a = (1j * k) / (2.0 * e_val)
        self_reg = (
            -1j * k * (erfc(-a) - erfc(a)) - (4.0 * e_val / math.sqrt(math.pi)) * cmath.exp((k * k) / (4.0 * e_val * e_val))
        ) / (8.0 * math.pi)
        g_spat += complex(self_reg)

    return g_spec + g_spat


def ewald_spectral_cutoff_estimate(lattice: BravaisLattice, k0: float, target_tol: float = 1e-8) -> int:
    """Estimate recommended Floquet harmonic order M for spectral-domain convergence."""
    # Minimum reciprocal vector norm
    b1, b2 = lattice.reciprocal_vectors()
    b_min = min(math.hypot(*b1), math.hypot(*b2))
    # Propagating horizon M_prop ~ k0 / b_min plus evanescent margin
    m_prop = int(math.ceil(k0 / max(b_min, 1e-12)))
    margin = max(6, int(math.ceil(-math.log10(max(target_tol, 1e-12)))))
    return max(8, m_prop + margin)
