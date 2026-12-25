"""Validation tests for the Enhanced 2D / Anisotropic RCWA solver."""

from __future__ import annotations

import numpy as np
import pytest

from metasurface_sim.geometry.cad import mm
from metasurface_sim.geometry.presets import (
    all_dielectric_grating,
    anisotropic_slab,
    free_resistive_sheet,
    fresnel_slab,
    graphene_thz_absorber,
    salisbury_screen,
)
from metasurface_sim.solvers.multilayer_green import analytical_fresnel_slab
from metasurface_sim.solvers.rcwa import solve_rcwa
from metasurface_sim.solvers.rwg_mom import solve_rwg_mom


@pytest.mark.parametrize("theta_deg", [0.0, 35.0])
def test_rcwa_oblique_fresnel_slab_exact(theta_deg: float) -> None:
    freqs = np.array([6.0, 10.0, 14.0])
    res = solve_rcwa(fresnel_slab(), freqs, theta_deg=theta_deg, phi_deg=0.0, n_harmonics=3)
    for i, f in enumerate(freqs):
        r_te, t_te, r_tm, t_tm = analytical_fresnel_slab(
            float(f), mm(3.0), 4.0 + 0.0j, theta_deg=theta_deg, has_ground_plane=False
        )
        assert res.r_xx[i] == pytest.approx(r_tm, abs=1e-12)
        assert res.t_xx[i] == pytest.approx(t_tm, abs=1e-12)
        assert res.r_yy[i] == pytest.approx(r_te, abs=1e-12)
        assert res.t_yy[i] == pytest.approx(t_te, abs=1e-12)
        assert abs(res.a_true_x[i]) < 1e-12


def test_rcwa_biaxial_anisotropic_slab_exact() -> None:
    """At normal incidence, biaxial slab (er_x=2.5, er_y=6.0) must match independent Fresnel slabs for x and y."""
    freqs = np.array([8.0, 12.0])
    res = solve_rcwa(anisotropic_slab(), freqs, theta_deg=0.0, n_harmonics=2)
    for i, f in enumerate(freqs):
        _, _, r_x, t_x = analytical_fresnel_slab(float(f), mm(3.0), 2.5 + 0.0j, theta_deg=0.0, has_ground_plane=False)
        _, _, r_y, t_y = analytical_fresnel_slab(float(f), mm(3.0), 6.0 + 0.0j, theta_deg=0.0, has_ground_plane=False)
        assert res.r_xx[i] == pytest.approx(r_x, abs=1e-12)
        assert res.t_xx[i] == pytest.approx(t_x, abs=1e-12)
        assert res.r_yy[i] == pytest.approx(r_y, abs=1e-12)
        assert res.t_yy[i] == pytest.approx(t_y, abs=1e-12)
        # Birefringent: R_xx != R_yy while cross-pol is identically zero
        assert abs(res.r_xx[i] - res.r_yy[i]) > 0.1
        assert abs(res.r_xy[i]) < 1e-14


def test_rcwa_salisbury_and_free_sheet_exact() -> None:
    res_sal = solve_rcwa(salisbury_screen(10.0), [8.0, 10.0, 12.0], n_harmonics=3)
    assert res_sal.a_true_x[1] == pytest.approx(1.0, abs=1e-10)
    assert abs(res_sal.r_xx[1]) < 1e-6

    res_free = solve_rcwa(free_resistive_sheet(), [10.0], n_harmonics=3)
    assert res_free.r_xx[0] == pytest.approx(-0.5 + 0.0j, abs=1e-10)
    assert res_free.t_xx[0] == pytest.approx(0.5 + 0.0j, abs=1e-10)
    assert res_free.a_true_x[0] == pytest.approx(0.5, abs=1e-10)


def test_rcwa_all_dielectric_pillar_energy_conservation_and_symmetry() -> None:
    """Lossless C4 silicon pillar array must conserve energy (|A_true| < 1e-10) and preserve R_xx == R_yy."""
    freqs = np.array([10.0, 15.0, 20.0])
    res = solve_rcwa(all_dielectric_grating(), freqs, n_harmonics=4, grid_n=128)
    np.testing.assert_allclose(res.a_true_x, 0.0, atol=1e-10)
    np.testing.assert_allclose(res.a_true_y, 0.0, atol=1e-10)
    np.testing.assert_allclose(res.r_xx, res.r_yy, atol=1e-6)
    assert res.max_reciprocity_error < 1e-10
    # Strong Mie scattering across band
    assert float(np.ptp(np.abs(res.r_xx))) > 0.25


def test_rcwa_graphene_tunability_and_mom_agreement() -> None:
    freqs = np.linspace(800.0, 2200.0, 7)
    res_rcwa_lo = solve_rcwa(graphene_thz_absorber(0.2), freqs, n_harmonics=5, grid_n=128)
    res_rcwa_hi = solve_rcwa(graphene_thz_absorber(0.6), freqs, n_harmonics=5, grid_n=128)
    assert res_rcwa_lo.max_passivity_violation < 1e-10
    assert res_rcwa_hi.max_passivity_violation < 1e-10
    assert float(freqs[int(np.argmax(res_rcwa_hi.a_true_x))]) > float(freqs[int(np.argmax(res_rcwa_lo.a_true_x))])

    # Cross-check with RWG MoM on same graphene stack
    res_mom = solve_rwg_mom(graphene_thz_absorber(0.6), freqs, n_harmonics=6)
    assert float(np.max(res_rcwa_hi.a_true_x)) == pytest.approx(float(np.max(res_mom.a_true_x)), abs=0.10)
