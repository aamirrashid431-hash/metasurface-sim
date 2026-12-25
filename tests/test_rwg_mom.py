"""Analytical and published benchmark validation suite for the Conformal Periodic RWG EFIE-MoM solver."""

from __future__ import annotations

import math

import numpy as np
import pytest

from metasurface_sim.geometry.cad import DielectricLayerSpec, MetasurfaceStack, PatternedPlane, mm, rect
from metasurface_sim.geometry.presets import (
    bare_pec,
    circular_ring,
    diagonal_cutwire,
    dual_layer_stack,
    free_resistive_sheet,
    fresnel_slab,
    graphene_thz_absorber,
    lu_2018_symmetry,
    resistor_loaded_absorber,
    salisbury_screen,
    zhou_2019_wrcm,
)
from metasurface_sim.materials import PEC, ConstantDielectric
from metasurface_sim.solvers.multilayer_green import analytical_fresnel_slab
from metasurface_sim.solvers.rwg_mom import _simplex_iu, solve_rwg_mom


def test_simplex_fourier_integral_matches_quadrature() -> None:
    """Verify Numba _simplex_iu against high-order 2D Gauss-Legendre quadrature across all regimes."""
    # Map [0,1]^2 -> simplex via u = s, v = (1-s)*t, Jacobian = (1-s)
    nodes, weights = np.polynomial.legendre.leggauss(24)
    x = 0.5 * (nodes + 1.0)
    w = 0.5 * weights

    test_cases = [
        (0.0, 0.0),
        (1e-6, 0.0),
        (0.0, 1e-6),
        (1e-6, 1e-6),
        (0.03, 0.02),
        (2.5, 2.5),
        (15.0, 0.0),
        (15.0, 0.01),
        (0.01, 15.0),
        (25.0, -18.0),
        (-40.0, 0.002),
    ]
    for alpha, beta in test_cases:
        val = complex(_simplex_iu(alpha, beta))
        # High-order reference integral
        ref = 0.0 + 0.0j
        for i in range(len(x)):
            u = x[i]
            om_u = 1.0 - u
            v = om_u * x
            inner = np.sum(w * np.exp(1j * (alpha * u + beta * v)))
            ref += w[i] * u * om_u * inner
        assert val == pytest.approx(ref, abs=1e-12), f"Mismatch at alpha={alpha}, beta={beta}"


def test_bare_pec_and_oblique_fresnel_slab() -> None:
    res_pec = solve_rwg_mom(bare_pec(), [8.0, 10.0, 12.0], n_harmonics=4)
    np.testing.assert_allclose(np.abs(res_pec.r_xx), 1.0, atol=1e-12)
    np.testing.assert_allclose(res_pec.a_true_x, 0.0, atol=1e-12)

    slab = fresnel_slab()
    freqs = np.array([6.0, 10.0, 14.0])
    res_slab = solve_rwg_mom(slab, freqs, theta_deg=35.0, phi_deg=0.0, n_harmonics=4)
    for i, f in enumerate(freqs):
        r_te, t_te, r_tm, t_tm = analytical_fresnel_slab(
            float(f), mm(3.0), 4.0 + 0.0j, theta_deg=35.0, has_ground_plane=False
        )
        assert res_slab.r_xx[i] == pytest.approx(r_tm, abs=1e-12)
        assert res_slab.t_xx[i] == pytest.approx(t_tm, abs=1e-12)
        assert res_slab.r_yy[i] == pytest.approx(r_te, abs=1e-12)
        assert res_slab.t_yy[i] == pytest.approx(t_te, abs=1e-12)
        assert abs(res_slab.a_true_x[i]) < 1e-12
        assert abs(res_slab.a_true_y[i]) < 1e-12


def test_salisbury_screen_exact_unity_absorption() -> None:
    res = solve_rwg_mom(salisbury_screen(10.0), [8.0, 10.0, 12.0], n_harmonics=4, h_max=mm(1.5))
    # At 10 GHz (quarter-wave air + Zs = eta0), absorption must be 100.0%
    assert res.a_true_x[1] > 0.9999
    assert res.a_true_y[1] > 0.9999
    assert abs(res.r_xx[1]) < 1e-3
    assert abs(res.r_yx[1]) < 1e-5
    assert res.max_passivity_violation < 1e-10


def test_free_standing_resistive_sheet_50_percent_limit() -> None:
    """Ungrounded sheet with Zs = eta0/2 has exact analytical R = -0.5, T = +0.5, A = 0.5000."""
    res = solve_rwg_mom(free_resistive_sheet(), [10.0], n_harmonics=4, h_max=mm(1.5))
    assert res.r_xx[0] == pytest.approx(-0.5 + 0.0j, abs=1e-3)
    assert res.t_xx[0] == pytest.approx(0.5 + 0.0j, abs=1e-3)
    assert res.a_true_x[0] == pytest.approx(0.5, abs=1e-3)
    assert res.a_true_y[0] == pytest.approx(0.5, abs=1e-3)


def test_lossless_diagonal_cutwire_passivity_reciprocity_and_pcr() -> None:
    """45-deg rotated lossless PEC cut-wire must have A_true == 0 while PCR and A_co spike > 0.7."""
    res = solve_rwg_mom(
        diagonal_cutwire(lossless=True),
        np.linspace(8.0, 16.0, 25),
        n_harmonics=8,
        h_max=mm(1.0),
    )
    # Strict energy conservation for lossless PEC + lossless dielectric
    assert float(np.max(np.abs(res.a_true_x))) < 1e-3
    assert float(np.max(np.abs(res.a_true_y))) < 1e-3
    # Lorentz reciprocity: R_xy == R_yx
    assert res.max_reciprocity_error < 1e-6
    # Strong linear polarization conversion -> naive A_co is huge despite 0% true absorption!
    assert float(np.max(res.pcr_x)) > 0.70
    assert float(np.max(res.a_co_x)) > 0.70


def test_conformal_circular_ring_zero_cross_pol() -> None:
    """C4-symmetric conformal circular ring must exhibit negligible cross-pol (no staircasing error)."""
    res = solve_rwg_mom(
        circular_ring(),
        np.linspace(7.0, 15.0, 17),
        n_harmonics=6,
        h_max=mm(0.6),
    )
    # Cross-pol reflected power |r_yx|^2 < 1e-3 (-30 dB) and PCR < 0.5% even inside deep absorption dip
    assert float(np.max(np.abs(res.r_yx) ** 2)) < 1e-3
    assert float(np.max(res.pcr_x)) < 5e-3
    assert res.max_reciprocity_error < 1e-10
    assert res.max_passivity_violation < 1e-6


def test_lumped_resistor_loaded_absorber() -> None:
    """Adding 150 Ohm SMD resistors across a lossless PEC loop converts it into a strong absorber."""
    freqs = np.linspace(5.0, 15.0, 21)
    res_short = solve_rwg_mom(resistor_loaded_absorber(r_ohm=0.0), freqs, n_harmonics=6, h_max=mm(1.0))
    res_loaded = solve_rwg_mom(resistor_loaded_absorber(r_ohm=150.0), freqs, n_harmonics=6, h_max=mm(1.0))

    # Shorted lossless loop has zero true absorption
    assert float(np.max(np.abs(res_short.a_true_x))) < 1e-3
    # Resistor-loaded loop dissipates substantial incident power
    assert float(np.max(res_loaded.a_true_x)) > 0.65
    assert res_loaded.max_passivity_violation < 1e-6


def test_graphene_thz_tunability() -> None:
    """Increasing graphene chemical potential mu_c from 0.2 eV to 0.6 eV blueshifts resonance frequency."""
    freqs = np.linspace(600.0, 2800.0, 23)
    res_lo = solve_rwg_mom(graphene_thz_absorber(mu_c_ev=0.2), freqs, n_harmonics=6)
    res_hi = solve_rwg_mom(graphene_thz_absorber(mu_c_ev=0.6), freqs, n_harmonics=6)

    f_peak_lo = float(freqs[int(np.argmax(res_lo.a_true_x))])
    f_peak_hi = float(freqs[int(np.argmax(res_hi.a_true_x))])
    assert f_peak_hi > f_peak_lo
    assert float(np.max(res_hi.a_true_x)) > 0.50
    assert res_lo.max_passivity_violation < 1e-6
    assert res_hi.max_passivity_violation < 1e-6


def test_multilayer_dual_plane_stack() -> None:
    res = solve_rwg_mom(dual_layer_stack(), np.linspace(6.0, 14.0, 13), n_harmonics=6, h_max=mm(1.2))
    assert res.num_edges > 100
    assert res.max_passivity_violation < 1e-6
    assert res.max_reciprocity_error < 1e-6
    assert float(np.max(res.a_true_x)) > 0.20


def test_published_cross_pol_benchmarks_zhou2019_and_lu2018() -> None:
    """Both Zhou (2019) and Lu (2018) asymmetric designs produce strong PCR and large A_co - A_true gap."""
    freqs = np.linspace(5.0, 16.0, 23)
    res_zhou = solve_rwg_mom(zhou_2019_wrcm(), freqs, n_harmonics=6, h_max=mm(1.0))
    res_lu = solve_rwg_mom(lu_2018_symmetry(), freqs, n_harmonics=6, h_max=mm(1.0))

    assert float(np.max(res_zhou.pcr_x)) > 0.50
    assert float(np.max(res_zhou.a_co_x - res_zhou.a_true_x)) > 0.40
    assert res_zhou.max_passivity_violation < 1e-6

    assert float(np.max(res_lu.pcr_x)) > 0.50
    assert float(np.max(res_lu.a_co_x - res_lu.a_true_x)) > 0.40
    assert res_lu.max_passivity_violation < 1e-6


def test_higher_order_grating_lobe_energy_conservation() -> None:
    """Above Wood's anomaly (f > c0/P), lossless periodic patch conserves total energy across all grating lobes."""
    # P = 10 mm => first grating lobe opens at f = 30 GHz; test at 36 GHz!
    stack = MetasurfaceStack(
        name="lossless_grating_patch",
        period_x_m=mm(10.0),
        period_y_m=mm(10.0),
        dielectric_layers=[
            DielectricLayerSpec(material=ConstantDielectric(name="Air", er=1.0, tan_d=0.0), thickness_m=mm(2.0))
        ],
        planes=[
            PatternedPlane(
                geometry=rect(0.0, 0.0, mm(6.0), mm(4.0), angle_deg=30.0),
                conductor=PEC(),
                label="patch",
            )
        ],
        has_ground_plane=True,
        ground_conductor=PEC(),
    )
    res = solve_rwg_mom(stack, [36.0], n_harmonics=8, h_max=mm(1.2))
    # Higher-order grating lobes must carry real power at 36 GHz (> 30 GHz)
    assert res.p_grating_ref_x[0] > 0.01
    # Yet total energy (specular co + specular cross + all propagating grating lobes) sums to 1.000!
    assert abs(res.a_true_x[0]) < 1e-3
    assert abs(res.a_true_y[0]) < 1e-3
