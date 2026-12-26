"""Validation tests for NRW retrieval, Rozanov bound, power-loss breakdown, field maps, and RLC fitting."""

from __future__ import annotations

import numpy as np
import pytest

from metasurface_sim.analysis import (
    compute_power_loss_breakdown,
    compute_rozanov_bound,
    fit_rlc_equivalent_circuit,
    reconstruct_surface_currents,
    reconstruct_tangential_e_field,
    retrieve_effective_parameters,
)
from metasurface_sim.constants import ETA0
from metasurface_sim.geometry.cad import DielectricLayerSpec, MetasurfaceStack, mm
from metasurface_sim.geometry.presets import (
    diagonal_cutwire,
    fresnel_slab,
    resistor_loaded_absorber,
    salisbury_screen,
    symmetric_patch,
)
from metasurface_sim.materials import ConstantDielectric
from metasurface_sim.solvers.rwg_mom import SimulationResult, solve_rwg_mom


def test_nrw_exact_recovery_lossless_and_lossy_slabs() -> None:
    # 1. Lossless er=4.0 slab (d=3mm)
    freqs = np.linspace(4.0, 14.0, 21)
    slab = fresnel_slab()
    res = solve_rwg_mom(slab, freqs, n_harmonics=2)
    eff = retrieve_effective_parameters(res, thickness_m=mm(3.0))

    assert eff.is_grounded is False
    np.testing.assert_allclose(eff.n_eff.real, 2.0, atol=1e-9)
    np.testing.assert_allclose(eff.n_eff.imag, 0.0, atol=1e-9)
    np.testing.assert_allclose(eff.z_eff.real, 0.5, atol=1e-9)
    np.testing.assert_allclose(eff.eps_eff.real, 4.0, atol=1e-9)
    np.testing.assert_allclose(eff.mu_eff.real, 1.0, atol=1e-9)

    # 2. Lossy FR-4 slab (er=4.3, tan_d=0.025, d=2mm)
    lossy_stack = MetasurfaceStack(
        name="lossy_slab",
        period_x_m=mm(10.0),
        period_y_m=mm(10.0),
        dielectric_layers=[
            DielectricLayerSpec(material=ConstantDielectric(name="FR4", er=4.3, tan_d=0.025), thickness_m=mm(2.0))
        ],
        planes=[],
        has_ground_plane=False,
    )
    res_l = solve_rwg_mom(lossy_stack, freqs, n_harmonics=2)
    eff_l = retrieve_effective_parameters(res_l, thickness_m=mm(2.0))
    np.testing.assert_allclose(eff_l.eps_eff, 4.3 - 1j * 4.3 * 0.025, atol=1e-8)
    np.testing.assert_allclose(eff_l.mu_eff, 1.0 + 0.0j, atol=1e-8)


def test_grounded_input_impedance_salisbury() -> None:
    stack = salisbury_screen(10.0)
    res = solve_rwg_mom(stack, [8.0, 10.0, 12.0], n_harmonics=4, h_max=mm(1.5))
    eff = retrieve_effective_parameters(res, thickness_m=stack.total_thickness_m)
    assert eff.is_grounded is True
    # At 10 GHz, Salisbury screen is perfectly matched to free space: z_in == 1 + 0j
    assert eff.z_in[1] == pytest.approx(1.0 + 0.0j, abs=1e-3)


def test_rozanov_bound_physical_and_unphysical_cases() -> None:
    # 1. Physical Salisbury screen strictly obeys Rozanov limit (efficiency_true <= 1.0)
    stack_sal = salisbury_screen(10.0)
    res_sal = solve_rwg_mom(stack_sal, np.linspace(5.0, 15.0, 41), n_harmonics=3, h_max=mm(1.5))
    roz_sal = compute_rozanov_bound(res_sal, actual_thickness_m=stack_sal.total_thickness_m)
    assert roz_sal.violates_rozanov_true is False
    assert 0.1 < roz_sal.efficiency_true <= 1.0

    # 2. Lossless diagonal cut-wire polarizer: true Rozanov bound is ~0, whereas naive co-pol is large!
    stack_cw = diagonal_cutwire(lossless=True)
    res_cw = solve_rwg_mom(stack_cw, np.linspace(8.0, 16.0, 21), n_harmonics=6, h_max=mm(1.2))
    roz_cw = compute_rozanov_bound(res_cw, actual_thickness_m=stack_cw.total_thickness_m)
    assert roz_cw.d_min_true_m < 1e-5
    assert roz_cw.d_min_co_m > 10.0 * roz_cw.d_min_true_m

    # 3. Synthetic unphysical claim: 0.1 mm non-magnetic absorber claiming |R| = 0.05 (-26 dB) over 2-18 GHz
    freqs = np.linspace(2.0, 18.0, 101)
    fake_r = np.full(freqs.shape, 0.05 + 0.0j)
    zeros_c = np.zeros(freqs.shape, dtype=np.complex128)
    zeros_f = np.zeros(freqs.shape, dtype=np.float64)
    fake_res = SimulationResult(
        stack_name="fake", freqs_ghz=freqs, theta_deg=0.0, phi_deg=0.0,
        r_xx=fake_r, r_xy=zeros_c, r_yx=zeros_c, r_yy=fake_r,
        t_xx=zeros_c, t_xy=zeros_c, t_yx=zeros_c, t_yy=zeros_c,
        p_grating_ref_x=zeros_f, p_grating_ref_y=zeros_f,
        p_grating_trans_x=zeros_f, p_grating_trans_y=zeros_f,
        a_co_x=1 - np.abs(fake_r)**2, a_co_y=1 - np.abs(fake_r)**2,
        a_true_x=1 - np.abs(fake_r)**2, a_true_y=1 - np.abs(fake_r)**2,
        pcr_x=zeros_f, pcr_y=zeros_f, pcr_t_x=zeros_f, pcr_t_y=zeros_f,
        r_rr=zeros_c, r_rl=zeros_c, r_lr=zeros_c, r_ll=zeros_c,
        t_rr=zeros_c, t_rl=zeros_c, t_lr=zeros_c, t_ll=zeros_c,
        ar_ref_x_db=zeros_f, ar_ref_y_db=zeros_f, at_lin_x=zeros_f, at_circ=zeros_f,
        r_uu=fake_r, r_vv=fake_r, phase_diff_uv_deg=zeros_f,
        max_passivity_violation=0.0, max_reciprocity_error=0.0,
        num_edges=0, num_triangles=0, num_modes=1, elapsed_s=0.0,
    )
    roz_fake = compute_rozanov_bound(fake_res, actual_thickness_m=mm(0.1))
    assert roz_fake.violates_rozanov_true is True
    assert roz_fake.efficiency_true > 10.0


def test_exact_power_loss_breakdown_sheet_lumped_and_dielectric() -> None:
    # 1. Salisbury screen: 100% of absorbed power dissipated in resistive sheet
    stack_sal = salisbury_screen(10.0)
    res_sal = solve_rwg_mom(stack_sal, [8.0, 10.0, 12.0], n_harmonics=4, h_max=mm(1.5), store_currents=True)
    loss_sal = compute_power_loss_breakdown(stack_sal, res_sal)
    np.testing.assert_allclose(loss_sal.a_sheets_sum, loss_sal.a_total, atol=1e-3)
    np.testing.assert_allclose(loss_sal.a_dielectric_and_ground, 0.0, atol=1e-3)

    # 2. Resistor-loaded lossless PEC loop on lossless foam: 100% dissipated in the 4 SMD resistors!
    stack_res = resistor_loaded_absorber(r_ohm=150.0)
    res_l = solve_rwg_mom(stack_res, [8.0, 10.0, 12.0], n_harmonics=6, h_max=mm(1.0), store_currents=True)
    loss_l = compute_power_loss_breakdown(stack_res, res_l)
    np.testing.assert_allclose(loss_l.a_lumped_sum, loss_l.a_total, atol=2e-3)
    np.testing.assert_allclose(loss_l.a_sheets_sum, 0.0, atol=1e-6)
    np.testing.assert_allclose(loss_l.a_dielectric_and_ground, 0.0, atol=2e-3)

    # 3. Copper patch on lossy FR-4: dielectric/ground loss dominates heavily over copper ohmic loss
    stack_p = symmetric_patch()
    res_p = solve_rwg_mom(stack_p, np.linspace(8.0, 12.0, 9), n_harmonics=None, h_max=mm(1.2), store_currents=True)
    loss_p = compute_power_loss_breakdown(stack_p, res_p)
    assert float(np.max(loss_p.a_dielectric_and_ground)) > 10.0 * float(np.max(loss_p.a_sheets_sum))


def test_surface_current_and_near_field_reconstruction_salisbury() -> None:
    """On a matched Salisbury screen at 10 GHz, |J_x| = 1/eta0 and |E_x| = 1.0 uniformly across the cell."""
    stack = salisbury_screen(10.0)
    res = solve_rwg_mom(stack, [10.0], n_harmonics=4, h_max=mm(1.5), store_currents=True)

    cmap = reconstruct_surface_currents(stack, res, freq_idx=0, plane_index=0, pol="x")
    expected_jx = 1.0 / ETA0
    assert float(np.mean(np.abs(cmap.jx_tri))) == pytest.approx(expected_jx, rel=1e-2)
    assert float(np.mean(np.abs(cmap.jy_tri))) < 1e-4 * expected_jx

    emap = reconstruct_tangential_e_field(stack, res, freq_idx=0, interface_idx=1, pol="x", grid_n=20)
    assert float(np.mean(np.abs(emap.ex))) == pytest.approx(1.0, rel=1e-2)
    assert float(np.max(np.abs(emap.ey))) < 1e-3


def test_rlc_equivalent_circuit_fit() -> None:
    stack = resistor_loaded_absorber(r_ohm=150.0)
    freqs = np.linspace(5.0, 14.0, 25)
    res = solve_rwg_mom(stack, freqs, n_harmonics=6, h_max=mm(1.1))
    fit = fit_rlc_equivalent_circuit(stack, res, n_branches=1, pol="x")

    assert len(fit.branches) == 1
    b = fit.branches[0]
    assert b.r_ohm > 10.0 and b.l_nh > 0.0 and b.c_pf > 0.0
    assert fit.mag_rmse < 0.06
    assert fit.complex_rmse < 0.12
