"""Comprehensive tests for metasurface-sim v1.1 upgrades and Aperture MFIE-MoM slot solver."""

from __future__ import annotations

import warnings
import numpy as np
import pytest

from metasurface_sim.analysis import compute_rozanov_bound
from metasurface_sim.benchmark import cross_validate_solvers
from metasurface_sim.geometry.cad import (
    DielectricLayerSpec,
    MetasurfaceStack,
    PatternedPlane,
    mm,
    rect,
    um,
)
from metasurface_sim.geometry.mesher import mesh_patterned_plane
from metasurface_sim.geometry.presets import (
    PRESET_REGISTRY,
    rashid_2019_eucap_srr_x,
    rashid_2020_motl_coupled_d,
    rashid_2021_icmac_lumped_absorber,
    rashid_2021_motl_chiral_vslot,
    rashid_2021_wrcm_zhou2019,
    rashid_2022_scirep_antiref_supercell,
    rashid_2023_plosone_triple_arrow,
    rashid_2024_symmetry_lu2018,
    rashid_2026_plosone_sixband,
)
from metasurface_sim.materials import PEC, ConstantDielectric
from metasurface_sim.solvers.aperture_mfie import solve_aperture_mfie
from metasurface_sim.solvers.rcwa import solve_rcwa
from metasurface_sim.solvers.rwg_mom import build_floquet_indices, solve_rwg_mom


def test_aperture_mfie_exact_babinet_duality() -> None:
    """Free-standing PEC aperture MFIE must match complementary PEC patch EFIE to machine precision."""
    p = mm(10.0)
    patch = rect(0.0, 0.0, mm(6.0), mm(2.5), angle_deg=30.0)
    st_patch = MetasurfaceStack(
        "babinet_patch", p, p, [], [PatternedPlane(patch, PEC())], has_ground_plane=False
    )
    st_slot = MetasurfaceStack(
        "babinet_slot",
        p,
        p,
        [],
        [PatternedPlane(st_patch.unit_cell_box().difference(patch), PEC())],
        has_ground_plane=False,
    )
    freqs = np.linspace(8.0, 18.0, 6)
    res_p = solve_rwg_mom(st_patch, freqs, h_max=mm(0.8), n_harmonics=10)
    res_s = solve_aperture_mfie(st_slot, freqs, h_max=mm(0.8), n_harmonics=10)

    # Exact Babinet duality: T_slot_xx = -R_patch_yy, T_slot_yy = -R_patch_xx, T_slot_xy = +R_patch_yx
    np.testing.assert_allclose(res_s.t_xx, -res_p.r_yy, atol=1e-11)
    np.testing.assert_allclose(res_s.t_yy, -res_p.r_xx, atol=1e-11)
    np.testing.assert_allclose(res_s.t_xy, res_p.r_yx, atol=1e-11)
    np.testing.assert_allclose(res_s.t_yx, res_p.r_xy, atol=1e-11)
    assert res_s.max_passivity_violation < 1e-11
    assert res_s.max_reciprocity_error < 1e-11


def test_motl2021_chiral_vslot_aperture_mfie_and_bidirectional_reciprocity() -> None:
    """Paper 6 (Ullah & Rashid, MOTL 2021): Aperture MFIE reproduces 8.4–10.4 GHz chiral AT and exact reciprocity."""
    st = rashid_2021_motl_chiral_vslot()
    freqs = np.linspace(7.0, 12.0, 26)

    res_fwd = solve_aperture_mfie(st, freqs, h_max=mm(0.45), n_harmonics=14, incidence_side="top")
    res_bwd = solve_aperture_mfie(st, freqs, h_max=mm(0.45), n_harmonics=14, incidence_side="bottom")

    # Published CST: |T_xy| > 0.90 across 8.37-10.38 GHz, |AT| > 0.90 across 8.48-10.16 GHz, |T_yx| < 0.03
    at_y = np.abs(res_fwd.t_xy) ** 2 - np.abs(res_fwd.t_yx) ** 2
    assert float(np.max(np.abs(res_fwd.t_xy))) > 0.95
    assert float(np.max(np.abs(res_fwd.t_yx))) < 0.05
    assert float(np.max(np.abs(at_y))) > 0.92
    f_peak = float(freqs[int(np.argmax(np.abs(at_y)))])
    assert 8.4 <= f_peak <= 10.2

    # Exact passivity & Lorentz reflection + bi-directional transmission reciprocity
    assert res_fwd.max_passivity_violation < 1e-10
    assert res_fwd.max_reciprocity_error < 1e-11
    np.testing.assert_allclose(res_fwd.t_xy, res_bwd.t_yx, atol=1e-11)
    np.testing.assert_allclose(res_fwd.t_yx, res_bwd.t_xy, atol=1e-11)
    np.testing.assert_allclose(res_fwd.t_xx, res_bwd.t_xx, atol=1e-11)
    np.testing.assert_allclose(res_fwd.t_yy, res_bwd.t_yy, atol=1e-11)


def test_synchronized_periodic_mesher_and_efie_mfie_cross_validation() -> None:
    """Fixed mesher.py pairs BOTH x and y walls on asymmetric V-slot sheets, matching Aperture MFIE."""
    st = rashid_2021_motl_chiral_vslot()
    m_top = mesh_patterned_plane(st.planes[1], st.period_x_m, st.period_y_m, h_max=mm(0.95), plane_index=1, interface_idx=1)
    per_x = int((m_top.periodic_shift[:, 0] != 0).sum())
    per_y = int((m_top.periodic_shift[:, 1] != 0).sum())
    assert per_x >= 6
    assert per_y >= 6

    freqs = np.linspace(8.8, 10.2, 5)
    report = cross_validate_solvers(
        st,
        freqs,
        solvers=["rwg_mom", "aperture_mfie"],
        metric="abs_txy",
        tolerance_rmse=0.06,
        solver_kwargs={
            "rwg_mom": {"h_max": mm(0.9), "n_harmonics": 18},
            "aperture_mfie": {"h_max": mm(0.45), "n_harmonics": 14},
        },
    )
    assert report.all_passed is True
    assert report.results["rwg_mom"].max_reciprocity_error < 1e-11
    assert report.results["aperture_mfie"].num_edges < report.results["rwg_mom"].num_edges / 3


def test_grounded_cavity_backed_slot_aperture_mfie_oblique() -> None:
    """Aperture MFIE handles grounded cavity-backed slots at oblique incidence with zero passivity violation."""
    p = mm(10.0)
    cell = rect(0.0, 0.0, p, p)
    slot = rect(0.0, 0.0, mm(6.0), mm(1.2))
    st = MetasurfaceStack(
        "grounded_slot",
        p,
        p,
        [DielectricLayerSpec(ConstantDielectric(name="FR-4", er=4.3, tan_d=0.02), mm(1.6))],
        [PatternedPlane(cell.difference(slot), PEC(), label="slotted_screen")],
        has_ground_plane=True,
        ground_conductor=PEC(),
    )
    freqs = np.linspace(11.0, 13.0, 21)
    res_ap = solve_aperture_mfie(st, freqs, theta_deg=30.0, phi_deg=0.0, h_max=mm(0.4), n_harmonics=18)
    res_ef = solve_rwg_mom(st, freqs, theta_deg=30.0, phi_deg=0.0, h_max=mm(1.5), n_harmonics=16)
    assert res_ap.max_passivity_violation < 1e-10
    assert np.allclose(res_ap.t_xx, 0.0)
    # Resonance peak frequency and amplitude agree closely between MFIE and EFIE
    f_pk_ap = float(freqs[int(np.argmax(res_ap.a_true_y))])
    f_pk_ef = float(freqs[int(np.argmax(res_ef.a_true_y))])
    assert abs(f_pk_ap - f_pk_ef) <= 0.25
    assert float(np.max(res_ap.a_true_y)) > 0.90
    assert float(np.max(res_ef.a_true_y)) > 0.90


def test_circular_floquet_truncation_mode_savings_and_accuracy() -> None:
    """Circular Floquet truncation cuts mode count ~22% while matching square truncation."""
    m_sq, _ = build_floquet_indices(16, circular=False)
    m_ci, _ = build_floquet_indices(16, circular=True)
    assert len(m_ci) < 0.82 * len(m_sq)

    st = rashid_2021_wrcm_zhou2019()
    freqs = np.linspace(12.0, 19.0, 5)
    r_sq = solve_rwg_mom(st, freqs, n_harmonics=16, h_max=mm(0.6), circular_truncation=False)
    r_ci = solve_rwg_mom(st, freqs, n_harmonics=16, h_max=mm(0.6), circular_truncation=True)
    np.testing.assert_allclose(r_ci.a_true_y, r_sq.a_true_y, atol=0.025)
    np.testing.assert_allclose(r_ci.pcr_y, r_sq.pcr_y, atol=0.025)


def test_rozanov_grating_lobe_fix_and_diffraction_angles_paper1() -> None:
    """Paper 1 (PLOS ONE 2026): Rozanov bound accounts for grating lobes above f_g = c/p = 10 GHz."""
    st = rashid_2026_plosone_sixband()
    freqs = np.linspace(2.0, 18.0, 33)
    res = solve_rwg_mom(st, freqs, h_max=mm(2.2), n_harmonics=12)

    modes = res.floquet_diffraction_angles(st.period_x_m, st.period_y_m, max_order=2)
    assert len(modes) >= 4
    assert modes[0]["f_cuton_ghz"] == pytest.approx(10.0, abs=0.05)

    roz = compute_rozanov_bound(res, actual_thickness_m=st.total_thickness_m, pol="x")
    # Grating power above 10 GHz must reduce d_min_true strictly below specular-only d_min_co
    assert roz.d_min_true_m < roz.d_min_co_m
    assert not roz.violates_rozanov_true


def test_per_eta_cpc_and_polarization_angle_sweep() -> None:
    """Verify PER, eta_cpc, and zero-cost polarization_angle_sweep on published designs."""
    # Paper 8 (ICMAC 2021): C2v lumped absorber is strongly polarization-sensitive
    st8 = rashid_2021_icmac_lumped_absorber(r_ohm=100.0)
    freqs = np.linspace(4.0, 28.0, 25)
    res8 = solve_rwg_mom(st8, freqs, h_max=mm(0.8), n_harmonics=12)
    sw = res8.polarization_angle_sweep([0.0, 45.0, 90.0])
    np.testing.assert_allclose(sw[0.0]["a_true"], res8.a_true_x, atol=1e-12)
    np.testing.assert_allclose(sw[90.0]["a_true"], res8.a_true_y, atol=1e-12)
    assert float(np.max(np.abs(sw[0.0]["a_true"] - sw[90.0]["a_true"]))) > 0.50

    # Paper 3 (PLOS ONE 2023): eta_cpc_y <= pcr_y due to FR-4 dielectric loss
    st3 = rashid_2023_plosone_triple_arrow()
    res3 = solve_rwg_mom(st3, [9.2, 14.0, 17.0], h_max=mm(0.4), n_harmonics=12)
    assert np.all(res3.eta_cpc_y <= res3.pcr_y + 1e-12)
    assert float(np.max(res3.pcr_y)) > 0.90
    assert np.all(np.isfinite(res3.per_ref_y_db))


def test_rcwa_high_contrast_metallic_sheet_warning() -> None:
    """RCWA warns clearly when applied to high-contrast patterned metallic slot sheets."""
    st = rashid_2021_motl_chiral_vslot()
    with pytest.warns(UserWarning, match="solve_aperture_mfie"):
        solve_rcwa(st, [9.0], n_harmonics=3, grid_n=64)


def test_all_nine_published_presets_registered_and_buildable() -> None:
    """All 9 published Dr. Aamir Rashid metasurface presets are registered and construct valid stacks."""
    expected = [
        "rashid_2026_plosone_sixband",
        "rashid_2024_symmetry_lu2018",
        "rashid_2023_plosone_triple_arrow",
        "rashid_2022_scirep_antiref_supercell",
        "rashid_2021_wrcm_zhou2019",
        "rashid_2021_motl_chiral_vslot",
        "rashid_2020_motl_coupled_d",
        "rashid_2021_icmac_lumped_absorber",
        "rashid_2019_eucap_srr_x",
    ]
    for name in expected:
        assert name in PRESET_REGISTRY
        st = PRESET_REGISTRY[name].builder()
        assert st.period_x_m > 0 and st.period_y_m > 0
        assert len(st.planes) >= 1

    # Verify THz Paper 2 uses exact 36 nm ground_thickness_m
    st2 = rashid_2024_symmetry_lu2018()
    assert st2.ground_thickness_m == pytest.approx(um(0.036))
    # Smoke-check remaining presets
    for builder in (rashid_2022_scirep_antiref_supercell, rashid_2020_motl_coupled_d, rashid_2019_eucap_srr_x):
        s = builder()
        assert s.total_thickness_m > 0
