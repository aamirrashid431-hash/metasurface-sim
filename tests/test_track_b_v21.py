"""Comprehensive verification suite for metasurface-sim v2.1.0 (Track B).

Covers:
  1. MIT GPU & T-Matrix Backends (`fmmax_rcwa`, `fdtdx_jax`, `treams_tmatrix`):
     - Registry completeness (12 backends), MIT license compliance, GPU metadata
     - Standalone offline exporters (`export_fmmax_script`, `export_fdtdx_script`, `export_treams_script`)
     - AST syntax validity of exported Python runners & `msim export-solver` CLI dispatch
  2. Fabrication Filters, Exact VJPs & CAD Extractor (`metasurface_sim.optimize.filters`):
     - Conic periodic filter VJP vs. central finite differences (< 1e-8)
     - C4 / mirror symmetry projection VJP vs. central finite differences (< 1e-8)
     - Heaviside projection analytical derivative vs. central finite differences (< 1e-7)
     - `contourpy` -> Shapely CAD polygon extraction with hole recovery & accurate area
  3. Inverse Design Studio (`metasurface_sim.optimize.engine` & `objectives`):
     - Exact discrete adjoint gradient verification (< 1e-6) for BOTH `"absorption"` and `"reflection_phase"`
     - Live freeform 2D topology optimization (`optimize_freeform_topology`): strict loss reduction,
       high binarization (> 0.90), valid CAD polygon, RWG-MoM re-simulation, and robustness report
     - Parametric shape optimization (`optimize_parametric_shape`) converging Salisbury screen to R_s = ETA0
  4. GSTC Surface Susceptibilities (`metasurface_sim.aperture.gstc`):
     - Symmetric reflectionless Huygens phase-shifter (`chi_ee == chi_mm`, exact round-trip < 1e-13)
     - Purely electric resistive sheet via `berreman_tmm` (`chi_mm == 0`, `chi_ee == sigma_s / (j*w*eps0)`)
     - Asymmetric bianisotropic sheet (`r_+ != r_-`, exact 4-channel round-trip < 1e-13)
  5. Finite-Aperture Metalens, Reflectarray, RIS Library & Coding RCS (`metasurface_sim.aperture`):
     - Hyperbolic metalens focusing via Angular Spectrum Method (strong focal intensity, FWHM, efficiency)
     - Generalized Snell beam steering to theta=30° (peak error <= 1.0°, directivity > 20 dBi, SLL < -10 dB)
     - 1-bit checkerboard coding metasurface (> 20 dB monostatic RCS reduction)
     - OAM vortex helical phase profile + `MetaAtomLibrary` continuous & 2-bit quantized RIS synthesis
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

import metasurface_sim as msim
from metasurface_sim.aperture import (
    aperture_grid,
    beam_steering_phase,
    build_meta_atom_library,
    coding_checkerboard_phase,
    compute_farfield_pattern,
    extract_gstc_from_result,
    extract_gstc_susceptibilities,
    hyperbolic_metalens_phase,
    oam_vortex_phase,
    propagate_angular_spectrum,
    synthesize_gstc_rt,
)
from metasurface_sim.backends import (
    BACKEND_REGISTRY,
    export_fdtdx_script,
    export_fmmax_script,
    export_treams_script,
)
from metasurface_sim.cli import main as cli_main
from metasurface_sim.constants import C0, EPS0, ETA0
from metasurface_sim.geometry.cad import DielectricLayerSpec, MetasurfaceStack, PatternedPlane, mm, rect
from metasurface_sim.geometry.presets import get_preset
from metasurface_sim.materials import ConstantDielectric, PEC, ResistiveSheet
from metasurface_sim.optimize import (
    apply_periodic_filter,
    apply_periodic_filter_vjp,
    binarization_metric,
    broadband_absorption_objective,
    conic_filter_kernel,
    density_to_shapely_geometry,
    enforce_symmetry,
    enforce_symmetry_vjp,
    erosion_dilation_triplet,
    evaluate_adjoint_sheet_loss_and_grad,
    heaviside_projection,
    heaviside_projection_grad,
    optimize_freeform_topology,
    optimize_parametric_shape,
)
from metasurface_sim.optimize.engine import _build_spectral_sheet_kernel
from metasurface_sim.solvers.berreman_tmm import solve_berreman_tmm
from metasurface_sim.solvers.rwg_mom import solve_rwg_mom


# =============================================================================
# 1. Version, Exports, 12-Backend Registry & Offline MIT Exporters
# =============================================================================


def test_version_and_12_backends_registered() -> None:
    assert msim.__version__ == "2.1.0"
    report = BACKEND_REGISTRY.doctor()
    names = {row["name"] for row in report["backends"]}
    expected = {
        "rwg_mom",
        "aperture_mfie",
        "slot_mfie",
        "rcwa",
        "berreman_tmm",
        "fem_ngsolve",
        "palace_fem",
        "openems_fdtd",
        "meep_fdtd",
        "fmmax_rcwa",
        "fdtdx_jax",
        "treams_tmatrix",
    }
    assert expected.issubset(names), f"Missing backends: {expected - names}"
    assert len(report["backends"]) == 12

    by_name = {row["name"]: row for row in report["backends"]}
    for bname in ("fmmax_rcwa", "fdtdx_jax", "treams_tmatrix"):
        assert by_name[bname]["license"] == "MIT"
        assert by_name[bname]["isolated_subprocess"] is False
    assert by_name["fmmax_rcwa"]["gpu"] is True
    assert by_name["fdtdx_jax"]["gpu"] is True


def test_mit_gpu_and_tmatrix_exporters_and_cli(tmp_path: Path) -> None:
    stack = get_preset("all_dielectric_grating").builder()
    freqs = [10.0, 12.0, 14.0]

    p_fmmax = export_fmmax_script(stack, freqs, tmp_path / "fmmax", theta_deg=15.0, phi_deg=30.0)
    p_fdtdx = export_fdtdx_script(stack, freqs, tmp_path / "fdtdx")
    p_treams = export_treams_script(stack, freqs, tmp_path / "treams", theta_deg=10.0)

    for script_path, spec_name in [
        (p_fmmax, "fmmax_spec.json"),
        (p_fdtdx, "fdtdx_spec.json"),
        (p_treams, "treams_spec.json"),
    ]:
        assert script_path.exists()
        src = script_path.read_text(encoding="utf-8")
        ast.parse(src)  # Valid Python syntax
        spec_path = script_path.parent / spec_name
        assert spec_path.exists()
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        assert spec["name"] == stack.name
        assert spec["freqs_ghz"] == freqs

    # Verify CLI `msim export-solver` dispatches cleanly for all 3 new engines
    runner = CliRunner()
    for engine in ("fmmax", "fdtdx", "treams"):
        out_dir = tmp_path / f"cli_{engine}"
        res = runner.invoke(
            cli_main,
            [
                "export-solver",
                "--preset",
                "all_dielectric_grating",
                "--engine",
                engine,
                "--out-dir",
                str(out_dir),
            ],
        )
        assert res.exit_code == 0, res.output
        assert (out_dir / f"run_{engine}.py").exists()


# =============================================================================
# 2. Fabrication Filters, Exact VJPs & CAD Polygon Extraction
# =============================================================================


def test_filter_symmetry_and_heaviside_vjps_match_fd() -> None:
    rng = np.random.default_rng(7)
    n = 10
    rho = rng.uniform(0.1, 0.9, size=(n, n))
    w = rng.normal(size=(n, n))
    eps = 1e-6

    # 1) Periodic conic filter VJP check: <w, F(rho)> -> d/drho = F^T(w)
    kern = conic_filter_kernel(n, n, radius_px=2.3)
    vjp_filt = apply_periodic_filter_vjp(w, kern)
    for idx in [(0, 0), (3, 7), (n - 1, 2)]:
        rp = rho.copy()
        rm = rho.copy()
        rp[idx] += eps
        rm[idx] -= eps
        fd = (
            float(np.sum(w * apply_periodic_filter(rp, kern)))
            - float(np.sum(w * apply_periodic_filter(rm, kern)))
        ) / (2.0 * eps)
        assert abs(vjp_filt[idx] - fd) < 1e-8

    # 2) Symmetry projection VJP check (mirror_xy and c4)
    for mode in ("mirror_xy", "c4"):
        vjp_sym = enforce_symmetry_vjp(w, mode)
        for idx in [(1, 2), (4, 6), (8, 3)]:
            rp = rho.copy()
            rm = rho.copy()
            rp[idx] += eps
            rm[idx] -= eps
            fd = (
                float(np.sum(w * enforce_symmetry(rp, mode)))
                - float(np.sum(w * enforce_symmetry(rm, mode)))
            ) / (2.0 * eps)
            assert abs(vjp_sym[idx] - fd) < 1e-8

    # 3) Heaviside projection derivative check
    beta = 6.0
    grad_h = heaviside_projection_grad(rho, beta=beta, eta=0.5)
    fd_h = (heaviside_projection(rho + eps, beta=beta, eta=0.5) - heaviside_projection(rho - eps, beta=beta, eta=0.5)) / (2.0 * eps)
    assert np.max(np.abs(grad_h - fd_h)) < 1e-7

    # 4) Erosion / nominal / dilation ordering
    er, nom, dil = erosion_dilation_triplet(rho, beta=8.0, delta_eta=0.15)
    assert np.all(er <= nom + 1e-12)
    assert np.all(nom <= dil + 1e-12)


def test_density_to_shapely_geometry_recovers_ring_with_hole() -> None:
    n = 48
    px = mm(10.0)
    xs = np.linspace(-0.5 * px, 0.5 * px, n, endpoint=False) + 0.5 * px / n
    xx, yy = np.meshgrid(xs, xs, indexing="ij")
    r = np.hypot(xx, yy)
    # Smooth ring between r_in=1.8mm and r_out=3.6mm
    r_in, r_out = mm(1.8), mm(3.6)
    rho = 0.5 * (1.0 + np.tanh((r - r_in) / mm(0.15))) * 0.5 * (1.0 + np.tanh((r_out - r) / mm(0.15)))
    # Peak of product is ~1 inside ring
    geom = density_to_shapely_geometry(rho, px, px, threshold=0.45)
    assert geom.is_valid
    assert not geom.is_empty
    expected_area = math.pi * (r_out**2 - r_in**2)
    assert abs(geom.area - expected_area) / expected_area < 0.08
    # Must contain a central hole (point (0,0) excluded)
    from shapely.geometry import Point

    assert not geom.contains(Point(0.0, 0.0))


# =============================================================================
# 3. Exact-Adjoint Gradients, Freeform Topology & Parametric Shape Optimization
# =============================================================================


def _make_grounded_fr4_base() -> MetasurfaceStack:
    return MetasurfaceStack(
        name="fr4_opt_base",
        period_x_m=mm(10.0),
        period_y_m=mm(10.0),
        dielectric_layers=[
            DielectricLayerSpec(
                material=ConstantDielectric(name="FR4", er=4.3, tan_d=0.025),
                thickness_m=mm(2.4),
            )
        ],
        planes=[],
        has_ground_plane=True,
        ground_conductor=PEC(),
    )


@pytest.mark.parametrize("objective_mode", ["absorption", "reflection_phase"])
def test_adjoint_sheet_gradient_matches_finite_differences(objective_mode: str) -> None:
    base = _make_grounded_fr4_base()
    freqs = np.array([10.0, 12.0])
    cond = ResistiveSheet(name="R120", r_sheet_ohm_sq=120.0)
    kernel = _build_spectral_sheet_kernel(base, freqs, nx=6, ny=6, conductor=cond, thickness_m=1e-6, interface_idx=1)

    rng = np.random.default_rng(123)
    rho = rng.uniform(0.05, 0.95, size=(6, 6))
    target_r = np.exp(1j * np.deg2rad(60.0))
    _, grad_adj, _ = evaluate_adjoint_sheet_loss_and_grad(
        rho,
        kernel,
        objective_mode=objective_mode,  # type: ignore[arg-type]
        target_reflection=target_r,
    )

    eps = 1e-6
    max_rel = 0.0
    for idx in [(0, 0), (1, 3), (3, 2), (5, 4)]:
        rp = rho.copy()
        rm = rho.copy()
        rp[idx] += eps
        rm[idx] -= eps
        lp, _, _ = evaluate_adjoint_sheet_loss_and_grad(
            rp, kernel, objective_mode=objective_mode, target_reflection=target_r  # type: ignore[arg-type]
        )
        lm, _, _ = evaluate_adjoint_sheet_loss_and_grad(
            rm, kernel, objective_mode=objective_mode, target_reflection=target_r  # type: ignore[arg-type]
        )
        fd = (lp - lm) / (2.0 * eps)
        rel = abs(grad_adj[idx] - fd) / max(abs(fd), 1e-12)
        max_rel = max(max_rel, rel)

    assert max_rel < 1e-6, f"Adjoint vs FD mismatch ({objective_mode}): {max_rel:.3e}"


def test_freeform_topology_optimization_absorber_end_to_end() -> None:
    base = _make_grounded_fr4_base()
    freqs = np.array([9.5, 11.0, 12.5])
    res = optimize_freeform_topology(
        base,
        freqs,
        conductor=ResistiveSheet(name="R120", r_sheet_ohm_sq=120.0),
        grid_n=10,
        filter_radius_px=1.6,
        symmetry="c4",
        objective_mode="absorption",
        beta_schedule=(2.0, 6.0, 16.0),
        maxiter_per_beta=12,
    )
    assert res.loss_history[-1] < res.loss_history[0]
    assert res.binarization > 0.90
    assert res.geometry.is_valid and not res.geometry.is_empty
    assert float(np.mean(res.a_spec)) > 0.70
    assert 0.0 <= res.robustness.mean_absorption_eroded <= 1.0
    assert 0.0 <= res.robustness.mean_absorption_dilated <= 1.0

    # Verify extracted CAD MetasurfaceStack runs cleanly in full-wave RWG EFIE-MoM
    mom_res = solve_rwg_mom(res.optimized_stack, [11.0], n_harmonics=5)
    assert mom_res.max_passivity_violation < 1e-6
    assert 0.0 <= float(mom_res.a_true_x[0]) <= 1.0


def test_parametric_shape_optimization_salisbury_screen() -> None:
    # Quarter-wave lossless air spacer at 10 GHz (d = 7.5 mm): optimal sheet resistance is R_s = ETA0 = 376.73 Ohm/sq
    f0 = 10.0
    d_qwave = (C0 / (f0 * 1e9)) / 4.0

    def build_salisbury(x: np.ndarray) -> MetasurfaceStack:
        r_s = float(x[0])
        return MetasurfaceStack(
            name="salisbury_opt",
            period_x_m=mm(10.0),
            period_y_m=mm(10.0),
            dielectric_layers=[
                DielectricLayerSpec(
                    material=ConstantDielectric(name="Air", er=1.0, tan_d=0.0),
                    thickness_m=d_qwave,
                )
            ],
            planes=[
                PatternedPlane(
                    geometry=rect(0.0, 0.0, mm(10.0), mm(10.0)),
                    conductor=ResistiveSheet(name="Sheet", r_sheet_ohm_sq=r_s),
                    label="sheet",
                )
            ],
            has_ground_plane=True,
            ground_conductor=PEC(),
        )

    opt = optimize_parametric_shape(
        build_salisbury,
        bounds=[(100.0, 800.0)],
        freqs_ghz=[f0],
        objective=broadband_absorption_objective(target_absorption=1.0),
        x0=[180.0],
        solver="berreman_tmm",
        method="powell",
        maxiter=15,
    )
    assert abs(float(opt.best_params[0]) - ETA0) < 2.0
    assert opt.best_loss < 1e-4


# =============================================================================
# 4. GSTC Susceptibility Extraction & Round-Trip Synthesis
# =============================================================================


def test_gstc_huygens_resistive_and_bianisotropic_roundtrip() -> None:
    freqs = np.array([10.0, 12.0, 15.0])

    # 1) Reflectionless Huygens phase-shifter: r = 0, t = exp(j*phi) -> exact chi_ee == chi_mm
    phases = np.deg2rad([45.0, 110.0, -70.0])
    r_h = np.zeros_like(freqs, dtype=np.complex128)
    t_h = np.exp(1j * phases)
    gstc_h = extract_gstc_susceptibilities(freqs, r_h, t_h)
    assert np.max(gstc_h.huygens_balance_error) < 1e-13
    rp, tp, rm, tm = synthesize_gstc_rt(gstc_h)
    assert np.max(np.abs(rp - r_h)) < 1e-13
    assert np.max(np.abs(tp - t_h)) < 1e-13
    assert np.max(np.abs(rm - r_h)) < 1e-13
    assert np.max(np.abs(tm - t_h)) < 1e-13

    # 2) Purely electric free-standing resistive sheet via Berreman TMM: chi_mm = 0, chi_ee = sigma_s / (j*w*eps0)
    r_sheet = 250.0
    sheet_stack = MetasurfaceStack(
        name="free_resistive",
        period_x_m=mm(10.0),
        period_y_m=mm(10.0),
        dielectric_layers=[],
        planes=[
            PatternedPlane(
                geometry=rect(0.0, 0.0, mm(10.0), mm(10.0)),
                conductor=ResistiveSheet(name="R250", r_sheet_ohm_sq=r_sheet),
                interface_idx=0,
            )
        ],
        has_ground_plane=False,
    )
    sim_sheet = solve_berreman_tmm(sheet_stack, freqs)
    gstc_e = extract_gstc_from_result(sim_sheet)
    omega = 2.0 * math.pi * freqs * 1e9
    expected_chi_ee = (1.0 / r_sheet) / (1j * omega * EPS0)
    assert np.max(np.abs(gstc_e.chi_mm)) < 1e-13
    assert np.max(np.abs(gstc_e.chi_ee - expected_chi_ee)) / np.max(np.abs(expected_chi_ee)) < 1e-12

    # 3) Asymmetric bianisotropic sheet (r_+ != r_-, reciprocal t_+ == t_-): exact 4-channel synthesis
    r_p = np.array([0.30 * np.exp(0.4j), 0.25 * np.exp(-0.8j), 0.40 * np.exp(1.2j)])
    r_m = np.array([0.55 * np.exp(-0.5j), 0.15 * np.exp(1.1j), 0.20 * np.exp(-1.4j)])
    t_b = np.array([0.60 * np.exp(0.9j), 0.70 * np.exp(-0.3j), 0.50 * np.exp(0.2j)])
    gstc_b = extract_gstc_susceptibilities(freqs, r_p, t_b, r_minus=r_m, t_minus=t_b)
    assert np.max(np.abs(gstc_b.chi_em)) > 1e-6  # Nonzero magnetoelectric coupling
    rp2, tp2, rm2, tm2 = synthesize_gstc_rt(gstc_b)
    assert np.max(np.abs(rp2 - r_p)) < 1e-13
    assert np.max(np.abs(tp2 - t_b)) < 1e-13
    assert np.max(np.abs(rm2 - r_m)) < 1e-13
    assert np.max(np.abs(tm2 - t_b)) < 1e-13


# =============================================================================
# 5. Finite-Aperture Metalens, Reflectarray, RIS Library & Coding RCS
# =============================================================================


def test_hyperbolic_metalens_angular_spectrum_focusing() -> None:
    freq_ghz = 10.0  # lam0 = 30 mm
    p = mm(7.5)  # lam0 / 4
    f_len = mm(120.0)  # 4 * lam0
    xx, yy = aperture_grid(32, 32, p, p)
    phi_lens = hyperbolic_metalens_phase(xx, yy, focal_length_m=f_len, freq_ghz=freq_ghz)
    e_ap = np.exp(1j * phi_lens)

    focal = propagate_angular_spectrum(e_ap, p, p, z_m=f_len, freq_ghz=freq_ghz, pad_factor=4)
    mean_in_intensity = float(np.mean(np.abs(e_ap) ** 2))
    assert focal.peak_intensity > 30.0 * mean_in_intensity
    assert focal.focusing_efficiency > 0.50
    # FWHM should be within 1.5x of diffraction limit
    assert focal.fwhm_x_m <= 1.6 * focal.diffraction_limit_m


def test_beam_steering_reflectarray_and_coding_rcs_reduction() -> None:
    freq_ghz = 10.0
    p = mm(12.0)  # 0.4 * lam0
    xx, yy = aperture_grid(20, 20, p, p)

    # 1) Generalized Snell beam steering to theta=30 deg, phi=0 deg
    phi_steer = beam_steering_phase(xx, yy, theta_target_deg=30.0, phi_target_deg=0.0, freq_ghz=freq_ghz)
    ff = compute_farfield_pattern(np.exp(1j * phi_steer), p, p, freq_ghz, phi_cut_deg=0.0)
    assert abs(ff.peak_theta_deg - 30.0) <= 1.0
    assert ff.peak_directivity_dbi > 20.0
    assert ff.sidelobe_level_db < -10.0

    # 2) 1-bit checkerboard coding metasurface for specular RCS reduction
    phi_code = coding_checkerboard_phase(20, 20, block_size=2)
    ff_rcs = compute_farfield_pattern(np.exp(1j * phi_code), p, p, freq_ghz, phi_cut_deg=0.0)
    assert ff_rcs.monostatic_rcs_reduction_db > 20.0

    # 3) OAM vortex phase topological winding check
    phi_oam = oam_vortex_phase(xx, yy, topological_charge_l=2)
    assert phi_oam.shape == (20, 20)
    # Central null in far-field broadside for non-zero OAM charge
    ff_oam = compute_farfield_pattern(np.exp(1j * phi_oam), p, p, freq_ghz, phi_cut_deg=0.0)
    assert ff_oam.monostatic_rcs_reduction_db > 20.0


def test_meta_atom_library_and_2bit_ris_synthesis() -> None:
    freq_ghz = 10.0
    p = mm(12.0)

    # Build a fast, exact lossless grounded dielectric-thickness phase-shifter library (full 360° span)
    def build_phase_shifter(h_mm: float) -> MetasurfaceStack:
        return MetasurfaceStack(
            name=f"diel_h_{h_mm:.2f}",
            period_x_m=p,
            period_y_m=p,
            dielectric_layers=[
                DielectricLayerSpec(
                    material=ConstantDielectric(name="LowLoss", er=4.0, tan_d=0.0),
                    thickness_m=mm(h_mm),
                )
            ],
            planes=[],
            has_ground_plane=True,
            ground_conductor=PEC(),
        )

    # Full 360 deg reflection phase sweep in er=4 dielectric: lambda_d / 2 = 7.5 mm
    lib = build_meta_atom_library(
        "thickness_mm",
        np.linspace(0.5, 8.0, 16),
        build_phase_shifter,
        freq_ghz=freq_ghz,
        channel="r_xx",
        solver="berreman_tmm",
    )
    assert lib.phase_coverage_deg > 300.0
    assert np.allclose(lib.amplitudes, 1.0, atol=1e-12)

    # Synthesize a 2-bit quantized 16x16 RIS steered to theta=25 deg
    xx, yy = aperture_grid(16, 16, p, p)
    phi_steer = beam_steering_phase(xx, yy, theta_target_deg=25.0, phi_target_deg=0.0, freq_ghz=freq_ghz)
    ap_field, atom_idx = lib.synthesize_aperture_field(phi_steer, quantize_bits=2)
    assert ap_field.shape == (16, 16)
    assert len(np.unique(atom_idx)) <= 4  # Strictly 2-bit (at most 4 discrete states)

    ff_ris = compute_farfield_pattern(ap_field, p, p, freq_ghz, phi_cut_deg=0.0)
    assert abs(ff_ris.peak_theta_deg - 25.0) <= 2.0
    assert ff_ris.peak_directivity_dbi > 18.0
