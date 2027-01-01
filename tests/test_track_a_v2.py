"""Comprehensive verification tests for Track A (v2.0):
- Pluggable Backend Registry, MIT/GPL isolation guardrail, ConventionBridge & Analytical Gate
- BravaisLattice (rectangular, hexagonal, oblique) & Hexagonal RWG-MoM
- Full-Tensor Anisotropic, Chiral & Magneto-Optical (InSb, Graphene) Berreman 4x4 TMM
- 2D Periodic Ewald Green's Function invariance
- Dual Slot MFIE-MoM exact Babinet duality & dielectric backing
- Exact Cartesian Multipole Decomposition (ED, MD, TD, EQ, MQ)
- AWS Palace FEM, openEMS EC-FDTD & Meep FDTD exporters, parsers & CLI `doctor`
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from metasurface_sim import (
    BACKEND_REGISTRY,
    ETA0,
    PEC,
    BackendCapabilities,
    BravaisLattice,
    ChiralDielectric,
    ConstantDielectric,
    ConventionBridge,
    DielectricLayerSpec,
    FullTensorDielectric,
    LumpedLoad,
    LumpedPortSpec,
    MagnetizedGraphene,
    MagnetizedInSb,
    MetasurfaceStack,
    PatternedPlane,
    ResistiveSheet,
    analytical_fresnel_slab,
    circle,
    compute_multipole_decomposition,
    cross_validate_solvers,
    ewald_periodic_greens_2d,
    export_meep_script,
    export_openems_script,
    export_palace_project,
    mm,
    optimal_ewald_parameter,
    parse_meep_result_json,
    parse_openems_result_json,
    parse_palace_floquet_csv,
    rect,
    run_backend_analytical_gate,
    solve_berreman_tmm,
    solve_rcwa,
    solve_rwg_mom,
    solve_slot_mfie,
    um,
)
from metasurface_sim.cli import main as cli_main
from metasurface_sim.constants import ghz_to_k0


# =============================================================================
# 1. Plugin Registry, MIT License Guardrail & ConventionBridge
# =============================================================================


def test_license_guardrail_rejects_unisolated_gpl() -> None:
    with pytest.raises(ValueError, match="License guardrail violation"):
        BackendCapabilities(
            name="bad_gpl_backend",
            paradigm="fdtd",
            license="GPLv3",
            isolated_subprocess=False,
        )
    # Isolated GPL subprocess passes guardrail cleanly
    ok = BackendCapabilities(
        name="good_gpl_bridge",
        paradigm="fdtd",
        license="GPLv3",
        isolated_subprocess=True,
    )
    assert ok.isolated_subprocess is True


def test_convention_bridge_exact_conjugation() -> None:
    eps_plus = complex(4.3, -0.1075)
    eps_minus = ConventionBridge.to_backend(eps_plus, "exp_minus_iwt")
    assert eps_minus == complex(4.3, +0.1075)
    assert ConventionBridge.from_backend(eps_minus, "exp_minus_iwt") == eps_plus

    # Verify build_simulation_result conjugates exp(-i*w*t) scattering matrices accurately
    r_minus = np.array([0.2 + 0.3j, -0.4 - 0.1j])
    t_minus = np.array([0.5 - 0.2j, 0.3 + 0.4j])
    z = np.zeros(2, dtype=np.complex128)
    res = ConventionBridge.build_simulation_result(
        stack_name="conv_test",
        freqs_ghz=np.array([10.0, 12.0]),
        theta_deg=0.0,
        phi_deg=0.0,
        r_xx=r_minus, r_xy=z, r_yx=z, r_yy=r_minus,
        t_xx=t_minus, t_xy=z, t_yx=z, t_yy=t_minus,
        convention="exp_minus_iwt",
    )
    np.testing.assert_allclose(res.r_xx, np.conj(r_minus))
    np.testing.assert_allclose(res.t_xx, np.conj(t_minus))


def test_analytical_gate_passes_on_all_native_backends() -> None:
    for name in ("berreman_tmm", "rcwa", "rwg_mom"):
        backend = BACKEND_REGISTRY.get(name)
        kwargs = {"n_harmonics": 4} if name in ("rcwa", "rwg_mom") else {}
        checks = run_backend_analytical_gate(backend, **kwargs)
        assert all(c.passed for c in checks), f"Gate failed on {name}: {checks}"


def test_backend_doctor_and_auto_cross_validation() -> None:
    doc = BACKEND_REGISTRY.doctor()
    assert doc["hardware"]["cpu_count"] >= 1
    names = {b["name"] for b in doc["backends"]}
    assert {"rwg_mom", "slot_mfie", "rcwa", "berreman_tmm", "palace_fem", "openems_fdtd", "meep_fdtd"} <= names

    # All GPL backends must report isolated_subprocess=True
    for b in doc["backends"]:
        if b["license"] in ("GPLv2", "GPLv3"):
            assert b["isolated_subprocess"] is True

    # Auto cross-validation picks >= 2 orthogonal paradigms and passes
    d = ConstantDielectric(name="D", er=3.5, tan_d=0.02)
    slab = MetasurfaceStack("auto_slab", mm(5), mm(5), [DielectricLayerSpec(d, mm(1.5))], [], has_ground_plane=False)
    rep = cross_validate_solvers(slab, [8.0, 12.0], solvers="auto", metric="abs_rxx", tolerance_rmse=1e-3)
    assert len(rep.results) >= 2
    assert rep.all_passed


# =============================================================================
# 2. BravaisLattice & Non-Rectangular Periodic MoM
# =============================================================================


def test_bravais_lattice_orthogonality_and_grating_lobe() -> None:
    for lat in (
        BravaisLattice.rectangular(mm(10.0), mm(8.0)),
        BravaisLattice.hexagonal(mm(10.0)),
        BravaisLattice.oblique(mm(10.0), mm(9.0), 70.0),
    ):
        b1, b2 = lat.reciprocal_vectors()
        a1, a2 = lat.a1, lat.a2
        assert abs((a1[0] * b1[0] + a1[1] * b1[1]) - 2.0 * math.pi) < 1e-11
        assert abs(a1[0] * b2[0] + a1[1] * b2[1]) < 1e-11
        assert abs(a2[0] * b1[0] + a2[1] * b1[1]) < 1e-11
        assert abs((a2[0] * b2[0] + a2[1] * b2[1]) - 2.0 * math.pi) < 1e-11

    # Hexagonal lattice first grating lobe is 2/sqrt(3) times square lattice of same pitch a
    f_sq = BravaisLattice.rectangular(mm(10.0), mm(10.0)).first_grating_lobe_ghz()
    f_hex = BravaisLattice.hexagonal(mm(10.0)).first_grating_lobe_ghz()
    assert abs(f_hex / f_sq - 2.0 / math.sqrt(3.0)) < 1e-6


def test_hexagonal_lattice_rwg_mom_passivity() -> None:
    lat = BravaisLattice.hexagonal(mm(10.0))
    stack = MetasurfaceStack(
        "hex_disk",
        mm(10.0),
        mm(10.0),
        [DielectricLayerSpec(ConstantDielectric(name="FR4", er=4.3, tan_d=0.02), mm(1.6))],
        [PatternedPlane(circle(0.0, 0.0, mm(3.0)), PEC())],
        has_ground_plane=True,
        lattice=lat,
    )
    res = solve_rwg_mom(stack, [10.0, 14.0], n_harmonics=8, h_max=mm(1.2))
    assert res.max_passivity_violation < 1e-12
    assert np.all(res.a_true_x >= -1e-12) and np.all(res.a_true_x <= 1.0 + 1e-12)


# =============================================================================
# 3. Berreman 4x4 TMM (Anisotropic, Chiral & Gyrotropic Faraday)
# =============================================================================


def test_berreman_tmm_exact_fresnel_oblique_chiral_and_faraday() -> None:
    freqs = np.array([6.0, 10.0, 14.0])
    diel = ConstantDielectric(name="D", er=4.0, tan_d=0.02)
    slab = MetasurfaceStack("slab", mm(5), mm(5), [DielectricLayerSpec(diel, mm(2.0))], [], has_ground_plane=False)

    # 1) Exact match to textbook Fresnel
    r_b = solve_berreman_tmm(slab, freqs, theta_deg=30.0, phi_deg=0.0)
    for i, f in enumerate(freqs):
        r_te, t_te, r_tm, t_tm = analytical_fresnel_slab(float(f), mm(2.0), diel.eps_r(float(f)), theta_deg=30.0)
        assert abs(r_b.r_xx[i] - r_tm) < 1e-12
        assert abs(r_b.t_xx[i] - t_tm) < 1e-12
        assert abs(r_b.r_yy[i] - r_te) < 1e-12
        assert abs(r_b.t_yy[i] - t_te) < 1e-12

    # 2) Exact Pasteur chiral optical rotation: theta_rot = k0 * kappa * d
    kap = 0.15
    d_ch = mm(3.0)
    chiral_stack = MetasurfaceStack(
        "chiral", mm(5), mm(5), [DielectricLayerSpec(ChiralDielectric(er=1.0, mu=1.0, kappa=kap), d_ch)], [], has_ground_plane=False
    )
    r_ch = solve_berreman_tmm(chiral_stack, [10.0])
    rot_exact = ghz_to_k0(10.0) * kap * d_ch
    rot_sim = abs(math.atan2(abs(r_ch.t_yx[0]), abs(r_ch.t_xx[0])))
    assert abs(rot_sim - rot_exact) < 1e-12
    assert abs(r_ch.r_xx[0]) < 1e-12

    # 3) Tilted uniaxial crystal produces cross-pol while remaining reciprocal (r_xy == r_yx)
    tilted = FullTensorDielectric.from_euler_angles("TiltedQuartz", 2.2, 2.2, 4.5, alpha_deg=30.0, beta_deg=45.0)
    s_tilt = MetasurfaceStack("tilt", mm(5), mm(5), [DielectricLayerSpec(tilted, mm(2.0))], [], has_ground_plane=False)
    r_tilt = solve_berreman_tmm(s_tilt, [10.0])
    assert abs(r_tilt.t_xy[0]) > 1e-3
    assert abs(r_tilt.t_xy[0] - r_tilt.t_yx[0]) < 1e-12

    # 4) Nonreciprocal Faraday rotation in MagnetizedGraphene & MagnetizedInSb: t_xy = -t_yx != 0
    s_mg = MetasurfaceStack(
        "mgraph",
        um(50),
        um(50),
        [],
        [PatternedPlane(rect(0, 0, um(50), um(50)), MagnetizedGraphene(mu_c_ev=0.5, tau_ps=0.5, b0_tesla=2.0))],
        has_ground_plane=False,
    )
    r_mg = solve_berreman_tmm(s_mg, [1000.0])
    assert abs(r_mg.t_xy[0]) > 0.05
    assert abs(r_mg.t_xy[0] + r_mg.t_yx[0]) < 1e-12
    assert r_mg.max_passivity_violation < 1e-12

    s_insb = MetasurfaceStack(
        "mins", um(100), um(100), [DielectricLayerSpec(MagnetizedInSb(b0_tesla=0.8), um(50.0))], [], has_ground_plane=False
    )
    r_insb = solve_berreman_tmm(s_insb, [1000.0])
    assert abs(r_insb.t_yx[0]) > 0.02
    assert abs(r_insb.t_xy[0] + r_insb.t_yx[0]) < 1e-12
    assert r_insb.max_passivity_violation < 1e-12


# =============================================================================
# 4. 2D Periodic Ewald Green's Function & Dual Slot MFIE-MoM
# =============================================================================


def test_ewald_periodic_greens_parameter_invariance() -> None:
    for lat in (BravaisLattice.rectangular(mm(10), mm(8)), BravaisLattice.hexagonal(mm(10))):
        k = complex(ghz_to_k0(12.0), -0.05)
        e0 = optimal_ewald_parameter(lat, k)
        g1 = ewald_periodic_greens_2d(mm(2.1), mm(1.4), mm(0.4), k, 18.0, 12.0, lat, n_shells=5, ewald_param=e0)
        g2 = ewald_periodic_greens_2d(mm(2.1), mm(1.4), mm(0.4), k, 18.0, 12.0, lat, n_shells=5, ewald_param=1.35 * e0)
        assert abs(g1 - g2) / abs(g1) < 1e-12

        gs1 = ewald_periodic_greens_2d(0.0, 0.0, 0.0, k, 18.0, 12.0, lat, n_shells=5, ewald_param=e0, exclude_self=True)
        gs2 = ewald_periodic_greens_2d(0.0, 0.0, 0.0, k, 18.0, 12.0, lat, n_shells=5, ewald_param=1.35 * e0, exclude_self=True)
        assert abs(gs1 - gs2) / abs(gs1) < 1e-12


def test_slot_mfie_exact_babinet_duality() -> None:
    p = mm(10.0)
    geom = rect(0.0, 0.0, mm(6.0), mm(2.0))
    freqs = np.array([8.0, 14.0, 20.0])
    s_patch = MetasurfaceStack("patch", p, p, [], [PatternedPlane(geom, PEC())], has_ground_plane=False)
    s_slot = MetasurfaceStack("slot", p, p, [], [PatternedPlane(geom, PEC(), is_aperture=True)], has_ground_plane=False)

    r_p = solve_rwg_mom(s_patch, freqs, n_harmonics=10, h_max=mm(1.0), store_currents=True)
    r_s = solve_slot_mfie(s_slot, freqs, n_harmonics=10, h_max=mm(1.0))

    assert np.max(np.abs(r_s.t_xx + r_p.r_yy)) < 1e-12
    assert np.max(np.abs(r_s.r_xx + r_p.t_yy)) < 1e-12
    assert np.max(np.abs(r_s.t_yy + r_p.r_xx)) < 1e-12
    assert r_s.max_passivity_violation < 1e-12

    # Multipole decomposition sanity check on the same stored RWG currents
    mp = compute_multipole_decomposition(s_patch, r_p, pol="x")
    assert mp.dominant_channel(1) == "ED"
    assert np.all(mp.c_total > 0.0)
    assert mp.p_ed.shape == (3, 3) and mp.q_eq.shape == (3, 3, 3)


# =============================================================================
# 5. AWS Palace, openEMS & Meep Exporters, Parsers & CLI
# =============================================================================


def test_palace_openems_meep_exporters_and_parsers(tmp_path: Path) -> None:
    stack = MetasurfaceStack(
        "bridge_cell",
        mm(10.0),
        mm(10.0),
        [DielectricLayerSpec(ConstantDielectric(name="FR4", er=4.3, tan_d=0.025), mm(1.6))],
        [
            PatternedPlane(
                rect(0.0, 0.0, mm(6.0), mm(6.0)),
                PEC(),
                lumped_ports=[
                    LumpedPortSpec((-mm(0.5), 0.0), (mm(0.5), 0.0), LumpedLoad(r_ohm=100.0), label="R1")
                ],
            )
        ],
        has_ground_plane=True,
    )
    freqs = np.array([8.0, 10.0, 12.0])

    # 1) AWS Palace exporter + CSV parser
    p_dir = tmp_path / "palace"
    p_paths = export_palace_project(stack, freqs, p_dir, theta_deg=15.0, phi_deg=0.0, device="cpu")
    assert p_paths["geo"].exists() and p_paths["config"].exists()
    cfg = json.loads(p_paths["config"].read_text(encoding="utf-8"))
    assert cfg["Problem"]["Type"] == "Driven"
    assert cfg["Solver"]["Device"] == "CPU"
    assert len(cfg["Boundaries"]["Periodic"]["BoundaryPairs"]) == 2

    csv_mock = p_dir / "port-floquet-S.csv"
    csv_mock.write_text(
        "f (GHz), Re{S[1][1]}, Im{S[1][1]}, Re{S[2][1]}, Im{S[2][1]}, Re{S[1][2]}, Im{S[1][2]}, Re{S[2][2]}, Im{S[2][2]}\n"
        "8.0, -0.5, 0.1, 0.0, 0.0, 0.0, 0.0, -0.5, 0.1\n"
        "10.0, -0.1, 0.05, 0.0, 0.0, 0.0, 0.0, -0.1, 0.05\n",
        encoding="utf-8",
    )
    res_p = parse_palace_floquet_csv(csv_mock, stack_name="bridge_cell")
    assert res_p.freqs_ghz.shape == (2,)
    assert abs(res_p.r_xx[0] - complex(-0.5, 0.1)) < 1e-12

    # 2) openEMS isolated GPLv3 exporter (verify valid Python AST) + JSON parser
    o_dir = tmp_path / "openems"
    o_runner = export_openems_script(stack, freqs, o_dir)
    ast.parse(o_runner.read_text(encoding="utf-8"))
    o_res_json = o_dir / "openems_result.json"
    o_res_json.write_text(
        json.dumps(
            {
                "freqs_ghz": [8.0, 10.0],
                "r_xx_re": [-0.4, -0.2], "r_xx_im": [0.1, 0.05],
                "r_yy_re": [-0.4, -0.2], "r_yy_im": [0.1, 0.05],
            }
        ),
        encoding="utf-8",
    )
    res_o = parse_openems_result_json(o_res_json, stack_name="bridge_cell")
    assert abs(res_o.r_xx[0] - complex(-0.4, 0.1)) < 1e-12

    # 3) Meep isolated GPLv2 exporter (valid Python AST + exp(-i*w*t) conjugation check!)
    m_dir = tmp_path / "meep"
    m_runner = export_meep_script(stack, freqs, m_dir, theta_deg=20.0)
    ast.parse(m_runner.read_text(encoding="utf-8"))
    m_res_json = m_dir / "meep_result.json"
    m_res_json.write_text(
        json.dumps(
            {
                "freqs_ghz": [8.0, 10.0],
                "convention": "exp_minus_iwt",
                "r_xx_re": [-0.4, -0.2], "r_xx_im": [0.1, 0.05],
                "r_xy_re": [0.0, 0.0], "r_xy_im": [0.0, 0.0],
                "r_yx_re": [0.0, 0.0], "r_yx_im": [0.0, 0.0],
                "r_yy_re": [-0.4, -0.2], "r_yy_im": [0.1, 0.05],
                "t_xx_re": [0.0, 0.0], "t_xx_im": [0.0, 0.0],
                "t_xy_re": [0.0, 0.0], "t_xy_im": [0.0, 0.0],
                "t_yx_re": [0.0, 0.0], "t_yx_im": [0.0, 0.0],
                "t_yy_re": [0.0, 0.0], "t_yy_im": [0.0, 0.0],
            }
        ),
        encoding="utf-8",
    )
    res_m = parse_meep_result_json(m_res_json, stack_name="bridge_cell")
    # Must be conjugated from (-0.4 + 0.1j) in exp(-i*w*t) to (-0.4 - 0.1j) in canonical exp(+j*w*t)!
    assert abs(res_m.r_xx[0] - complex(-0.4, -0.1)) < 1e-12


def test_cli_doctor_and_export_solver(tmp_path: Path) -> None:
    runner = CliRunner()
    res_doc = runner.invoke(cli_main, ["doctor"])
    assert res_doc.exit_code == 0
    assert "berreman_tmm" in res_doc.output
    assert "palace_fem" in res_doc.output
    assert "openems_fdtd" in res_doc.output

    res_exp = runner.invoke(
        cli_main,
        ["export-solver", "--preset", "symmetric_patch", "--engine", "palace", "--out-dir", str(tmp_path / "p_cli")],
    )
    assert res_exp.exit_code == 0
    assert (tmp_path / "p_cli" / "palace_config.json").exists()
