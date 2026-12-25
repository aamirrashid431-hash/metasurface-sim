"""Tests for the Quantitative Benchmark Harness (Touchstone .s2p/.s4p, CSV audit, convergence, cross-validation)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from metasurface_sim.benchmark import (
    audit_claimed_absorption_curve,
    compare_curves,
    cross_validate_solvers,
    load_digitized_csv,
    load_touchstone,
    run_convergence_study,
    save_touchstone,
)
from metasurface_sim.geometry.presets import (
    fresnel_slab,
    salisbury_screen,
    symmetric_patch,
    zhou_2019_wrcm,
)
from metasurface_sim.solvers.fem_ngsolve import HAS_NGSOLVE
from metasurface_sim.solvers.rwg_mom import solve_rwg_mom


@pytest.mark.parametrize("fmt", ["RI", "MA", "DB"])
def test_touchstone_s2p_and_s4p_roundtrip(tmp_path: Path, fmt: str) -> None:
    # 2-port grounded round-trip
    res_g = solve_rwg_mom(zhou_2019_wrcm(), [8.0, 10.0, 12.0], n_harmonics=5)
    p2 = save_touchstone(res_g, tmp_path / f"zhou_{fmt}.s2p", fmt=fmt)  # type: ignore[arg-type]
    ts2 = load_touchstone(p2)
    j2 = ts2.to_jones_dict()
    np.testing.assert_allclose(ts2.freqs_ghz, res_g.freqs_ghz, atol=1e-6)
    np.testing.assert_allclose(j2["r_xx"], res_g.r_xx, atol=1e-5)
    np.testing.assert_allclose(j2["r_yx"], res_g.r_yx, atol=1e-5)
    np.testing.assert_allclose(j2["a_true_x"], res_g.a_true_x, atol=1e-5)

    # 4-port ungrounded round-trip
    res_u = solve_rwg_mom(fresnel_slab(), [8.0, 12.0], n_harmonics=3)
    p4 = save_touchstone(res_u, tmp_path / f"slab_{fmt}.s4p", fmt=fmt)  # type: ignore[arg-type]
    ts4 = load_touchstone(p4)
    j4 = ts4.to_jones_dict()
    np.testing.assert_allclose(j4["r_xx"], res_u.r_xx, atol=1e-5)
    np.testing.assert_allclose(j4["t_xx"], res_u.t_xx, atol=1e-5)


def test_digitized_csv_and_omitted_cross_pol_audit(tmp_path: Path) -> None:
    """Verify automated audit flags a paper whose claimed absorption matches naive A_co instead of A_true."""
    freqs = np.linspace(6.0, 15.0, 19)
    res_zhou = solve_rwg_mom(zhou_2019_wrcm(), freqs, n_harmonics=6)

    # Simulate a WebPlotDigitizer CSV digitized from a flawed paper that plotted naive A_co
    csv_path = tmp_path / "paper_fig.csv"
    lines = ["freq_ghz,absorption"] + [f"{f:.3f},{a:.4f}" for f, a in zip(freqs, res_zhou.a_co_x)]
    csv_path.write_text("\n".join(lines), encoding="utf-8")

    f_csv, v_csv = load_digitized_csv(csv_path)
    audit = audit_claimed_absorption_curve(res_zhou, f_csv, v_csv)
    assert audit.suspected_omitted_cross_pol is True
    assert audit.cmp_vs_co.rmse < 1e-3
    assert audit.cmp_vs_true.rmse > 0.15
    assert "DISCREPANCY DETECTED" in audit.verdict

    # Conversely, a paper reporting true physical absorption is VERIFIED
    audit_ok = audit_claimed_absorption_curve(res_zhou, freqs, res_zhou.a_true_x)
    assert audit_ok.suspected_omitted_cross_pol is False
    assert "VERIFIED" in audit_ok.verdict


def test_curve_comparison_metrics_and_peak_shift() -> None:
    f = np.linspace(5.0, 15.0, 101)
    v_ref = np.exp(-((f - 10.0) ** 2) / 0.5)
    v_sim = np.exp(-((f - 10.2) ** 2) / 0.5)
    cmp_res = compare_curves(f, v_sim, f, v_ref, tolerance_rmse=0.25)
    assert cmp_res.peak_freq_ref_ghz == pytest.approx(10.0)
    assert cmp_res.peak_freq_sim_ghz == pytest.approx(10.2)
    assert cmp_res.peak_shift_pct == pytest.approx(2.0, abs=0.05)
    assert cmp_res.pearson_r > 0.90


def test_convergence_study_and_3way_cross_validation() -> None:
    freqs = np.linspace(8.0, 12.0, 5)
    # Narrow split-ring gap converges smoothly as harmonics increase past P / gap_width
    conv = run_convergence_study(
        zhou_2019_wrcm(), freqs, solver="rwg_mom", metric="abs_rxx", param_values=[10, 14, 18], tolerance=0.06
    )
    assert len(conv.steps) == 3
    assert conv.steps[-1].delta_rmse_vs_prev is not None
    assert conv.steps[-1].delta_rmse_vs_prev < conv.steps[1].delta_rmse_vs_prev
    assert conv.converged is True

    solvers = ["rwg_mom", "rcwa", "fem"] if HAS_NGSOLVE else ["rwg_mom", "rcwa"]
    report = cross_validate_solvers(
        salisbury_screen(10.0),
        np.array([8.0, 10.0, 12.0]),
        solvers=solvers,  # type: ignore[arg-type]
        metric="a_true_x",
        tolerance_rmse=0.01,
        solver_kwargs={"rcwa": {"n_harmonics": 3}, "rwg_mom": {"n_harmonics": 4}},
    )
    assert report.all_passed is True
    md = report.to_markdown()
    assert "Cross-Solver Validation Report" in md
    assert "PASS" in md
