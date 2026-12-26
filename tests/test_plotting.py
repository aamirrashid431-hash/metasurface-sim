"""Smoke tests for all IEEE/MDPI publication figure generators (PNG + vector PDF export)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from metasurface_sim.analysis import (
    compute_power_loss_breakdown,
    fit_rlc_equivalent_circuit,
    reconstruct_surface_currents,
    reconstruct_tangential_e_field,
    retrieve_effective_parameters,
)
from metasurface_sim.benchmark import cross_validate_solvers
from metasurface_sim.geometry.cad import mm
from metasurface_sim.geometry.presets import fresnel_slab, resistor_loaded_absorber, salisbury_screen
from metasurface_sim.plotting import (
    plot_cross_validation,
    plot_effective_parameters,
    plot_near_field_map,
    plot_parametric_heatmap,
    plot_power_loss_breakdown,
    plot_reflection_absorption,
    plot_rlc_fit,
    plot_surface_current_map,
)
from metasurface_sim.solvers.rwg_mom import solve_rwg_mom
from metasurface_sim.sweep import run_angular_sweep


def test_all_publication_plotters_render_png_and_pdf(tmp_path: Path) -> None:
    stack = resistor_loaded_absorber(r_ohm=150.0)
    freqs = np.linspace(6.0, 14.0, 9)
    res = solve_rwg_mom(stack, freqs, n_harmonics=5, h_max=mm(1.2), store_currents=True)

    # 1. Reflection & absorption (both PNG and vector PDF)
    p_png = tmp_path / "fig1.png"
    p_pdf = tmp_path / "fig1.pdf"
    fig, _ = plot_reflection_absorption(res, out_path=p_png, title="Resistor-Loaded Loop")
    plt.close(fig)
    fig, _ = plot_reflection_absorption(res, db_scale=True, out_path=p_pdf)
    plt.close(fig)
    assert p_png.stat().st_size > 5_000
    assert p_pdf.stat().st_size > 5_000

    # 2. Effective parameters (both grounded z_in and ungrounded 4-panel NRW)
    eff_g = retrieve_effective_parameters(res, thickness_m=stack.total_thickness_m)
    fig, _ = plot_effective_parameters(eff_g, out_path=tmp_path / "fig_zin.png")
    plt.close(fig)
    res_slab = solve_rwg_mom(fresnel_slab(), freqs, n_harmonics=2)
    eff_u = retrieve_effective_parameters(res_slab, thickness_m=mm(3.0))
    fig, _ = plot_effective_parameters(eff_u, out_path=tmp_path / "fig_nrw.png")
    plt.close(fig)

    # 3. Power-loss breakdown
    loss = compute_power_loss_breakdown(stack, res)
    fig, _ = plot_power_loss_breakdown(loss, out_path=tmp_path / "fig_loss.png")
    plt.close(fig)

    # 4. 2D surface current & near-field maps
    cmap = reconstruct_surface_currents(stack, res, freq_idx=4, plane_index=0)
    fig, _ = plot_surface_current_map(stack, cmap, res, out_path=tmp_path / "fig_js.png")
    plt.close(fig)
    emap = reconstruct_tangential_e_field(stack, res, freq_idx=4, grid_n=20)
    fig, _ = plot_near_field_map(stack, emap, out_path=tmp_path / "fig_et.png")
    plt.close(fig)

    # 5. RLC fit
    fit = fit_rlc_equivalent_circuit(stack, res, n_branches=1)
    fig, _ = plot_rlc_fit(fit, out_path=tmp_path / "fig_rlc.png")
    plt.close(fig)

    # 6. Parametric heatmap & cross-validation overlay
    sw = run_angular_sweep(salisbury_screen(10.0), [8.0, 10.0, 12.0], [0.0, 30.0, 60.0], solver="rcwa", solver_kwargs={"n_harmonics": 2})
    fig, _ = plot_parametric_heatmap(sw, metric="a_true_x", out_path=tmp_path / "fig_heat.png")
    plt.close(fig)

    cv = cross_validate_solvers(salisbury_screen(10.0), [8.0, 10.0, 12.0], solvers=["rwg_mom", "rcwa"], metric="a_true_x", solver_kwargs={"rcwa": {"n_harmonics": 2}, "rwg_mom": {"n_harmonics": 3}})
    fig, _ = plot_cross_validation(cv, out_path=tmp_path / "fig_cv.png")
    plt.close(fig)

    for fname in ("fig_zin.png", "fig_nrw.png", "fig_loss.png", "fig_js.png", "fig_et.png", "fig_rlc.png", "fig_heat.png", "fig_cv.png"):
        assert (tmp_path / fname).stat().st_size > 5_000
