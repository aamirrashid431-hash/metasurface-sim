"""Validation tests for 1D parametric sweeps and oblique-incidence angular stability sweeps."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from metasurface_sim.geometry.cad import mm
from metasurface_sim.geometry.presets import fresnel_slab, graphene_thz_absorber, salisbury_screen
from metasurface_sim.sweep import run_angular_sweep, run_parametric_sweep


def test_parametric_sweep_graphene_mu_c_blueshift_and_csv(tmp_path: Path) -> None:
    freqs = np.linspace(600.0, 2600.0, 11)
    sw = run_parametric_sweep(
        builder=lambda mu_c: graphene_thz_absorber(mu_c_ev=mu_c),
        param_name="mu_c",
        param_unit="eV",
        param_values=[0.2, 0.4, 0.6],
        freqs_ghz=freqs,
        solver="rwg_mom",
        solver_kwargs={"n_harmonics": 6},
    )
    grid = sw.metric_grid("a_true_x")
    assert grid.shape == (3, 11)

    peaks = sw.peak_frequencies("a_true_x")
    assert peaks[2] > peaks[0]

    bw_list = sw.bandwidth_summary("a_true_x", threshold=0.50)
    assert len(bw_list) == 3
    assert all(item["max_val"] > 0.4 for item in bw_list)

    csv_out = sw.save_csv(tmp_path / "graphene_sweep.csv", metric="a_true_x")
    assert csv_out.exists()
    data = np.loadtxt(csv_out, delimiter=",", skiprows=1)
    assert data.shape == (11, 4)


def test_angular_stability_sweep_oblique_incidence() -> None:
    freqs = np.linspace(8.0, 12.0, 5)
    sw = run_angular_sweep(
        salisbury_screen(10.0),
        freqs,
        thetas_deg=[0.0, 30.0, 50.0],
        solver="rcwa",
        solver_kwargs={"n_harmonics": 2},
    )
    grid_tm = sw.metric_grid("a_true_x")
    grid_te = sw.metric_grid("a_true_y")
    assert grid_tm.shape == (3, 5)
    # Normal incidence (theta=0) has 100% absorption at 10 GHz (index 2); oblique degrades smoothly
    assert grid_tm[0, 2] > 0.999
    assert grid_tm[0, 2] > grid_tm[2, 2] > 0.5
    assert grid_te[0, 2] > grid_te[2, 2] > 0.5

    # Also test angular sweep on ungrounded Fresnel slab with rwg_mom
    sw_slab = run_angular_sweep(
        fresnel_slab(), [10.0], thetas_deg=[0.0, 45.0], solver="rwg_mom", solver_kwargs={"n_harmonics": 2}
    )
    assert abs(sw_slab.results[0].r_xx[0]) != abs(sw_slab.results[1].r_xx[0])
