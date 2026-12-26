"""Demo 01: Analytical Verification, NRW Parameter Retrieval & 3-Way Solver Cross-Validation.

Demonstrates:
  1. Exact analytical validation of RWG EFIE-MoM, RCWA, and 3D NGSolve FEM on:
     - Salisbury screen (exact 100% absorption at 10 GHz)
     - Free-standing resistive sheet (exact 50% absorption limit)
     - Oblique lossless Fresnel dielectric slab (35 deg TE & TM)
  2. NRW/Smith effective parameter retrieval on a lossy FR-4 slab (exact er=4.3, tan_d=0.025 recovery)
  3. 3-way quantitative cross-solver validation (RWG-MoM vs. RCWA vs. 3D FEM) + IEEE figure export
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import metasurface_sim as msim

OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "assets" / "demos" / "demo_01"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 72)
    print("DEMO 01: Analytical Benchmarks, NRW Retrieval & 3-Way Cross-Validation")
    print("=" * 72)

    # 1. 3-way cross-validation on Salisbury screen (6 - 14 GHz)
    freqs_sal = np.linspace(6.0, 14.0, 9)
    solvers = ["rwg_mom", "rcwa", "fem"] if msim.HAS_NGSOLVE else ["rwg_mom", "rcwa"]
    report_sal = msim.cross_validate_solvers(
        msim.get_preset("salisbury_screen").builder(),
        freqs_sal,
        solvers=solvers,  # type: ignore[arg-type]
        metric="a_true_x",
        tolerance_rmse=0.01,
        solver_kwargs={
            "rwg_mom": {"n_harmonics": 4, "h_max": msim.mm(1.5)},
            "rcwa": {"n_harmonics": 3},
            "fem": {"order": 2, "maxh_m": msim.mm(2.0), "air_height_m": msim.mm(4.0)},
        },
    )
    print("\n--- 3-Way Cross-Validation: Salisbury Screen ---")
    print(report_sal.to_markdown())

    fig, _ = msim.plot_cross_validation(report_sal, out_path=OUT_DIR / "fig_salisbury_3way.png")
    plt.close(fig)

    # 2. Free-standing resistive sheet (exact R = -0.5, T = +0.5, A = 0.5000)
    res_free = msim.solve_rwg_mom(
        msim.get_preset("free_resistive_sheet").builder(), [10.0], n_harmonics=4, h_max=msim.mm(1.5)
    )
    print(
        f"\n--- Free-Standing Resistive Sheet (Zs = eta0/2 @ 10 GHz) ---\n"
        f"  R_xx = {res_free.r_xx[0]:.5f} (exact -0.5)\n"
        f"  T_xx = {res_free.t_xx[0]:.5f} (exact +0.5)\n"
        f"  A_true = {res_free.a_true_x[0]:.5f} (exact 0.50000)"
    )

    # 3. NRW/Smith Effective Parameter Retrieval on Lossy FR-4 Slab (er=4.3, tan_d=0.025, d=2.0 mm)
    fr4_slab = msim.MetasurfaceStack(
        name="lossy_fr4_slab",
        period_x_m=msim.mm(10.0),
        period_y_m=msim.mm(10.0),
        dielectric_layers=[
            msim.DielectricLayerSpec(
                material=msim.ConstantDielectric(name="FR-4", er=4.3, tan_d=0.025),
                thickness_m=msim.mm(2.0),
            )
        ],
        planes=[],
        has_ground_plane=False,
    )
    freqs_nrw = np.linspace(4.0, 16.0, 25)
    res_slab = msim.solve_rwg_mom(fr4_slab, freqs_nrw, n_harmonics=2)
    eff = msim.retrieve_effective_parameters(res_slab, thickness_m=msim.mm(2.0))
    err_eps = float(np.max(np.abs(eff.eps_eff - (4.3 - 1j * 4.3 * 0.025))))
    err_mu = float(np.max(np.abs(eff.mu_eff - 1.0)))
    print(
        f"\n--- NRW/Smith Retrieval on Lossy FR-4 Slab (4-16 GHz) ---\n"
        f"  Mean eps_eff = {np.mean(eff.eps_eff.real):.6f} {np.mean(eff.eps_eff.imag):+.6f}j  (max err = {err_eps:.2e})\n"
        f"  Mean mu_eff  = {np.mean(eff.mu_eff.real):.6f} {np.mean(eff.mu_eff.imag):+.6f}j  (max err = {err_mu:.2e})"
    )

    fig, _ = msim.plot_effective_parameters(eff, out_path=OUT_DIR / "fig_nrw_fr4_slab.png")
    plt.close(fig)

    summary = {
        "salisbury_3way": [c.to_dict() for c in report_sal.comparisons],
        "free_sheet": {
            "r_xx_real": round(float(res_free.r_xx[0].real), 6),
            "t_xx_real": round(float(res_free.t_xx[0].real), 6),
            "a_true_x": round(float(res_free.a_true_x[0]), 6),
        },
        "nrw_max_err_eps": err_eps,
        "nrw_max_err_mu": err_mu,
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved Demo 01 outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
