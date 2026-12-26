"""Demo 03: Lumped SMD Resistor-Loaded Metasurface Absorber — Loss Breakdown, RLC Fit & R Sweep.

Demonstrates:
  1. Conformal delta-gap lumped-port modeling of 4 symmetric SMD chip resistors on a PEC square loop
  2. Exact per-channel power-loss breakdown proving 100% dissipation occurs in the SMD resistors
  3. Rozanov causal thickness efficiency calculation
  4. Nonlinear least-squares series-RLC equivalent-circuit extraction + IEEE magnitude/phase fit plot
  5. Parametric sweep over SMD resistance R in [0, 50, 100, 150, 250, 400] Ohm + 2D absorption heatmap
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import metasurface_sim as msim
from metasurface_sim.geometry.presets import resistor_loaded_absorber

OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "assets" / "demos" / "demo_03"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 72)
    print("DEMO 03: Lumped SMD Resistor-Loaded Absorber — Loss, RLC Fit & R Sweep")
    print("=" * 72)

    stack = resistor_loaded_absorber(r_ohm=150.0)
    freqs = np.linspace(4.0, 16.0, 37)
    res = msim.solve_rwg_mom(stack, freqs, n_harmonics=10, h_max=msim.mm(1.0), store_currents=True)

    # 1. Exact power-loss breakdown
    loss = msim.compute_power_loss_breakdown(stack, res, pol="x")
    max_diff = float(np.max(np.abs(loss.a_total - loss.a_lumped_sum)))
    print(
        f"Peak A_true = {np.max(res.a_true_x):.4f} | Peak A_lumped = {np.max(loss.a_lumped_sum):.4f} | "
        f"Max |A_true - A_lumped| = {max_diff:.4e}"
    )
    fig, _ = msim.plot_power_loss_breakdown(loss, out_path=OUT_DIR / "fig_resistor_power_loss.png")
    plt.close(fig)

    # 2. Rozanov causal thickness bound
    roz = msim.compute_rozanov_bound(res, actual_thickness_m=stack.total_thickness_m, pol="x")
    print("Rozanov:", json.dumps(roz.to_dict(), indent=2))

    # 3. Equivalent RLC circuit fit
    rlc = msim.fit_rlc_equivalent_circuit(stack, res, n_branches=1, pol="x")
    print("RLC Fit:", json.dumps(rlc.to_dict(), indent=2))
    fig, _ = msim.plot_rlc_fit(rlc, out_path=OUT_DIR / "fig_resistor_rlc_fit.png")
    plt.close(fig)

    # 4. Parametric sweep over SMD resistance R_ohm
    r_vals = [0.0, 50.0, 100.0, 150.0, 250.0, 400.0]
    sw = msim.run_parametric_sweep(
        builder=lambda r: resistor_loaded_absorber(r_ohm=r),
        param_name="R_SMD",
        param_unit="Ohm",
        param_values=r_vals,
        freqs_ghz=np.linspace(4.0, 16.0, 25),
        solver="rwg_mom",
        solver_kwargs={"n_harmonics": 8, "h_max": msim.mm(1.1)},
    )
    bw_table = sw.bandwidth_summary("a_true_x", threshold=0.90)
    print("\n--- >90% Absorption Bandwidth vs. SMD Resistance ---")
    for row in bw_table:
        print(
            f"  R = {row['param']:5.0f} Ohm | max A = {row['max_val']:.3f} @ {row['f_peak_ghz']:.2f} GHz | "
            f"BW_90 = {row['bw_ghz']:.2f} GHz (FBW = {row['fbw_pct']:.1f}%)"
        )

    sw.save_csv(OUT_DIR / "resistor_sweep_a_true.csv", metric="a_true_x")
    fig, _ = msim.plot_parametric_heatmap(sw, metric="a_true_x", out_path=OUT_DIR / "fig_resistor_r_sweep.png")
    plt.close(fig)

    metrics = {
        "summary": res.summary_dict(),
        "max_loss_balance_err": max_diff,
        "rozanov": roz.to_dict(),
        "rlc_fit": rlc.to_dict(),
        "bandwidth_vs_r": bw_table,
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nSaved Demo 03 outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
