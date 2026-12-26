"""Demo 04: Electrically Tunable Monolayer Graphene THz Metasurface Absorber.

Demonstrates:
  1. Kubo-formula graphene surface conductivity & impedance dispersion across 0.5-2.5 THz
  2. Parametric chemical-potential sweep mu_c in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7] eV
  3. 2D absorption tunability heatmap & resonance frequency blueshift tracking
  4. GDSII (.gds) layout export ready for THz photolithography/e-beam patterning
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import metasurface_sim as msim
from metasurface_sim.geometry.presets import graphene_thz_absorber

OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "assets" / "demos" / "demo_04"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 72)
    print("DEMO 04: Tunable Monolayer Graphene THz Metasurface (Kubo Formula)")
    print("=" * 72)

    # 1. Inspect Kubo surface impedance at 1.0 THz across Fermi levels
    for mu in [0.2, 0.5, 0.8]:
        g = msim.GrapheneKubo(mu_c_ev=mu, tau_ps=0.5, temperature_k=300.0)
        zs = g.surface_impedance(1000.0)
        print(f"  mu_c = {mu:.1f} eV @ 1.0 THz: Z_s = {zs.real:7.2f} {zs.imag:+7.2f}j Ohm/sq")

    # 2. Parametric mu_c sweep across 0.5 - 2.6 THz (500 - 2600 GHz)
    mu_vals = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    freqs_ghz = np.linspace(500.0, 2600.0, 29)
    sw = msim.run_parametric_sweep(
        builder=lambda mu: graphene_thz_absorber(mu_c_ev=mu, tau_ps=0.5),
        param_name="mu_c",
        param_unit="eV",
        param_values=mu_vals,
        freqs_ghz=freqs_ghz,
        solver="rwg_mom",
        solver_kwargs={"n_harmonics": 10},
    )
    peaks = sw.peak_frequencies("a_true_x")
    grid = sw.metric_grid("a_true_x")
    print("\n--- Graphene THz Absorption Peak vs. Chemical Potential ---")
    rows = []
    for i, mu in enumerate(mu_vals):
        pk_a = float(np.max(grid[i]))
        pk_f = float(peaks[i]) / 1000.0
        print(f"  mu_c = {mu:.1f} eV -> Peak A_true = {pk_a*100:5.1f}% @ {pk_f:.3f} THz")
        rows.append({"mu_c_ev": mu, "peak_a_true": round(pk_a, 4), "peak_freq_thz": round(pk_f, 4)})

    sw.save_csv(OUT_DIR / "graphene_mu_c_sweep.csv", metric="a_true_x")
    fig, _ = msim.plot_parametric_heatmap(sw, metric="a_true_x", out_path=OUT_DIR / "fig_graphene_tunability_heatmap.png")
    plt.close(fig)

    # 3. Export GDSII layout for microfabrication
    ref_stack = graphene_thz_absorber(mu_c_ev=0.5)
    msim.export_gds(ref_stack.planes[0].geometry, OUT_DIR / "graphene_patch_40um.gds", unit_scale_m=1e-6)

    (OUT_DIR / "metrics.json").write_text(json.dumps({"tuning_curve": rows}, indent=2), encoding="utf-8")
    print(f"\nSaved Demo 04 outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
