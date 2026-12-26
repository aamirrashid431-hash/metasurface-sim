"""Demo 02: Full Publication Discrepancy Audit — Zhou et al. (2019) Diagonal Split-Ring Benchmark.

Reproduces the classic absorber-vs-polarizer misidentification workflow:
  1. Conformal Periodic RWG EFIE-MoM simulation across 5-16 GHz (with stored surface currents)
  2. Side-by-side IEEE scattering/absorption figure exposing A_co (~94%) vs. A_true (~46%) & PCR (~91%)
  3. Automated WebPlotDigitizer CSV audit flagging omitted cross-polarization reflection
  4. Rozanov causal thickness check (true vs. co-pol only) & 2D surface current map at resonance
  5. Touchstone .s2p, CST Studio VBA (.bas), and Ansys HFSS PyAEDT (.py) verification exports
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import metasurface_sim as msim

OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "assets" / "demos" / "demo_02"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 72)
    print("DEMO 02: Publication Audit — Zhou et al. (2019) Cross-Pol Benchmark")
    print("=" * 72)

    stack = msim.get_preset("zhou_2019_wrcm").builder()
    freqs = np.linspace(5.0, 16.0, 45)
    res = msim.solve_rwg_mom(stack, freqs, n_harmonics=12, h_max=msim.mm(0.9), store_currents=True)
    print("Summary:", json.dumps(res.summary_dict(), indent=2))

    # 1. IEEE scattering & A_co vs A_true + PCR figure
    fig, _ = msim.plot_reflection_absorption(
        res,
        pol="x",
        out_path=OUT_DIR / "fig_zhou2019_scattering_pcr.png",
        title="Zhou 2019 Benchmark — Co-Only vs. True Absorption & PCR",
    )
    plt.close(fig)

    # 2. Simulate a digitized paper CSV that mistakenly plotted co-pol-only A_co = 1 - |R_xx|^2
    csv_path = OUT_DIR / "simulated_paper_claimed_curve.csv"
    rng = np.random.default_rng(42)
    claimed_curve = np.clip(res.a_co_x + rng.normal(0.0, 0.008, size=freqs.shape), 0.0, 1.0)
    np.savetxt(
        csv_path,
        np.column_stack([freqs, claimed_curve]),
        delimiter=",",
        header="freq_ghz,claimed_absorption",
        comments="",
        fmt="%.5f",
    )
    f_csv, v_csv = msim.load_digitized_csv(csv_path)
    audit = msim.audit_claimed_absorption_curve(res, f_csv, v_csv, pol="x")
    print("\nPaper Audit Verdict:\n ", audit.verdict)

    # 3. Rozanov bound (co-pol vs true total reflection)
    roz = msim.compute_rozanov_bound(res, actual_thickness_m=stack.total_thickness_m, pol="x")
    print("\nRozanov Bound:", json.dumps(roz.to_dict(), indent=2))

    # 4. 2D surface current map at peak PCR frequency
    peak_pcr_idx = int(np.argmax(res.pcr_x))
    cmap = msim.reconstruct_surface_currents(stack, res, freq_idx=peak_pcr_idx, plane_index=0, pol="x")
    fig, _ = msim.plot_surface_current_map(stack, cmap, res, out_path=OUT_DIR / "fig_zhou2019_surface_current.png")
    plt.close(fig)

    # 5. Export Touchstone .s2p, CST VBA, and HFSS PyAEDT
    msim.save_touchstone(res, OUT_DIR / "zhou_2019_wrcm.s2p", fmt="RI")
    msim.export_cst_vba(stack, OUT_DIR / "zhou_2019_wrcm_cst.bas", f_min_ghz=5.0, f_max_ghz=16.0)
    msim.export_hfss_pyaedt(stack, OUT_DIR / "zhou_2019_wrcm_hfss.py", f_min_ghz=5.0, f_max_ghz=16.0)

    metrics = {
        "summary": res.summary_dict(),
        "peak_pcr_freq_ghz": round(float(freqs[peak_pcr_idx]), 3),
        "audit_verdict": audit.verdict,
        "audit_rmse_vs_co": round(audit.cmp_vs_co.rmse, 4),
        "audit_rmse_vs_true": round(audit.cmp_vs_true.rmse, 4),
        "rozanov": roz.to_dict(),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nSaved Demo 02 outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
