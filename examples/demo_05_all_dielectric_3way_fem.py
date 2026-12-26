"""Demo 05: All-Dielectric Silicon Mie Pillar Array & Biaxial Crystal — Li-RCWA vs. 3D NGSolve FEM.

Demonstrates:
  1. Volumetric 3D DielectricInclusion modeling (er=11.7 silicon pillar array in air)
  2. Independent cross-validation of 2D Li-factorized RCWA against 3D Volumetric NGSolve H(curl) FEM
  3. Biaxial anisotropic dielectric slab birefringence (er_x=2.5, er_y=6.0, er_z=4.0) across RCWA & 3D FEM
  4. Publication-grade cross-validation overlay plot & Markdown report
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import metasurface_sim as msim

OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "assets" / "demos" / "demo_05"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 72)
    print("DEMO 05: All-Dielectric Mie Pillar & Biaxial Crystal — RCWA vs. 3D FEM")
    print("=" * 72)

    solvers = ["rcwa", "fem"] if msim.HAS_NGSOLVE else ["rcwa"]

    # 1. All-dielectric silicon pillar array (6 - 18 GHz)
    freqs_si = np.linspace(6.0, 18.0, 7)
    report_si = msim.cross_validate_solvers(
        msim.get_preset("all_dielectric_grating").builder(),
        freqs_si,
        solvers=solvers,  # type: ignore[arg-type]
        metric="abs_rxx",
        tolerance_rmse=0.02,
        solver_kwargs={
            "rcwa": {"n_harmonics": 4, "grid_n": 128},
            "fem": {"order": 2, "maxh_m": msim.mm(1.6), "air_height_m": msim.mm(6.0)},
        },
    )
    print("\n--- All-Dielectric Silicon Pillar Array (RCWA vs. 3D FEM) ---")
    print(report_si.to_markdown())
    fig, _ = msim.plot_cross_validation(report_si, out_path=OUT_DIR / "fig_silicon_pillar_rcwa_vs_fem.png")
    plt.close(fig)

    # 2. Biaxial anisotropic dielectric slab
    freqs_aniso = np.linspace(6.0, 16.0, 6)
    res_rcwa = msim.solve_rcwa(msim.get_preset("anisotropic_slab").builder(), freqs_aniso, n_harmonics=2)
    aniso_summary: dict[str, object] = {
        "rcwa_max_birefringence_dR": round(float(np.max(np.abs(res_rcwa.r_xx - res_rcwa.r_yy))), 5),
        "rcwa_max_cross_pol": float(np.max(np.abs(res_rcwa.r_xy))),
    }
    if msim.HAS_NGSOLVE:
        res_fem = msim.solve_fem_ngsolve(
            msim.get_preset("anisotropic_slab").builder(),
            freqs_aniso,
            order=2,
            maxh_m=msim.mm(2.0),
            air_height_m=msim.mm(4.5),
        )
        aniso_summary["rmse_rxx_rcwa_vs_fem"] = round(
            float(np.sqrt(np.mean(np.abs(res_rcwa.r_xx - res_fem.r_xx) ** 2))), 5
        )
        aniso_summary["rmse_ryy_rcwa_vs_fem"] = round(
            float(np.sqrt(np.mean(np.abs(res_rcwa.r_yy - res_fem.r_yy) ** 2))), 5
        )
    print("\n--- Biaxial Anisotropic Slab (er_x=2.5, er_y=6.0, er_z=4.0) ---")
    print(json.dumps(aniso_summary, indent=2))

    metrics = {
        "silicon_pillar_cv": [c.to_dict() for c in report_si.comparisons],
        "anisotropic_slab": aniso_summary,
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nSaved Demo 05 outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
