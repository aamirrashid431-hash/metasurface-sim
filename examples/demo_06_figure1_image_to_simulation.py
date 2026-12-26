"""Demo 06: Figure 1 Image-to-Simulation Workflow (Paper Screenshot -> Vector CAD -> RWG-MoM).

Demonstrates:
  1. Synthesizing a realistic CST-style Figure 1 unit-cell image (gold asymmetric split-ring on green FR-4)
  2. Automatic HSV-gold segmentation + contourpy marching squares vectorization (`trace_unit_cell_image`)
  3. Automated geometric symmetry & cross-polarization risk classification (`HIGH` risk detected!)
  4. Full-wave Conformal RWG EFIE-MoM simulation directly on the traced vector polygon
  5. Exporting side-by-side overlay preview, IEEE scattering/PCR figure, DXF, CST VBA, and HFSS PyAEDT
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import metasurface_sim as msim

OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "assets" / "demos" / "demo_06"


def _render_synthetic_figure1(path: Path) -> None:
    """Render a realistic CST-style Figure 1 PNG: gold 45-deg rotated split-ring on green FR-4."""
    n = 240
    arr = np.zeros((n, n, 3), dtype=np.uint8)
    arr[:, :] = (38, 128, 72)  # classic FR-4 green substrate

    xs = np.linspace(-5.0, 5.0, n)
    ys = np.linspace(5.0, -5.0, n)
    xx, yy = np.meshgrid(xs, ys)
    # Rotate coordinates by -45 deg to draw a 45-deg tilted split-ring
    u = (xx + yy) / np.sqrt(2.0)
    v = (-xx + yy) / np.sqrt(2.0)
    in_outer = (np.abs(u) <= 3.7) & (np.abs(v) <= 3.7)
    in_inner = (np.abs(u) <= 2.5) & (np.abs(v) <= 2.5)
    in_gap = (np.abs(u) <= 0.75) & (v >= 2.3) & (v <= 3.9)
    metal = in_outer & (~in_inner) & (~in_gap)
    arr[metal] = (232, 185, 42)  # gold/copper metallic patch
    Image.fromarray(arr).save(path)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 72)
    print("DEMO 06: Figure 1 Image-to-Geometry Tracer -> Full-Wave Simulation")
    print("=" * 72)

    fig1_path = OUT_DIR / "input_figure1_srr.png"
    _render_synthetic_figure1(fig1_path)

    # 1. Trace image into conformal Shapely geometry
    traced = msim.trace_unit_cell_image(fig1_path, msim.mm(10.0), msim.mm(10.0), mode="hsv_gold")
    traced.save_overlay_preview(OUT_DIR / "fig_traced_overlay.png")
    print(
        f"Traced: {traced.num_polygons} polygon(s), {traced.num_holes} hole(s), "
        f"fill={traced.fill_fraction*100:.1f}%"
    )
    print(
        f"Symmetry: C4_IoU={traced.symmetry.c4_iou:.3f}, "
        f"Mx_IoU={traced.symmetry.mirror_x_iou:.3f}, My_IoU={traced.symmetry.mirror_y_iou:.3f}, "
        f"Diag_IoU={max(traced.symmetry.mirror_diag_pos_iou, traced.symmetry.mirror_diag_neg_iou):.3f} "
        f"=> Cross-Pol Risk = {traced.symmetry.cross_pol_risk}"
    )

    # 2. Build MetasurfaceStack directly from traced geometry & simulate
    stack = msim.MetasurfaceStack(
        name="traced_figure1_srr",
        period_x_m=msim.mm(10.0),
        period_y_m=msim.mm(10.0),
        dielectric_layers=[
            msim.DielectricLayerSpec(
                material=msim.ConstantDielectric(name="FR-4", er=4.3, tan_d=0.025),
                thickness_m=msim.mm(2.0),
            )
        ],
        planes=[
            msim.PatternedPlane(
                geometry=traced.geometry,
                conductor=msim.LossyMetal(name="Copper", conductivity_s_m=5.8e7),
                thickness_m=msim.um(35.0),
                label="traced_copper",
            )
        ],
        has_ground_plane=True,
        ground_conductor=msim.LossyMetal(name="Copper", conductivity_s_m=5.8e7),
    )

    freqs = np.linspace(5.0, 16.0, 34)
    res = msim.solve_rwg_mom(stack, freqs, n_harmonics=10, h_max=msim.mm(1.0))
    print("Simulation:", json.dumps(res.summary_dict(), indent=2))

    fig, _ = msim.plot_reflection_absorption(
        res,
        pol="x",
        out_path=OUT_DIR / "fig_traced_simulation.png",
        title="Direct Full-Wave Simulation of Traced Figure 1 Split-Ring",
    )
    plt.close(fig)

    # 3. Export DXF, CST VBA, and HFSS PyAEDT from traced geometry
    msim.export_dxf(traced.geometry, OUT_DIR / "traced_srr.dxf", unit="mm")
    msim.export_cst_vba(stack, OUT_DIR / "traced_srr_cst.bas", f_min_ghz=5.0, f_max_ghz=16.0)
    msim.export_hfss_pyaedt(stack, OUT_DIR / "traced_srr_hfss.py", f_min_ghz=5.0, f_max_ghz=16.0)

    metrics = {
        "fill_fraction": round(traced.fill_fraction, 4),
        "symmetry": {
            "c4_iou": round(traced.symmetry.c4_iou, 3),
            "mirror_x_iou": round(traced.symmetry.mirror_x_iou, 3),
            "mirror_y_iou": round(traced.symmetry.mirror_y_iou, 3),
            "diag_iou": round(max(traced.symmetry.mirror_diag_pos_iou, traced.symmetry.mirror_diag_neg_iou), 3),
            "cross_pol_risk": traced.symmetry.cross_pol_risk,
        },
        "simulation": res.summary_dict(),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nSaved Demo 06 outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
