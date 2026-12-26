"""Validation tests for DXF/GDSII/SVG CAD I/O, Figure 1 image tracer, and CST/HFSS exporters."""

from __future__ import annotations

import ast
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image, ImageDraw

from metasurface_sim.geometry.cad import DielectricLayerSpec, MetasurfaceStack, PatternedPlane, mm, rect, ring, split_ring
from metasurface_sim.geometry.presets import circular_ring, diagonal_cutwire, resistor_loaded_absorber, zhou_2019_wrcm
from metasurface_sim.io import (
    analyze_geometry_symmetry,
    export_cst_vba,
    export_dxf,
    export_gds,
    export_hfss_pyaedt,
    export_svg,
    load_dxf_geometry,
    load_gds_geometry,
    load_svg_geometry,
    trace_unit_cell_image,
)
from metasurface_sim.materials import PEC, ConstantDielectric
from metasurface_sim.solvers.rwg_mom import solve_rwg_mom


def test_dxf_gds_svg_roundtrip_with_holes_and_em_equivalence(tmp_path: Path) -> None:
    """Exporting and re-importing a ring with hole via DXF, GDSII, and SVG preserves exact area and EM response."""
    px, py = mm(10.0), mm(10.0)
    geom_orig = ring(0.0, 0.0, r_outer=mm(3.6), r_inner=mm(2.2), n_seg=32)

    # 1. DXF round-trip
    dxf_path = export_dxf(geom_orig, tmp_path / "ring.dxf", unit="mm")
    geom_dxf = load_dxf_geometry(dxf_path, unit="mm")
    assert geom_dxf.area == pytest.approx(geom_orig.area, rel=1e-4)

    # 2. GDSII round-trip
    gds_path = export_gds(geom_orig, tmp_path / "ring.gds", unit_scale_m=1e-6)
    geom_gds = load_gds_geometry(gds_path)
    assert geom_gds.area == pytest.approx(geom_orig.area, rel=1e-3)

    # 3. SVG round-trip
    svg_path = export_svg(geom_orig, tmp_path / "ring.svg", period_x_m=px, period_y_m=py)
    geom_svg = load_svg_geometry(svg_path, period_x_m=px, period_y_m=py)
    assert geom_svg.area == pytest.approx(geom_orig.area, rel=1e-3)

    # Verify EM response of reloaded DXF geometry matches original directly
    sub = DielectricLayerSpec(material=ConstantDielectric(name="FR4", er=4.3, tan_d=0.025), thickness_m=mm(1.6))
    s_orig = MetasurfaceStack("orig", px, py, [sub], [PatternedPlane(geom_orig, PEC())], has_ground_plane=True)
    s_dxf = MetasurfaceStack("dxf", px, py, [sub], [PatternedPlane(geom_dxf, PEC())], has_ground_plane=True)
    r1 = solve_rwg_mom(s_orig, [10.0], n_harmonics=6, h_max=mm(1.0))
    r2 = solve_rwg_mom(s_dxf, [10.0], n_harmonics=6, h_max=mm(1.0))
    assert abs(r1.r_xx[0] - r2.r_xx[0]) < 0.015
    assert abs(abs(r1.r_xx[0]) - abs(r2.r_xx[0])) < 0.005


def test_figure1_image_tracer_gold_cutwire_and_symmetric_ring(tmp_path: Path) -> None:
    """Trace synthetic Figure 1 images (gold 45-deg cut-wire on green FR-4 + square ring) and simulate directly."""
    # 1. Render synthetic CST-style Figure 1: golden 45-deg diagonal cut-wire on green FR-4 background
    img_cw = tmp_path / "fig1_cutwire.png"
    n_px = 200
    arr = np.zeros((n_px, n_px, 3), dtype=np.uint8)
    arr[:, :] = (40, 130, 75)  # green FR-4 substrate
    # Draw rotated 45-deg rectangle (length 8.4mm, width 1.6mm in 10mm cell) in gold (235, 190, 45)
    xs = np.linspace(-5.0, 5.0, n_px)
    ys = np.linspace(5.0, -5.0, n_px)
    xx, yy = np.meshgrid(xs, ys)
    u = (xx + yy) / np.sqrt(2.0)
    v = (-xx + yy) / np.sqrt(2.0)
    mask_gold = (np.abs(u) <= 4.2) & (np.abs(v) <= 0.8)
    arr[mask_gold] = (235, 190, 45)
    Image.fromarray(arr).save(img_cw)

    traced_cw = trace_unit_cell_image(img_cw, mm(10.0), mm(10.0), mode="hsv_gold")
    assert traced_cw.num_polygons == 1
    assert traced_cw.num_holes == 0
    assert traced_cw.symmetry.breaks_xy_mirror_symmetry is True
    assert traced_cw.symmetry.cross_pol_risk == "HIGH"

    preview_path = traced_cw.save_overlay_preview(tmp_path / "overlay_cw.png")
    assert preview_path.stat().st_size > 5_000

    # Simulate the traced Figure 1 geometry directly and confirm strong polarization conversion!
    stack_traced = MetasurfaceStack(
        name="traced_cutwire",
        period_x_m=mm(10.0),
        period_y_m=mm(10.0),
        dielectric_layers=[
            DielectricLayerSpec(material=ConstantDielectric(name="F4B", er=2.65, tan_d=0.0), thickness_m=mm(3.0))
        ],
        planes=[PatternedPlane(geometry=traced_cw.geometry, conductor=PEC())],
        has_ground_plane=True,
    )
    res_traced = solve_rwg_mom(stack_traced, np.linspace(9.0, 15.0, 7), n_harmonics=8, h_max=mm(1.2))
    assert float(np.max(res_traced.pcr_x)) > 0.70

    # 2. Render symmetric dark square ring with center hole on white background (auto Otsu mode)
    img_ring = tmp_path / "fig1_ring.png"
    im = Image.new("RGB", (200, 200), color=(255, 255, 255))
    draw = ImageDraw.Draw(im)
    draw.rectangle([30, 30, 170, 170], fill=(20, 20, 20))
    draw.rectangle([60, 60, 140, 140], fill=(255, 255, 255))
    im.save(img_ring)

    traced_ring = trace_unit_cell_image(img_ring, mm(10.0), mm(10.0), mode="auto")
    assert traced_ring.num_polygons == 1
    assert traced_ring.num_holes == 1
    assert traced_ring.symmetry.is_c4_symmetric is True
    assert traced_ring.symmetry.cross_pol_risk == "LOW"


def test_cst_vba_and_hfss_pyaedt_exporters(tmp_path: Path) -> None:
    """Verify CST VBA (.bas) and HFSS PyAEDT (.py) scripts are syntactically valid and contain key EM directives."""
    for stack in (zhou_2019_wrcm(), resistor_loaded_absorber(), circular_ring()):
        cst_file = export_cst_vba(stack, tmp_path / f"{stack.name}.bas", f_min_ghz=4.0, f_max_ghz=16.0)
        cst_txt = cst_file.read_text(encoding="utf-8")
        assert "Sub Main()" in cst_txt
        assert '.SetNumberOfModes "Zmax", 2' in cst_txt
        assert "FDSolver.Start" in cst_txt
        assert "TOUCHSTONE" in cst_txt
        if stack.name == "resistor_loaded_absorber":
            assert "With LumpedElement" in cst_txt
            assert "Solid.Subtract" in cst_txt

        hfss_file = export_hfss_pyaedt(stack, tmp_path / f"{stack.name}_hfss.py", f_min_ghz=4.0, f_max_ghz=16.0)
        hfss_txt = hfss_file.read_text(encoding="utf-8")
        # Generated PyAEDT script must parse cleanly as valid Python AST
        ast.parse(hfss_txt)
        assert "create_floquet_port" in hfss_txt
        assert "nummodes=2" in hfss_txt
        assert "export_touchstone" in hfss_txt
