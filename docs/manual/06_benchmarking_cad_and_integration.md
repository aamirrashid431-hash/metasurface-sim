# Chapter 6: Quantitative Benchmarking, CAD I/O, Figure 1 Tracer & Evaluator Integration

## 6.1 Quantitative Benchmarking & Publication Auditing (`metasurface_sim.benchmark`)

### Touchstone `.s2p` / `.s4p` I/O (CST Studio & Ansys HFSS Compatible)
`load_touchstone(path)` and `save_touchstone(result, path, fmt='RI'|'MA'|'DB')` implement full Touchstone 1.0 compliance (`Hz`, `kHz`, `MHz`, `GHz`; `RI`, `MA`, `DB`; comment stripping; multi-line `.s4p` row parsing):
- **2-port `.s2p` (Grounded Zmax Floquet port, 2 modes)**: `S11 = r_xx`, `S21 = r_yx`, `S12 = r_xy`, `S22 = r_yy`.
- **4-port `.s4p` (Ungrounded Zmax & Zmin Floquet ports)**: ports 1–2 = upper $(x, y)$, ports 3–4 = lower $(x, y)$.

### Digitized Paper Curve Auditing (`audit_claimed_absorption_curve`)
When evaluating a published article whose simulation files are unavailable, researchers digitize the claimed absorption curve from the paper's figure (e.g., via WebPlotDigitizer) into a 2-column CSV `(freq_ghz, value)`. `audit_claimed_absorption_curve` interpolates both `A_true` and naive `A_co` onto the digitized frequency points and computes RMSE, MAE, Max Error, Pearson $r$, and resonance peak shift $\Delta f_{\text{res}}$:
- Automatically flags **`DISCREPANCY DETECTED`** when $\max(\text{PCR}) > 0.25$, $\text{RMSE}(A_{\text{co}}) < 0.5\,\text{RMSE}(A_{\text{true}})$, and $\text{RMSE}(A_{\text{true}}) > 0.10$.
- Reports **`VERIFIED`** when $\text{RMSE}(A_{\text{true}}) \le 0.05$.

### Automated Convergence & Multi-Solver Cross-Validation
- **`run_convergence_study`**: Sweeps harmonic truncation order (`n_harmonics`) or 3D FEM tetrahedral size (`maxh_m`), recording DOF, runtime, $\Delta\text{RMSE}$, and $\Delta\text{Max}$ between consecutive steps.
- **`cross_validate_solvers`**: Runs any combination of `["rwg_mom", "rcwa", "fem"]` on the identical `MetasurfaceStack` and generates a pairwise Markdown validation table with pass/fail status.

---

## 6.2 Bidirectional CAD Geometry I/O (`metasurface_sim.io.cad_io`)

All three industry-standard 2D vector formats support **automatic even-odd hole carving** (inner loops automatically subtract from outer loops into valid Shapely polygons with holes):

| Format | Importer | Exporter | Typical Use Case |
|---|---|---|---|
| **DXF** (`ezdxf`) | `load_dxf_geometry(path, unit='mm', layer=None)` | `export_dxf(geom, path, unit='mm')` | CST Studio, Ansys HFSS, AutoCAD, PCB fabrication |
| **GDSII** (`gdstk`) | `load_gds_geometry(path, cell_name=None, layer=None)` | `export_gds(geom, path, unit_scale_m=1e-6)` | THz/optical photolithography & e-beam lithography |
| **SVG** (XML) | `load_svg_geometry(path, period_x_m, period_y_m)` | `export_svg(geom, path, period_x_m, period_y_m)` | Vector illustrations, Inkscape/Illustrator drawings |

---

## 6.3 Figure 1 Image-to-Geometry Tracer & Symmetry Analyzer (`image_tracer.py`)

When auditing a published paper that only provides a raster image of the unit cell (Figure 1), `trace_unit_cell_image` converts a cropped top-view PNG/JPG straight into a simulation-ready conformal Shapely geometry:

```python
traced = msim.trace_unit_cell_image(
    "figure1_unitcell.png",
    period_x_m=msim.mm(10.0),
    period_y_m=msim.mm(10.0),
    mode="hsv_gold",  # "auto" | "dark" | "light" | "hsv_gold"
)
traced.save_overlay_preview("overlay.png")
print(traced.symmetry.cross_pol_risk)  # "LOW", "MODERATE", or "HIGH"
```

### Internal Pipeline
1. **Foreground Segmentation**:
   - `auto`: Otsu bimodal thresholding on luminance with automatic background polarity detection from border pixels.
   - `dark` / `light`: Explicit Otsu dark-on-light or light-on-dark segmentation (or manual `threshold` in $[0, 1]$).
   - `hsv_gold`: Chromatic HSV/RGB filter specifically targeting metallic yellow/gold/copper patches drawn on green/blue/grey FR-4 or polyimide substrates (standard CST/HFSS rendering).
2. **Morphological Cleanup**: 3×3 binary opening + closing removes annotation dust without eroding corners.
3. **Exact Contour Hierarchy (`contourpy`)**: Compiled C++ marching squares (`FillType.OuterOffset`) extracts exact exterior boundaries and interior holes, followed by topology-preserving Douglas–Peucker simplification (`simplify_tol_ratio=0.005`) to eliminate pixel staircasing.
4. **Automated Geometric Symmetry & Cross-Pol Risk Analysis (`analyze_geometry_symmetry`)**: Computes Intersection-over-Union (IoU) under $90^\circ$ rotation ($C_4$), $x$-mirror, $y$-mirror, and $\pm 45^\circ$ diagonal mirrors:
   - **`HIGH` Risk**: Breaks both $x$ and $y$ mirror planes while preserving diagonal mirror symmetry ($\text{IoU}_{\text{diag}} \ge 0.85$)—the hallmark signature of reflective linear cross-polarizers (e.g., $45^\circ$ cut-wires, diagonal split-rings, L-shapes).
   - **`MODERATE` Risk**: Breaks both $x$ and $y$ mirror planes (general chiral / asymmetric cell).
   - **`LOW` Risk**: Preserves $x$ or $y$ mirror plane (zero normal-incidence cross-polarization guaranteed by symmetry).

---

## 6.4 Commercial EM Solver Exporters (`eda_export.py`)

For final archival verification or peer-review supplementary material, any `MetasurfaceStack` exports directly to commercial full-wave scripts:

- **CST Studio Suite VBA Macro (`export_cst_vba`)**: Generates a complete `.bas` macro defining dielectric/lossy-metal/ohmic-sheet materials, ground brick, multilayer dielectric bricks, arbitrary polygon `Extrude` + `Solid.Subtract` hole carving, `LumpedElement` SMD RLC ports, `unit cell` $x/y$ periodic boundaries, **2-mode Floquet Zmax port** (`SetNumberOfModes "Zmax", 2`), `FDSolver.Start`, and automatic `TOUCHSTONE` `.s2p`/`.s4p` export.
- **Ansys HFSS PyAEDT Script (`export_hfss_pyaedt`)**: Generates a standalone Python script (`ansys.aedt.core.Hfss`) creating the multilayer stack, arbitrary `create_polyline` sheets with `subtract` holes, `assign_perfecte_to_sheets` / `assign_impedance`, lattice boundary pairs, 2-mode `create_floquet_port`, interpolating frequency sweep, and `export_touchstone`.

---

## 6.5 Drop-In Integration with `metasurface-article-evaluator`

`metasurface-sim` integrates seamlessly as the high-fidelity full-wave verification engine inside [`metasurface-article-evaluator`](https://github.com/aamirrashid431-hash/metasurface-article-evaluator) (`meta_eval.simulator.metasurface_sim_backend`):

```bash
# Inside metasurface-article-evaluator:
pip install -e ../metasurface-sim

# Run Phase 2 verification using Conformal Periodic RWG EFIE-MoM (default when installed)
meta-eval simulate --preset zhou_2019_wrcm --backend metasurface_sim --out runs/zhou_rwg

# Or compare against the built-in rectangular-grid rooftop fallback
meta-eval simulate --preset zhou_2019_wrcm --backend builtin --out runs/zhou_rooftop
```

When `--backend auto` (default) is used, `meta-eval` automatically dispatches to `metasurface-sim`'s zero-staircasing RWG EFIE-MoM engine whenever installed, recording `"solver_backend": "metasurface_sim_rwg_mom"` in the simulation report JSON and verification plots while preserving 100% compatibility with Phase 3 LaTeX Comment drafting.
