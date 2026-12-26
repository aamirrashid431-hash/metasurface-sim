# metasurface-sim (v1.0.0)

**Publication-grade hybrid Python electromagnetic simulator for benchmarking periodic microwave and terahertz metasurfaces.**

Built for independent verification of published metasurface absorbers, polarization converters, all-dielectric Mie/grating structures, chiral/asymmetric transmitters, and tunable THz/microwave designs (`exp(+j*omega*t)` convention throughout).

## Features (Complete v1.0.0 — Milestones 1–4)

- **Three Independent Periodic EM Solvers (Shared `SimulationResult` API):**
  1. **Conformal Periodic RWG EFIE-MoM** (`solve_rwg_mom`): Numba-JIT closed-form triangle Fourier transforms + BLAS `ZGEMM` + exact multilayer spectral Green's function + native delta-gap lumped RLC/PIN/varactor ports + vertical vias + automatic relative-convergence harmonic selection.
  2. **Enhanced 2D / Anisotropic RCWA** (`solve_rcwa`): Li's inverse Fourier factorization rule for patterned volumetric dielectrics, full diagonal anisotropy $(\varepsilon_{xx}, \varepsilon_{yy}, \varepsilon_{zz})$, overflow-safe Redheffer Star Product S-matrix cascade, and exact zero-thickness sheet-admittance S-matrices.
  3. **3D Volumetric Periodic $H(\text{curl})$ FEM Cross-Validator** (`solve_fem_ngsolve`, optional `pip install metasurface-sim[fem]`): NGSolve Nédélec edge elements on true 3D periodic tetrahedral meshes with Bloch-shifted oblique incidence, extruded 3D `DielectricInclusion`s, PEC Dirichlet surfaces, and finite-impedance IBC sheets.
- **Dispersive, Anisotropic & Tunable Material Library** (`metasurface_sim.materials`):
  - `ConstantDielectric`, causal `DjordjevicSarkarDielectric`, `AnisotropicDielectric`, `TabulatedDielectric`, `PEC`, `ResistiveSheet`, finite-thickness `LossyMetal`, `DrudeMetal`, Kubo `GrapheneKubo`, `VO2Model`, `InSbModel`, `LumpedLoad`.
- **Quantitative Benchmark & Publication-Audit Harness** (`metasurface_sim.benchmark`):
  - CST/HFSS Touchstone `.s2p`/`.s4p` I/O (`RI`/`MA`/`DB`), WebPlotDigitizer CSV loader, RMSE / MAE / Pearson $r$ / resonance peak shift ($\Delta f_{\text{res}}$), automated $A_{\text{co}}$ vs. $A_{\text{true}}$ cross-pol omission audit, mesh/harmonic convergence studies, and multi-solver cross-validation reports.
- **Physical Post-Processing, Sweeps & IEEE/MDPI Figure Suite** (`analysis`, `sweep`, `plotting`):
  - NRW/Smith effective parameter retrieval ($z_{\text{eff}}, n_{\text{eff}}, \varepsilon_{\text{eff}}, \mu_{\text{eff}}$), Rozanov causal thickness bound, exact per-channel power-loss breakdown (sheets vs. lumped SMD resistors vs. dielectric/ground), 2D $\mathbf{J}_s$/$\mathbf{E}_t$ field maps, RLC equivalent-circuit fitting, 1D parametric & oblique angular sweeps, and 300 DPI / vector PDF IEEE figures.
- **CAD I/O, Figure 1 Image Tracer & Commercial EM Exporters** (`metasurface_sim.io`):
  - Bidirectional DXF (`ezdxf`), GDSII (`gdstk`), and SVG import/export with automatic hole preservation.
  - **Figure 1 Image-to-Geometry Tracer** (`trace_unit_cell_image`): converts cropped top-view paper figures (`auto`, `dark`, `light`, `hsv_gold`) via C++ marching squares (`contourpy`) directly into conformal Shapely polygons, automatically scores $C_4$ & $x/y$ mirror symmetry cross-pol risk, and runs full-wave RWG EFIE-MoM.
  - **CST Studio Suite VBA (`.bas`) & Ansys HFSS PyAEDT (`.py`) Exporters**: generates ready-to-run 2-mode Floquet verification scripts with automatic Touchstone export for any arbitrary `MetasurfaceStack`.

## Quick Start

```bash
pip install -e ".[fem,cad,dev]"
msim list-presets
msim run --preset zhou_2019_wrcm --solver rwg_mom --s2p-out zhou2019.s2p
msim cross-validate --preset all_dielectric_grating --solvers rcwa,fem --metric abs_rxx
msim analyze --preset resistor_loaded_absorber --out-dir outputs/resistor_study
msim sweep-angle --preset symmetric_patch --thetas 0,15,30,45,60 --out-dir outputs/angle_study
msim export-cad --preset zhou_2019_wrcm --out-dir outputs/zhou_cad
msim trace-image figure1_unitcell.png --px-mm 10 --mode hsv_gold --er 4.3 --thickness-mm 1.6 --out-dir outputs/traced
```

## License

MIT License — see [LICENSE](LICENSE).
