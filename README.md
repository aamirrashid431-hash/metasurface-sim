# metasurface-sim (v1.1.0)

**Publication-grade hybrid Python electromagnetic simulator for benchmarking periodic microwave and terahertz metasurfaces.**

Built for independent verification of published metasurface absorbers, polarization converters, all-dielectric Mie/grating structures, narrow-slot chiral/asymmetric transmitters, and tunable THz/microwave designs (`exp(+j*omega*t)` convention throughout).

## Features (v1.1.0 — Four Full-Wave Periodic EM Solvers + 23 Verified Presets)

- **Four Independent Periodic EM Solvers (Shared `SimulationResult` API):**
  1. **Conformal Periodic RWG EFIE-MoM** (`solve_rwg_mom`): Numba-JIT closed-form triangle Fourier transforms + BLAS `ZGEMM` + exact multilayer spectral Green's function + synchronized periodic-wall Steiner mesher + native delta-gap lumped RLC/PIN/varactor ports + vertical vias + circular/square Floquet truncation + bi-directional (`top`/`bottom`) illumination.
  2. **Multilayer Periodic Aperture MFIE-MoM** (`solve_aperture_mfie`, *new in v1.1.0*): Dual Schelkunoff equivalence solver discretizing magnetic surface currents $\mathbf{M} = \mathbf{E}_t \times \hat{\mathbf{z}}$ strictly inside narrow slot apertures with overflow-safe 2-port cavity admittance cascades — 10–20× fewer unknowns on slotted/chiral FSS screens with machine-precision ($\sim 10^{-14}$) Babinet duality and Lorentz reciprocity.
  3. **Enhanced 2D / Anisotropic RCWA** (`solve_rcwa`): Li's inverse Fourier factorization rule for patterned volumetric dielectrics, full diagonal anisotropy $(\varepsilon_{xx}, \varepsilon_{yy}, \varepsilon_{zz})$, overflow-safe Redheffer Star Product S-matrix cascade, and exact zero-thickness sheet-admittance S-matrices.
  4. **3D Volumetric Periodic $H(\text{curl})$ FEM Cross-Validator** (`solve_fem_ngsolve`, optional `pip install metasurface-sim[fem]`): NGSolve Nédélec edge elements on true 3D periodic tetrahedral meshes with Bloch-shifted oblique incidence, extruded 3D `DielectricInclusion`s, PEC Dirichlet surfaces, and finite-impedance IBC sheets.
- **Dispersive, Anisotropic & Tunable Material Library** (`metasurface_sim.materials`):
  - `ConstantDielectric`, causal `DjordjevicSarkarDielectric`, `AnisotropicDielectric`, `TabulatedDielectric`, `PEC`, `ResistiveSheet`, finite-thickness `LossyMetal` (including configurable `ground_thickness_m` for thin-film THz grounds), `DrudeMetal`, Kubo `GrapheneKubo`, `VO2Model`, `InSbModel`, `LumpedLoad`.
- **Quantitative Benchmark & Publication-Audit Harness** (`metasurface_sim.benchmark`):
  - CST/HFSS Touchstone `.s2p`/`.s4p` I/O (`RI`/`MA`/`DB`), WebPlotDigitizer CSV loader, RMSE / MAE / Pearson $r$ / resonance peak shift ($\Delta f_{\text{res}}$), automated $A_{\text{co}}$ vs. $A_{\text{true}}$ cross-pol omission audit, mesh/harmonic convergence studies, multi-solver cross-validation, and **23 built-in presets** (14 analytical/demo + 9 verified published microwave/THz metasurface articles).
- **Physical Post-Processing, Sweeps & IEEE/MDPI Figure Suite** (`analysis`, `sweep`, `plotting`):
  - NRW/Smith effective parameter retrieval ($z_{\text{eff}}, n_{\text{eff}}, \varepsilon_{\text{eff}}, \mu_{\text{eff}}$), grating-lobe-aware Rozanov causal thickness bound, total cross-pol efficiency $\eta_{\text{CPC}} = |R_{\text{cr}}|^2$, reflection PER (dB), zero-cost `polarization_angle_sweep()`, `floquet_diffraction_angles()`, exact per-channel power-loss breakdown, 2D $\mathbf{J}_s$/$\mathbf{E}_t$ field maps, RLC equivalent-circuit fitting, 1D parametric & oblique angular sweeps, and 300 DPI / vector PDF IEEE figures.
- **CAD I/O, Figure 1 Image Tracer & Commercial EM Exporters** (`metasurface_sim.io`):
  - Bidirectional DXF (`ezdxf`), GDSII (`gdstk`), and SVG import/export with automatic hole preservation.
  - **Figure 1 Image-to-Geometry Tracer** (`trace_unit_cell_image`): converts cropped top-view paper figures (`auto`, `dark`, `light`, `hsv_gold`) via C++ marching squares (`contourpy`) directly into conformal Shapely polygons, automatically scores $C_4$ & $x/y$ mirror symmetry cross-pol risk, and runs full-wave RWG EFIE-MoM.
  - **CST Studio Suite VBA (`.bas`) & Ansys HFSS PyAEDT (`.py`) Exporters**: generates ready-to-run 2-mode Floquet verification scripts with automatic Touchstone export for any arbitrary `MetasurfaceStack`.

## Quick Start

```bash
pip install -e ".[fem,cad,dev]"
msim list-presets
msim run --preset rashid_2021_motl_chiral_vslot --solver aperture_mfie --n-freqs 41
msim run --preset zhou_2019_wrcm --solver rwg_mom --s2p-out zhou2019.s2p
msim cross-validate --preset all_dielectric_grating --solvers rcwa,fem --metric abs_rxx
msim analyze --preset resistor_loaded_absorber --out-dir outputs/resistor_study
msim sweep-angle --preset symmetric_patch --thetas 0,15,30,45,60 --out-dir outputs/angle_study
msim export-cad --preset zhou_2019_wrcm --out-dir outputs/zhou_cad
msim trace-image figure1_unitcell.png --px-mm 10 --mode hsv_gold --er 4.3 --thickness-mm 1.6 --out-dir outputs/traced
```

## Documentation & Enterprise User Manual

A complete, production-grade **8-chapter Enterprise Technical Reference & User Manual** (covering full $e^{+j\omega t}$ electromagnetic theory, exact solver formulations, validation benchmarks, worked case studies, CAD/image workflows, CLI commands, Python API index, and troubleshooting) is included in [`docs/`](docs/):

- **Unified GitHub-Ready Manual:** [`docs/USER_MANUAL.md`](docs/USER_MANUAL.md)
- **Self-Contained Interactive HTML5 Manual (offline-capable, base64 figures, sidebar TOC, full-text search, KaTeX, Mermaid, print-to-PDF):** [`docs/USER_MANUAL.html`](docs/USER_MANUAL.html)
- **Modular Chapters (`docs/manual/`):**
  1. [Chapter 1 — Overview, Architecture & Installation](docs/manual/01_overview_and_installation.md)
  2. [Chapter 2 — Electromagnetic Conventions & Material Library](docs/manual/02_materials_theory_and_api.md)
  3. [Chapter 3 — Unit-Cell Geometry, Conformal Meshing & Lumped Ports](docs/manual/03_cad_and_conformal_meshing.md)
  4. [Chapter 4 — Full-Wave Electromagnetic Solvers (RWG EFIE-MoM, Aperture MFIE-MoM, Li-RCWA, 3D NGSolve FEM)](docs/manual/04_solvers_theory.md)
  5. [Chapter 5 — Post-Processing, Parametric Sweeps & Publication Figures](docs/manual/05_analysis_sweeps_and_plotting.md)
  6. [Chapter 6 — Benchmarking, CAD I/O, Figure-1 Tracing & Evaluator Integration](docs/manual/06_benchmarking_cad_and_integration.md)
  7. [Chapter 7 — End-to-End Worked Demos & Verified Case Studies](docs/manual/07_worked_demos_and_case_studies.md)
  8. [Chapter 8 — CLI Reference, Python API Index & Troubleshooting](docs/manual/08_cli_api_reference_and_troubleshooting.md)

### Runnable End-to-End Demos (`examples/`)

Every numerical benchmark and 300-DPI IEEE figure in the manual is generated directly from runnable scripts in [`examples/`](examples/):

| Demo Script | Topic & Verified Highlight |
|---|---|
| [`examples/demo_01_analytical_validation.py`](examples/demo_01_analytical_validation.py) | 3-way Salisbury screen (`RMSE = 0.0000`), free-standing sheet (`<1e-5`), FR-4 NRW retrieval (`3.75e-15`) |
| [`examples/demo_02_comment_article_audit.py`](examples/demo_02_comment_article_audit.py) | Zhou 2019 Comment-article audit: $A_{\text{co}}=92.6\%$ vs. $A_{\text{true}}=35.8\%$, $\text{PCR}=88.8\%$, `.s2p`/CST/HFSS export |
| [`examples/demo_03_resistor_loaded_absorber.py`](examples/demo_03_resistor_loaded_absorber.py) | Lumped SMD resistor absorber: exact energy balance ($1.11\times 10^{-15}$), Rozanov bound, RLC fit, $R_{\text{SMD}}$ sweep |
| [`examples/demo_04_graphene_thz_tunable.py`](examples/demo_04_graphene_thz_tunable.py) | Kubo monolayer graphene THz absorber ($\mu_c = 0.2\text{–}0.7\text{ eV}$, $0.875\text{–}1.25\text{ THz}$) + GDSII export |
| [`examples/demo_05_all_dielectric_3way_fem.py`](examples/demo_05_all_dielectric_3way_fem.py) | All-dielectric silicon Mie pillar array (`rcwa` vs. 3D `fem`, `RMSE = 0.0023`, $r = 1.0000$) & biaxial crystal |
| [`examples/demo_06_figure1_image_to_simulation.py`](examples/demo_06_figure1_image_to_simulation.py) | Raster Figure 1 PNG $\to$ traced CAD $\to$ symmetry risk (`HIGH`) $\to$ RWG EFIE-MoM ($\text{PCR} = 97.8\%$) |

Rebuild the unified Markdown & HTML5 manual anytime after editing chapters:

```bash
python docs/build_manual.py
```

## License

MIT License — see [LICENSE](LICENSE).
