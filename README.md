# metasurface-sim (v2.1.0)

**Publication-grade multi-paradigm Python electromagnetic simulator, inverse design studio, and finite-aperture metalens/RIS engineering suite for microwave and terahertz metasurfaces.**

Built for independent verification, inverse design, and full-aperture modeling of metasurface absorbers, polarization converters, complementary slot/aperture FSS, all-dielectric Mie/grating structures, chiral/magneto-optical isolators, metalenses, and digital coding RIS (`exp(+j*omega*t)` convention throughout, strictly **MIT-licensed** with CPU + optional GPU support).

## Features (v2.1.0 — Complete Track A + Track B)

- **Multi-Paradigm Pluggable Solver Architecture (`metasurface_sim.backends` — 12 Registered Backends):**
  - Unified `SolverBackend` protocol, `BACKEND_REGISTRY`, smart auto-router (`cross_validate_solvers(..., solvers="auto")`), hardware detector (`msim doctor`), strict MIT/GPL license isolation guardrail, and automatic `exp(+j*omega*t) <-> exp(-i*omega*t)` `ConventionBridge`.
  - **6 Native / In-Process CPU Solvers:**
    1. **Conformal Periodic RWG EFIE-MoM** (`rwg_mom`): Numba-JIT triangle Fourier transforms + BLAS `ZGEMM` + multilayer Green's function + synchronized periodic-wall Steiner mesher + **arbitrary 2D Bravais lattices** (rectangular, hexagonal, oblique) + delta-gap lumped RLC/PIN/varactor ports + vertical vias + circular/square Floquet truncation + bi-directional (`top`/`bottom`) illumination.
    2. **Multilayer Aperture & Dual Slot MFIE-MoM** (`aperture_mfie`, `slot_mfie`): expands magnetic surface currents $\mathbf{M} = \mathbf{E}_t \times \hat{\mathbf{z}}$ strictly over perforated PEC apertures (5–20× fewer unknowns for narrow-slot chiral/Babinet metasurfaces; machine-precision duality with `rwg_mom`).
    3. **Exact Berreman 4×4 Full-Tensor TMM** (`berreman_tmm`): overflow-safe 4×4 Redheffer S-matrix cascade for arbitrary $3\times 3$ anisotropic, gyrotropic, magnetized graphene/InSb, and Pasteur chiral multilayer stacks.
    4. **Enhanced 2D / Anisotropic RCWA** (`rcwa`): Li's inverse Fourier factorization for patterned volumetric dielectrics, diagonal anisotropy, and Redheffer S-matrix cascade.
    5. **3D Volumetric Periodic $H(\text{curl})$ FEM** (`fem_ngsolve`, optional `pip install metasurface-sim[fem]`): NGSolve Nédélec edge elements on periodic 3D tetrahedral meshes.
  - **2D Periodic Ewald Green's Function** (`ewald_periodic_greens_2d`): exponentially convergent spatial–spectral Green's function for arbitrary 2D Bravais lattices.
  - **6 External / GPU / T-Matrix Solver Bridges & Offline Exporters (`msim export-solver`):**
    - **Meta `fmmax` Vector-FMM / RCWA** (`fmmax_rcwa`, MIT, JAX CPU + GPU): normal-vector FMM with JAX `vmap` batching and reverse-mode AD (`pip install metasurface-sim[jax]`).
    - **FDTDX 3D Differentiable FDTD** (`fdtdx_jax`, MIT, JAX multi-GPU): time-reversal AD 3D FDTD script exporter & backend.
    - **KIT `treams` T-Matrix / Mie Lattice** (`treams_tmatrix`, MIT, Python/Cython): vector spherical harmonics & Ewald lattice sums (`pip install metasurface-sim[tmatrix]`).
    - **AWS Palace 3D Periodic FEM** (`palace_fem`, Apache-2.0, CPU MPI + GPU CUDA/ROCm): periodic Gmsh `.geo` + `palace_config.json` (Floquet ports, lumped ports, AMR, AFS) + `port-floquet-S.csv` parser.
    - **openEMS 3D EC-FDTD** (`openems_fdtd`, strictly isolated GPLv3 subprocess): graded Yee mesh + lumped RLC + PEC/PMC unit-cell waveguide runner (open-source CST FIT counterpart).
    - **Meep 3D Bloch-Periodic FDTD** (`meep_fdtd`, strictly isolated GPLv2 subprocess): dispersive/oblique FDTD runner with automatic `exp(-i*omega*t)` → `exp(+j*omega*t)` conversion.
- **Inverse Design & Fabrication-Ready Topology Optimization Studio (`metasurface_sim.optimize`):**
  - **Differentiable Fabrication Filters (`filters.py`):** periodic conic density filter + exact VJP, mirror/C4/dihedral symmetry enforcement + VJP, tanh Heaviside projection + exact derivative, binarization metric, eroded/nominal/dilated robustness triplet, and `contourpy` → `Shapely` CAD polygon extraction (DXF/GDSII/CST/HFSS-ready).
  - **Exact-Adjoint 2D Freeform Topology Optimization (`optimize_freeform_topology`):** singularity-free spectral-sheet formulation with exact discrete adjoint gradients (verified to `<1e-7` vs. finite differences), $\beta$-continuation schedule, automatic CAD polygon extraction, and 3-way erosion/dilation robustness audit.
  - **Backend-Agnostic Parametric Shape Optimization (`optimize_parametric_shape`):** Powell / Nelder–Mead / Differential Evolution / L-BFGS-B over arbitrary `MetasurfaceStack` builders with multi-objective broadband absorption, PCR, and phase/amplitude losses.
- **Finite-Aperture Metasurface, GSTC, Metalens, Reflectarray & RIS Engine (`metasurface_sim.aperture`):**
  - **Exact GSTC Surface Susceptibility Extraction & Synthesis (`gstc.py`):** extracts $(\chi_{ee}, \chi_{mm}, \chi_{em}, \chi_{me})$ for symmetric/Huygens and full asymmetric bianisotropic sheets under $e^{+j\omega t}$ with exact analytical round-trip synthesis.
  - **Meta-Atom Phase/Amplitude Lookup Library (`library.py`):** sweeps unit-cell parameters into a reusable `MetaAtomLibrary` with continuous and $N$-bit digital coding RIS quantization.
  - **Angular-Spectrum Metalens & Far-Field Array Propagators (`propagator.py`):** hyperbolic metalens focusing (`propagate_angular_spectrum` with FWHM, Strehl/concentration, focusing efficiency), generalized Snell beam steering, OAM vortex beams, 1-bit/multi-bit checkerboard coding RCS reduction, and 2D $(u, v)$ far-field pattern / directivity / sidelobe reports.
- **Dispersive, Full-Tensor Anisotropic, Chiral, Gyrotropic & Tunable Material Library** (`metasurface_sim.materials`):
  - `ConstantDielectric`, causal `DjordjevicSarkarDielectric`, `AnisotropicDielectric`, `FullTensorDielectric` (arbitrary $3\times 3$ / Euler-rotated crystals), `ChiralDielectric`, `MagnetizedInSb`, `TabulatedDielectric`, `PEC`, `ResistiveSheet`, finite-thickness `LossyMetal`, `DrudeMetal`, Kubo `GrapheneKubo`, `MagnetizedGraphene` (Hall tensor $\sigma_{xy}$), `VO2Model`, `InSbModel`, `LumpedLoad`.
- **Quantitative Benchmark & Publication-Audit Harness** (`metasurface_sim.benchmark`):
  - CST/HFSS Touchstone `.s2p`/`.s4p` I/O (`RI`/`MA`/`DB`), WebPlotDigitizer CSV loader, RMSE / MAE / Pearson $r$ / resonance peak shift ($\Delta f_{\text{res}}$), automated $A_{\text{co}}$ vs. $A_{\text{true}}$ cross-pol omission audit, mesh/harmonic convergence studies, multi-solver cross-validation, and **23 built-in presets** (14 analytical/demo + 9 verified published microwave/THz metasurface articles).
- **Physical Post-Processing, Multipoles, Sweeps & IEEE/MDPI Figure Suite** (`analysis`, `sweep`, `plotting`):
  - NRW/Smith effective parameter retrieval, grating-lobe-aware Rozanov causal thickness bound, **exact Cartesian multipole decomposition** (`compute_multipole_decomposition`: ED, MD, Toroidal TD, ED+TD anapole, EQ, MQ), total cross-pol efficiency $\eta_{\text{CPC}} = |R_{\text{cr}}|^2$, reflection PER (dB), zero-cost `polarization_angle_sweep()`, `floquet_diffraction_angles()`, exact per-channel power-loss breakdown, 2D $\mathbf{J}_s$/$\mathbf{E}_t$ field maps, RLC equivalent-circuit fitting, 1D parametric & oblique angular sweeps, and 300 DPI / vector PDF IEEE figures.
- **CAD I/O, Figure 1 Image Tracer & Commercial EM Exporters** (`metasurface_sim.io`):
  - Bidirectional DXF (`ezdxf`), GDSII (`gdstk`), and SVG import/export with automatic hole preservation.
  - **Figure 1 Image-to-Geometry Tracer** (`trace_unit_cell_image`) + **CST Studio Suite VBA (`.bas`) & Ansys HFSS PyAEDT (`.py`) Exporters**.

## Quick Start

```bash
pip install -e ".[fem,cad,dev]"
# Optional MIT GPU / T-Matrix extras:
# pip install -e ".[jax,tmatrix]"
msim doctor
msim list-presets
msim run --preset rashid_2021_motl_chiral_vslot --solver aperture_mfie --n-freqs 41
msim run --preset zhou_2019_wrcm --solver rwg_mom --s2p-out zhou2019.s2p
msim cross-validate --preset all_dielectric_grating --solvers rcwa,fem --metric abs_rxx
msim export-solver --preset symmetric_patch --engine palace --out-dir outputs/palace_job
msim export-solver --preset all_dielectric_grating --engine fmmax --out-dir outputs/fmmax_job
msim export-solver --preset all_dielectric_grating --engine treams --out-dir outputs/treams_job
msim export-solver --preset resistor_loaded_absorber --engine openems --out-dir outputs/openems_job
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
