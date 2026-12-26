# metasurface-sim

**Publication-grade hybrid Python electromagnetic simulator for benchmarking periodic microwave and terahertz metasurfaces.**

Built for independent verification of published metasurface absorbers, polarization converters, all-dielectric Mie/grating structures, chiral/asymmetric transmitters, and tunable THz/microwave designs (`exp(+j*omega*t)` convention throughout).

## Features (Milestones 1–3)

- **Three Independent Periodic EM Solvers (Shared `SimulationResult` API):**
  1. **Conformal Periodic RWG EFIE-MoM** (`solve_rwg_mom`): Numba-JIT closed-form triangle Fourier transforms + BLAS `ZGEMM` + exact multilayer spectral Green's function + native delta-gap lumped RLC/PIN/varactor ports + vertical vias.
  2. **Enhanced 2D / Anisotropic RCWA** (`solve_rcwa`): Li's inverse Fourier factorization rule for patterned volumetric dielectrics, full diagonal anisotropy $(\varepsilon_{xx}, \varepsilon_{yy}, \varepsilon_{zz})$, overflow-safe Redheffer Star Product S-matrix cascade, and exact zero-thickness sheet-admittance S-matrices.
  3. **3D Volumetric Periodic $H(\text{curl})$ FEM Cross-Validator** (`solve_fem_ngsolve`, optional `pip install metasurface-sim[fem]`): NGSolve Nédélec edge elements on true 3D periodic tetrahedral meshes with Bloch-shifted oblique incidence, extruded 3D `DielectricInclusion`s, PEC Dirichlet surfaces, and finite-impedance IBC sheets.
- **Dispersive, Anisotropic & Tunable Material Library** (`metasurface_sim.materials`):
  - `ConstantDielectric`, causal `DjordjevicSarkarDielectric`, `AnisotropicDielectric`, `TabulatedDielectric`, `PEC`, `ResistiveSheet`, finite-thickness `LossyMetal`, `DrudeMetal`, Kubo `GrapheneKubo`, `VO2Model`, `InSbModel`, `LumpedLoad`.
- **Quantitative Benchmark & Publication-Audit Harness** (`metasurface_sim.benchmark`):
  - CST/HFSS Touchstone `.s2p`/`.s4p` I/O (`RI`/`MA`/`DB`), WebPlotDigitizer CSV loader, RMSE / MAE / Pearson $r$ / resonance peak shift ($\Delta f_{\text{res}}$), automated $A_{\text{co}}$ vs. $A_{\text{true}}$ cross-pol omission audit, mesh/harmonic convergence studies, and multi-solver cross-validation reports.
- **Physical Analysis, Sweeps & IEEE/MDPI Figure Suite** (`metasurface_sim.analysis`, `sweep`, `plotting`):
  - NRW/Smith effective parameter retrieval ($z_{\text{eff}}, n_{\text{eff}}, \varepsilon_{\text{eff}}, \mu_{\text{eff}}$) & grounded input impedance $Z_{\text{in}}/\eta_0$.
  - Rozanov causal thickness bound & efficiency (for both co-pol and true total reflection).
  - Exact per-channel power-loss breakdown (patterned metal/graphene/resistive sheets vs. lumped SMD resistors vs. dielectric/ground).
  - 2D surface current density $\mathbf{J}_s(x, y)$ & near-field $\mathbf{E}_t(x, y)$ reconstruction.
  - Multi-branch parallel series-RLC equivalent circuit extraction (`fit_rlc_equivalent_circuit`).
  - 1D parametric & oblique-incidence angular sweeps (`run_parametric_sweep`, `run_angular_sweep`) with resonance/bandwidth tracking.
  - 300 DPI / vector IEEE & MDPI publication-ready figures (`plot_reflection_absorption`, `plot_effective_parameters`, `plot_power_loss_breakdown`, `plot_surface_current_map`, `plot_parametric_heatmap`, `plot_rlc_fit`, `plot_cross_validation`).

## Quick Start

```bash
pip install -e ".[fem,dev]"
msim list-presets
msim run --preset zhou_2019_wrcm --solver rwg_mom --s2p-out zhou2019.s2p
msim cross-validate --preset all_dielectric_grating --solvers rcwa,fem --metric abs_rxx
msim analyze --preset resistor_loaded_absorber --out-dir outputs/resistor_study
msim sweep-angle --preset symmetric_patch --thetas 0,15,30,45,60 --out-dir outputs/angle_study
```

## License

MIT License — see [LICENSE](LICENSE).
