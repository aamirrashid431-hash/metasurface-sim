# Chapter 8: CLI Reference, Python API Reference & Troubleshooting Guide

## 8.1 Complete Command-Line Reference (`msim`)

Every capability of `metasurface-sim` is accessible from the terminal via the `msim` CLI (`metasurface_sim.cli:main`).

| Command | Key Options | Description & Example |
|---|---|---|
| `msim list-presets` | — | Lists all 23 built-in analytical, demo, and published benchmark presets with default bands. |
| `msim run` | `--preset`, `--solver [rwg_mom\|aperture_mfie\|rcwa\|fem]`, `--f-min`, `--f-max`, `--n-freqs`, `--theta`, `--phi`, `--harmonics`, `--h-max-mm`, `--out <.csv\|.json>`, `--s2p-out <.s2p\|.s4p>` | Runs a single full-wave sweep and prints summary metrics.<br/>`msim run --preset rashid_2021_motl_chiral_vslot --solver aperture_mfie` |
| `msim cross-validate` | `--preset`, `--solvers rwg_mom,aperture_mfie,rcwa,fem`, `--metric`, `--n-freqs`, `--theta`, `--tolerance` | Cross-validates multiple independent solvers on the same preset.<br/>`msim cross-validate --preset all_dielectric_grating --solvers rcwa,fem --metric abs_rxx` |
| `msim benchmark` | `--preset`, `--ref <file.s2p\|.s4p\|.csv>`, `--solver`, `--metric`, `--audit-absorption` | Compares simulation against CST/HFSS Touchstone or digitized paper CSV; `--audit-absorption` checks for omitted cross-pol.<br/>`msim benchmark --preset zhou_2019_wrcm --ref paper_fig.csv --audit-absorption` |
| `msim converge` | `--preset`, `--solver`, `--metric`, `--n-freqs` | Runs automated harmonic or mesh convergence sweep.<br/>`msim converge --preset zhou_2019_wrcm --solver rwg_mom` |
| `msim analyze` | `--preset`, `--f-min`, `--f-max`, `--n-freqs`, `--harmonics`, `--rlc-branches`, `--out-dir` | Runs full physics post-processing (NRW/impedance, grating-aware Rozanov, power-loss, $\mathbf{J}_s$ map, RLC fit) and saves IEEE PNGs + JSON.<br/>`msim analyze --preset resistor_loaded_absorber --out-dir out/resistor` |
| `msim sweep-angle` | `--preset`, `--thetas 0,15,30,45,60`, `--metric`, `--n-freqs`, `--out-dir` | Runs oblique-incidence angular stability sweep and saves heatmap + CSV.<br/>`msim sweep-angle --preset salisbury_screen --thetas 0,20,40,60 --out-dir out/angle` |
| `msim trace-image` | `<image_path>`, `--px-mm`, `--py-mm`, `--mode [auto\|dark\|light\|hsv_gold]`, `--er`, `--tan-d`, `--thickness-mm`, `--f-min`, `--f-max`, `--n-freqs`, `--out-dir` | Traces Figure 1 unit-cell PNG/JPG, checks symmetry risk, runs RWG-MoM, and exports overlay, DXF, CST VBA, HFSS PyAEDT, and IEEE figure.<br/>`msim trace-image fig1.png --px-mm 10 --mode hsv_gold --out-dir out/traced` |
| `msim export-cad` | `--preset`, `--out-dir` | Exports DXF, GDSII, SVG, CST Studio VBA (`.bas`), and HFSS PyAEDT (`.py`) for any preset.<br/>`msim export-cad --preset zhou_2019_wrcm --out-dir out/cad` |
| `msim material-info` | `<name>`, `--freq-ghz` | Displays complex $\varepsilon_r$ / $\tan\delta$ or $Z_s$ ($\Omega/\text{sq}$) for any built-in material.<br/>`msim material-info graphene --freq-ghz 1000` |

---

## 8.2 Top-Level Python API Index (`import metasurface_sim as msim`)

| Module | Exported Classes & Functions |
|---|---|
| `constants` | `C0`, `EPS0`, `MU0`, `ETA0`, `Y0` |
| `materials` | `DielectricMaterial`, `ConstantDielectric`, `DjordjevicSarkarDielectric`, `AnisotropicDielectric`, `TabulatedDielectric`, `ConductorMaterial`, `PEC`, `ResistiveSheet`, `LossyMetal`, `DrudeMetal`, `GrapheneKubo`, `VO2Model`, `InSbModel`, `LumpedLoad`, `get_standard_dielectric`, `get_standard_conductor` |
| `geometry.cad` | `mm`, `um`, `nm`, `rect`, `circle`, `ring`, `square_ring`, `split_ring`, `cross`, `l_shape`, `polygon`, `union`, `difference`, `LumpedPortSpec`, `ViaSpec`, `DielectricInclusion`, `DielectricLayerSpec`, `PatternedPlane`, `MetasurfaceStack` |
| `geometry.mesher` | `RWGMesh`, `LumpedPortBinding`, `mesh_patterned_plane` |
| `geometry.presets` | `PRESET_REGISTRY`, `get_preset`, `default_freq_grid` (23 presets, including 9 verified published microwave/THz benchmarks) |
| `solvers` | `compute_multilayer_greens`, `analytical_fresnel_slab`, `solve_rwg_mom`, `solve_aperture_mfie`, `solve_rcwa`, `solve_fem_ngsolve`, `HAS_NGSOLVE`, `SimulationResult`, `MultilayerSpectralData` |
| `benchmark` | `load_touchstone`, `save_touchstone`, `load_digitized_csv`, `extract_metric_series`, `compare_curves`, `audit_claimed_absorption_curve`, `run_convergence_study`, `cross_validate_solvers`, `TouchstoneData`, `CurveComparison`, `PaperAuditResult`, `ConvergenceReport`, `CrossValidationReport` |
| `analysis` | `retrieve_effective_parameters`, `compute_rozanov_bound`, `compute_power_loss_breakdown`, `reconstruct_surface_currents`, `reconstruct_tangential_e_field`, `fit_rlc_equivalent_circuit`, `EffectiveParameters`, `RozanovReport`, `PowerLossBreakdown`, `SurfaceCurrentMap`, `NearFieldMap`, `RLCBranch`, `RLCEquivalentCircuit` |
| `sweep` | `run_parametric_sweep`, `run_angular_sweep`, `ParametricSweepResult` |
| `plotting` | `apply_ieee_style`, `plot_reflection_absorption`, `plot_effective_parameters`, `plot_power_loss_breakdown`, `plot_surface_current_map`, `plot_near_field_map`, `plot_parametric_heatmap`, `plot_rlc_fit`, `plot_cross_validation` |
| `io` | `load_dxf_geometry`, `export_dxf`, `load_gds_geometry`, `export_gds`, `load_svg_geometry`, `export_svg`, `trace_unit_cell_image`, `analyze_geometry_symmetry`, `export_cst_vba`, `export_hfss_pyaedt`, `HAS_EZDXF`, `HAS_GDSTK`, `SymmetryAnalysis`, `TracedGeometryResult` |

---

## 8.3 Troubleshooting & Numerical Best Practices

| Symptom / Question | Root Cause | Recommended Remedy |
|---|---|---|
| **Unexpectedly high ohmic loss on low-loss copper in `rwg_mom`** | Under-resolved Floquet sum ($(2M+1)^2 \lesssim N_{\text{edges}}$) introduces near-null high-spatial-frequency currents regularized only by copper's tiny $R_s$. | Pass `n_harmonics=None` (default in v1.0.0) so `solve_rwg_mom` automatically enforces $(2M+1)^2 \ge 3 N_{\text{edges,max}}$, or run `msim converge` to verify $\Delta\text{RMSE} < 0.01$. |
| **Narrow split-ring gap resonance shifts slightly with `n_harmonics`** | Capacitive fringe fields across narrow gaps ($g \ll P$) contain spatial harmonics up to $|m| \sim P / g$. | Ensure $M \ge 1.5\,P / g$ (e.g., for $g = 0.8\text{ mm}$ in $P = 10\text{ mm}$, use $M = 16\text{–}20$). |
| **High-index silicon / $\text{TiO}_2$ dielectric array differs between RCWA and FEM** | Coarse 3D FEM tetrahedra inside high-$n$ inclusions ($\lambda_{\text{med}} = \lambda_0 / \sqrt{\varepsilon_r}$). | `fem_ngsolve.py` automatically refines `solid.maxh` inside inclusions with $\varepsilon_r > 4$; for very high frequencies ($f > 18\text{ GHz}$), reduce `maxh_m` to $\le \lambda_{\min} / (6\sqrt{\varepsilon_r})$ and increase `air_height_m` to $\ge 0.6 P$. |
| **Small ($\sim -35$ to $-40\text{ dB}$) residual cross-pol on a circular ring** | Unstructured Delaunay triangulation diagonals are not strictly $C_4$-symmetric. | Reduce `h_max` (e.g. `mm(0.5)` so at least 2–3 radial triangle layers span the ring width); cross-pol power converges quadratically as $O(h^2)$. |
| **Comparing against optics papers using $e^{-i\omega t}$** | Optics/FDTD tools (Lumerical, Meep, COMSOL RF optics) sometimes use $e^{-i\omega t}$, conjugating all complex quantities. | Conjugate complex $S$-parameters ($S_{ij}^*$) and flip signs of $\operatorname{Im}(\varepsilon_r)$ and $\operatorname{Im}(n_{\text{eff}})$ when converting between $e^{+j\omega t}$ and $e^{-i\omega t}$. |
| **NRW $n_{\text{eff}}$ jumps by $2\pi / (k_0 d)$ on thick slabs** | Lowest frequency starts above the first half-wave Fabry–Pérot thickness ($n' d > \lambda_{\max}/2$). | Either start `freqs_ghz` at a lower frequency where $n' k_0 d < \pi$, or pass explicit integer `branch_offset` to `retrieve_effective_parameters`. |
| **Wood's anomaly spike at $f = c_0 / P$ (normal) or $f = c_0 / (P(1+\sin\theta))$ (oblique)** | A higher-order Floquet mode transitions from evanescent to propagating ($k_{z0,m} = 0$). | `multilayer_green.py` and `rcwa.py` include causal regularization at $|k_{z0}| < 10^{-9}$; avoid placing a frequency sample at exact machine-precision $c_0 / P$, and always inspect `p_grating_ref` / `p_grating_trans` above cutoff. |
| **Oblique incidence Jones notation (`r_xx` vs `r_yy`)** | At $\theta > 0$, `r_xx` / `r_yy` represent power-normalized TM / TE polarizations aligned with the incidence plane $\phi$. | Both TM and TE are normalized to identical incident $z$-power $\frac{\cos\theta}{2\eta_0}$, so $|R_{\text{TM,TM}}|^2 + |R_{\text{TE,TM}}|^2 + |T_{\text{TM,TM}}|^2 + |T_{\text{TE,TM}}|^2 + P_{\text{grating}} + A_{\text{true}} = 1$ holds identically at every angle $(\theta, \phi)$. |
