# Chapter 7: End-to-End Worked Demos & Verified Case Studies

All six production case studies below are included as standalone runnable Python scripts in `examples/`. Every numerical table and figure in this chapter was generated directly by executing those scripts against `metasurface-sim v1.0.0`.

```bash
# Reproduce all 6 demos and regenerate every figure in this manual:
for s in examples/demo_0*.py; do python "$s"; done
```

---

## 7.1 Demo 01: Analytical Verification, NRW Retrieval & 3-Way Cross-Validation
**Script:** `examples/demo_01_analytical_validation.py`

Validates all three independent full-wave engines (`rwg_mom`, `rcwa`, `fem`) against exact closed-form electromagnetics:

| Benchmark | Metric | Analytical Truth | `metasurface-sim` Result | Error |
|---|---|---|---|---|
| **Salisbury Screen** ($Z_s=\eta_0, d=\lambda/4$ @ 10 GHz) | 3-way `rwg_mom` vs `rcwa` vs `fem` ($A_{\text{true}}$, 6–14 GHz) | $A(10\text{ GHz}) = 1.0000$ | All 3 pairs `RMSE = 0.0000`, $r = 1.0000$ | **$< 10^{-4}$** |
| **Free-Standing Resistive Sheet** ($Z_s=\eta_0/2$, ungrounded) | $(R_{xx},\; T_{xx},\; A_{\text{true}})$ | $(-0.5,\; +0.5,\; 0.5000)$ | $(-0.50000,\; +0.50000,\; 0.50000)$ | **$< 10^{-5}$** |
| **Lossy FR-4 Slab NRW Retrieval** ($d=2\text{ mm}$, 4–16 GHz) | $(\varepsilon_{\text{eff}},\; \mu_{\text{eff}})$ | $(4.3 - 0.1075j,\; 1.0 + 0j)$ | $(4.300000 - 0.107500j,\; 1.000000 + 0j)$ | **$3.75 \times 10^{-15}$** |

![Demo 01 — 3-Way Cross-Validation on Salisbury Screen](../assets/demos/demo_01/fig_salisbury_3way.png)

![Demo 01 — NRW/Smith Effective Parameter Retrieval on Lossy FR-4 Slab](../assets/demos/demo_01/fig_nrw_fr4_slab.png)

---

## 7.2 Demo 02: Full Publication Discrepancy Audit (Zhou et al., 2019)
**Script:** `examples/demo_02_comment_article_audit.py`

Demonstrates the complete peer-review / Comment-article verification workflow on an asymmetric diagonal-mirror split-ring resonator on 2.0 mm FR-4 (45 frequencies solved in **0.51 s**, passivity violation `0.0`, reciprocity error $4.1 \times 10^{-15}$):

- **Peak Co-Pol-Only Apparent Absorption ($A_{\text{co}}$):** **92.6%**
- **Peak True Physical Absorption ($A_{\text{true}}$):** **35.8%** (a **56.8 percentage-point** discrepancy!)
- **Peak Polarization Conversion Ratio (PCR):** **88.8%**
- **Automated Digitized-CSV Paper Audit Output:**
  > `DISCREPANCY DETECTED: Paper curve matches co-pol-only A_co (RMSE=0.006) far closer than true physical absorption A_true (RMSE=0.162); max PCR=0.89 indicates omitted cross-polarization reflection.`
- **Rozanov Causal Bound:** True $d_{\min} = 0.0785\text{ mm}$ ($\eta = 3.9\%$) vs. spuriously inflated co-pol $d_{\min,\text{co}} = 0.2469\text{ mm}$ ($\eta_{\text{co}} = 12.4\%$).
- Automatically exports `zhou_2019_wrcm.s2p`, `zhou_2019_wrcm_cst.bas`, and `zhou_2019_wrcm_hfss.py`.

![Demo 02 — Zhou 2019 Co-Only vs. True Absorption & PCR](../assets/demos/demo_02/fig_zhou2019_scattering_pcr.png)

![Demo 02 — Zhou 2019 Reconstructed 2D Surface Current Density at Peak PCR](../assets/demos/demo_02/fig_zhou2019_surface_current.png)

---

## 7.3 Demo 03: Lumped SMD Resistor-Loaded Absorber — Power Loss, RLC Fit & Resistance Sweep
**Script:** `examples/demo_03_resistor_loaded_absorber.py`

Models a lossless PEC square loop over 3.5 mm lossless foam ($\varepsilon_r = 1.05, \tan\delta = 0$) loaded with four symmetric delta-gap SMD resistors:

- **Exact Energy Accounting (`compute_power_loss_breakdown`)**:
  - Peak $A_{\text{true}} = \mathbf{0.9977}$ | Peak $A_{\text{lumped}} = \mathbf{0.9977}$ | $\max |A_{\text{true}} - A_{\text{lumped}}| = \mathbf{1.11 \times 10^{-15}}$ (proving 100.000% of incident power is dissipated cleanly inside the four SMD resistors, with zero unphysical dielectric/PEC loss!).
- **Rozanov Efficiency**: $d_{\min} = 1.575\text{ mm}$ vs. $d_{\text{actual}} = 3.50\text{ mm}$ ($\eta_{\text{Rozanov}} = 45.0\% \le 100\%$).
- **Extracted Series-RLC Equivalent Circuit**: $R = 198.98\ \Omega$, $L = 2.562\text{ nH}$, $C = 0.0358\text{ pF}$ (**magnitude RMSE = `0.00965`**, complex RMSE = `0.01208`).
- **Parametric Optimization of SMD Resistance $R_{\text{SMD}}$:**

| $R_{\text{SMD}}$ ($\Omega$) | Peak $A_{\text{true}}$ | Peak Freq (GHz) | $>90\%$ BW (GHz) | Fractional BW (%) |
|---:|---:|---:|---:|---:|
| 0 (shorted PEC) | 0.000 | 12.50 | 0.00 | 0.0% |
| 50 | 0.796 | 10.50 | 0.00 | 0.0% |
| 100 | 0.965 | 11.00 | 2.50 | 22.2% |
| **150 (optimal)** | **0.994** | **11.50** | **5.00** | **40.0%** |
| 250 | 0.993 | 14.00 | 5.00 | 37.0% |
| 400 | 0.943 | 15.50 | 2.50 | 16.9% |

![Demo 03 — Exact Per-Channel Power-Loss Breakdown](../assets/demos/demo_03/fig_resistor_power_loss.png)

![Demo 03 — Full-Wave vs. Fitted Series-RLC Equivalent Circuit](../assets/demos/demo_03/fig_resistor_rlc_fit.png)

![Demo 03 — 2D Parametric Sweep Heatmap of Absorption vs. SMD Resistance](../assets/demos/demo_03/fig_resistor_r_sweep.png)

---

## 7.4 Demo 04: Electrically Tunable Monolayer Graphene THz Absorber
**Script:** `examples/demo_04_graphene_thz_tunable.py`

Simulates a $26\ \mu\text{m}$ monolayer graphene square patch ($P = 40\ \mu\text{m}$) on $22\ \mu\text{m}$ polyimide ($\varepsilon_r = 3.5, \tan\delta = 0.005$) over gold ground across $0.5\text{–}2.6\text{ THz}$ using the Kubo conductivity model ($\tau = 0.5\text{ ps}, T = 300\text{ K}$) and exports a fabrication-ready GDSII layout (`graphene_patch_40um.gds`):

| Chemical Potential $\mu_c$ (eV) | Peak $A_{\text{true}}$ (%) | Resonance Frequency (THz) |
|---:|---:|---:|
| 0.2 | 66.1% | 0.875 |
| 0.3 | 92.1% | 0.950 |
| **0.4** | **97.9%** | **1.025** |
| 0.5 | 96.6% | 1.100 |
| 0.6 | 90.8% | 1.175 |
| 0.7 | 82.1% | 1.250 |

![Demo 04 — Graphene THz Absorption Tunability Heatmap vs. Fermi Level](../assets/demos/demo_04/fig_graphene_tunability_heatmap.png)

---

## 7.5 Demo 05: All-Dielectric Silicon Mie Pillar Array & Biaxial Crystal (RCWA vs. 3D FEM)
**Script:** `examples/demo_05_all_dielectric_3way_fem.py`

Cross-validates two completely independent volumetric Maxwell formulations—**2D Li-factorized RCWA** (`81` harmonics, **0.60 s**) and **3D Volumetric NGSolve Order-2 $H(\text{curl})$ FEM** (`37,320` DOFs, local $1/\sqrt{\varepsilon_r}$ mesh refinement)—on a high-index silicon ($\varepsilon_r = 11.7$) square pillar array (`5×5×3.5 mm` in `10 mm` period) and a biaxial anisotropic crystal ($\varepsilon_x = 2.5, \varepsilon_y = 6.0, \varepsilon_z = 4.0$):

- **Silicon Mie Pillar Array (`rcwa` vs. `fem` across 6–18 GHz):**
  - **`RMSE(|R_xx|) = 0.0023` (0.23%!)**, **`Max Abs Error = 0.0028`**, **`Pearson r = 1.0000`**, **`Peak Shift = 0.00%`**, **PASS**.
- **Biaxial Anisotropic Crystal (`rcwa` vs. `fem` across 6–16 GHz):**
  - Maximum birefringence $|R_{xx} - R_{yy}| = 0.436$, zero cross-pol ($0.0$), `RMSE(R_xx) = 0.00115`, `RMSE(R_yy) = 0.01625`.

![Demo 05 — All-Dielectric Silicon Mie Pillar Array: 2D Li-RCWA vs. 3D Volumetric NGSolve FEM](../assets/demos/demo_05/fig_silicon_pillar_rcwa_vs_fem.png)

---

## 7.6 Demo 06: Figure 1 Image-to-Simulation Workflow
**Script:** `examples/demo_06_figure1_image_to_simulation.py`

Demonstrates going from a **raw raster PNG of a paper's Figure 1** (golden $45^\circ$-rotated split-ring resonator on green FR-4) directly to conformal vector CAD, symmetry risk diagnosis, full-wave RWG EFIE-MoM simulation, and CST/HFSS verification scripts—with **zero manual CAD redrawing**:

- **Automated Image Trace (`mode="hsv_gold"`):** `1 polygon, fill_fraction = 28.0%`.
- **Automated Symmetry Diagnosis:** `C4_IoU = 0.870`, `Mx_IoU = 0.870`, `My_IoU = 0.870`, `Diag_IoU = 1.000` $\implies$ **`Cross-Pol Risk = HIGH`**.
- **Direct Full-Wave RWG EFIE-MoM on Traced Geometry (34 freqs in 0.57 s):**
  - Peak naive $A_{\text{co}} = \mathbf{98.3\%}$ vs. true physical $A_{\text{true}} = \mathbf{56.0\%}$, **Peak PCR = `97.8%`**!

![Demo 06 — Input Figure 1 Image vs. Traced Vector Shapely Geometry & Symmetry Verdict](../assets/demos/demo_06/fig_traced_overlay.png)

![Demo 06 — Full-Wave RWG EFIE-MoM Response Computed Directly from Traced Figure 1 Image](../assets/demos/demo_06/fig_traced_simulation.png)
