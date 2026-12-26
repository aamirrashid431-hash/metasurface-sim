# Chapter 5: Physical Post-Processing, Sweeps & Publication Figures

Beyond raw $S$-parameters, peer-reviewed metasurface papers and Comment articles require physical mechanism extraction: effective constitutive tensors, causal thickness limits, exact loss localization, surface-current plots, equivalent circuit models, and angular stability maps.

---

## 5.1 NRW / Smith Effective Parameter Retrieval (`retrieve_effective_parameters`)

For an ungrounded periodic slab of effective thickness $d$ with normal-incidence reflection $R = S_{11}$ and transmission $T = S_{21}$, `retrieve_effective_parameters` implements the **Nicholson–Ross–Weir / Smith (2005)** inversion strictly under $e^{+j\omega t}$:

$$z_{\text{eff}} = \pm\sqrt{\frac{(1 + R)^2 - T^2}{(1 - R)^2 - T^2}}, \qquad X = e^{-j n_{\text{eff}} k_0 d} = \frac{T}{1 - R\,\dfrac{z_{\text{eff}} - 1}{z_{\text{eff}} + 1}}.$$

- **Passivity Sign Selection**: Chooses $\operatorname{Re}(z_{\text{eff}}) \ge 0$; when $|\operatorname{Re}(z_{\text{eff}})| < 10^{-7}$ (purely reactive stopband), selects the sign satisfying $|X| \le 1$.
- **Continuous Refractive Index Branch Unwrapping**:
  $$n'' = \frac{\ln|X|}{k_0 d} \le 0, \qquad n' = \frac{\operatorname{unwrap}(-\arg X) + 2\pi m_0}{k_0 d}, \qquad n_{\text{eff}} = n' + j n''$$
  where `branch_offset` ($m_0 \in \mathbb{Z}$, default `0`) allows manual branch adjustment for electrically thick slabs ($d > \lambda / (2 n')$ at the lowest frequency).
- **Effective Permittivity & Permeability**:
  $$\varepsilon_{\text{eff}} = \frac{n_{\text{eff}}}{z_{\text{eff}}}, \qquad \mu_{\text{eff}} = n_{\text{eff}}\,z_{\text{eff}}.$$
- **Grounded Absorbers ($T = 0$)**: Because a single reflection coefficient $R$ cannot uniquely separate $\varepsilon_{\text{eff}}$ and $\mu_{\text{eff}}$, `retrieve_effective_parameters` sets `is_grounded=True` and computes the exact normalized input impedance:
  $$z_{\text{in}}(\omega) = \frac{Z_{\text{in}}(\omega)}{\eta_0} = \frac{1 + R(\omega)}{1 - R(\omega)} \qquad (\text{perfect match} \iff \operatorname{Re}(z_{\text{in}}) = 1,\; \operatorname{Im}(z_{\text{in}}) = 0).$$

---

## 5.2 Rozanov Causal Thickness Limit (`compute_rozanov_bound`)

By Kramers–Kronig causality (Rozanov, *IEEE Trans. Antennas Propag.*, 2000), any passive, linear, time-invariant, non-magnetic ($\mu_s = 1$) grounded absorber of total thickness $d_{\text{actual}}$ obeys the universal bandwidth-thickness bound:

$$d_{\text{Rozanov}} = \frac{1}{2\pi^2 \mu_s} \left| \int_{\lambda_{\min}}^{\lambda_{\max}} \ln |R(\lambda)| \, d\lambda \right| \le d_{\text{actual}}, \qquad \eta_{\text{Rozanov}} = \frac{d_{\text{Rozanov}}}{d_{\text{actual}}} \le 1.0.$$

`compute_rozanov_bound` evaluates this integral via wavelength-domain trapezoidal quadrature for **both**:
1. **True total reflection**: $|R_{\text{tot}}| = \sqrt{|R_{\text{co}}|^2 + |R_{\text{cross}}|^2} \implies d_{\min,\text{true}}, \eta_{\text{true}}$.
2. **Co-pol reflection only**: $|R_{\text{co}}| \implies d_{\min,\text{co}}, \eta_{\text{co}}$.

> **Peer-Review Diagnostic Power**: When a published paper claims broadband $>90\%$ absorption on an ultrathin non-magnetic substrate (e.g., $d = 0.8\text{ mm}$ across $2\text{–}18\text{ GHz}$), `violates_rozanov_true=True` ($\eta_{\text{true}} > 1$) provides an irrefutable analytical proof that the reported curve cannot represent physical absorption.

---

## 5.3 Exact Per-Channel Power-Loss Breakdown (`compute_power_loss_breakdown`)

When `solve_rwg_mom(..., store_currents=True)` retains the solved RWG current vectors $\mathbf{I}_p$, `compute_power_loss_breakdown` decomposes total absorbed power $A_{\text{true}}(f)$ into exact physical dissipation channels (normalized by incident power per cell $P_{\text{inc}} = \frac{\cos\theta}{2\eta_0} A_{\text{cell}}$):

1. **Patterned Metal / Graphene / Resistive Sheet Loss** (plane $p$):
   $$A_{\text{sheet},p} = \frac{\eta_0\,\operatorname{Re}(Z_{s,p})}{A_{\text{cell}}\cos\theta} \operatorname{Re}\!\big(\mathbf{I}_p^H \mathbf{M}^{(p)} \mathbf{I}_p\big).$$
2. **Lumped SMD Resistor / PIN-Diode / Varactor Loss** (port $k$):
   $$A_{\text{lumped},k} = \frac{\eta_0\,\operatorname{Re}(Z_{\text{load},k})}{A_{\text{cell}}\cos\theta}\,\big|\mathbf{c}_k^T \mathbf{I}_p\big|^2.$$
3. **Dielectric Substrate & Ground-Plane Loss**:
   $$A_{\text{diel+ground}} = A_{\text{true}} - \sum_p A_{\text{sheet},p} - \sum_k A_{\text{lumped},k}.$$

On a lossless PEC loop loaded with four $150\ \Omega$ SMD resistors over lossless foam (Demo 03), `compute_power_loss_breakdown` verifies $|A_{\text{true}} - A_{\text{lumped}}| = 1.11 \times 10^{-15}$ (exact machine-precision energy accounting).

---

## 5.4 2D Surface Currents $\mathbf{J}_s(x,y)$ & Tangential Near-Fields $\mathbf{E}_t(x,y)$

- **`reconstruct_surface_currents(stack, res, freq_idx, plane_index=0, pol='x')`**: Evaluates the exact complex RWG current density vector $(J_x, J_y)$ and magnitude $|\mathbf{J}_s|$ at every conformal triangle centroid, including periodic Floquet phase factors.
- **`reconstruct_tangential_e_field(stack, res, freq_idx, interface_idx=None, pol='x', grid_n=48)`**: Synthesizes the full 2D tangential total electric field $(E_x, E_y, |\mathbf{E}_t|)$ across $[-P_x/2, P_x/2] \times [-P_y/2, P_y/2]$ at any stack interface by inverse Floquet summation of all spatial harmonics.

---

## 5.5 Multi-Branch RLC Equivalent Circuit Extraction (`fit_rlc_equivalent_circuit`)

To explain metasurface resonances in transmission-line terms, `fit_rlc_equivalent_circuit` models the top patterned layer as $N_b$ parallel series-RLC branches shunting the exact multilayer substrate input admittance $Y_{\text{sub}}(\omega)$:

$$Y_{\text{sheet}}(\omega) = \sum_{b=1}^{N_b} \frac{1}{R_b + j\omega L_b + \dfrac{1}{j\omega C_b}}, \qquad R_{\text{fit}}(\omega) = \frac{Y_0 - \big(Y_{\text{sub}}(\omega) + Y_{\text{sheet}}(\omega)\big)}{Y_0 + \big(Y_{\text{sub}}(\omega) + Y_{\text{sheet}}(\omega)\big)}.$$

Using log-parameterized bounded nonlinear least squares (`scipy.optimize.least_squares`) on both real and imaginary parts of $R(\omega)$, it extracts strictly positive $(R_b\ [\Omega], L_b\ [\text{nH}], C_b\ [\text{pF}], f_{0,b}\ [\text{GHz}])$ and reports complex and magnitude RMSE.

---

## 5.6 Parametric & Oblique Angular Sweeps (`metasurface_sim.sweep`)

- **`run_parametric_sweep(builder, param_name, param_values, freqs_ghz, solver='rwg_mom', ...)`**: Sweeps any user-defined geometric or material parameter (substrate thickness, patch width, SMD resistance, graphene $\mu_c$, $\text{VO}_2$ conductivity, InSb temperature).
- **`run_angular_sweep(stack, freqs_ghz, thetas_deg=(0, 15, 30, 45, 60), phi_deg=0.0, solver='rwg_mom')`**: Evaluates TE & TM oblique-incidence stability across arbitrary polar angles $\theta < 89^\circ$.
- **`ParametricSweepResult` methods**:
  - `.metric_grid(metric)` $\to$ 2D `(N_param, N_freq)` NumPy array
  - `.peak_frequencies(metric, find_dip=False)` $\to$ tracks resonance shift vs. parameter
  - `.bandwidth_summary(metric, threshold=0.90)` $\to$ computes absolute bandwidth (GHz) and fractional bandwidth (%) above threshold for every step
  - `.save_csv(path, metric)` $\to$ clean tabular CSV export

---

## 5.7 IEEE / MDPI Publication Figure Suite (`metasurface_sim.plotting`)

`apply_ieee_style()` configures Matplotlib (`Agg` headless backend, serif typography, inward ticks on all 4 axes, colorblind-safe Okabe–Ito palette, 300 DPI PNG and vector PDF/SVG support, IEEE single-column `3.5 in` and double-column `7.16 in` widths):

| Function | Description |
|---|---|
| `plot_reflection_absorption` | 2-panel figure: (a) co/cross $|R|$ & $|T|$ (linear or dB), (b) $A_{\text{co}}$ vs. $A_{\text{true}}$ & PCR |
| `plot_effective_parameters` | 4-panel NRW $(z, n, \varepsilon_{\text{eff}}, \mu_{\text{eff}})$ for slabs, or 1-panel $Z_{\text{in}}/\eta_0$ for grounded absorbers |
| `plot_power_loss_breakdown` | Overlaid sheet/metal, lumped SMD resistor, and dielectric/ground fractional losses |
| `plot_surface_current_map` | Conformal triangle $|\mathbf{J}_s|$ heatmap with normalized real-part quiver arrows |
| `plot_near_field_map` | 2D unit-cell $|\mathbf{E}_t(x, y)|$ spatial distribution |
| `plot_parametric_heatmap` | 2D `pcolormesh` heatmap of frequency vs. swept parameter ($\theta$, $\mu_c$, $R_{\text{SMD}}$, etc.) |
| `plot_rlc_fit` | 2-panel magnitude & phase comparison of full-wave simulation vs. fitted RLC circuit |
| `plot_cross_validation` | Multi-solver curve overlay (`rwg_mom` vs. `rcwa` vs. `fem`) |
