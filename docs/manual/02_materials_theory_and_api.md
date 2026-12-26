# Chapter 2: Electromagnetic Material Physics & Library

All dielectric, metallic, dispersive, plasmonic, phase-change, and lumped circuit models live in `metasurface_sim.materials` and inherit from Pydantic v2 `BaseModel` classes for strict parameter validation and JSON serialization.

---

## 2.1 Dielectric & Bulk Media Models

Every dielectric implements the abstract base interface `DielectricMaterial`:
- `eps_r(freq_ghz: float) -> complex`: scalar (or in-plane average) complex relative permittivity.
- `eps_tensor(freq_ghz: float) -> tuple[complex, complex, complex]`: diagonal tensor $(\varepsilon_{xx}, \varepsilon_{yy}, \varepsilon_{zz})$.
- `mu_r(freq_ghz: float) -> complex`: complex relative permeability (default $1 + 0j$).

### 2.1.1 Constant Dielectric (`ConstantDielectric`)
Models a frequency-independent isotropic medium:
$$\varepsilon_r(\omega) = \varepsilon_r'(1 - j\tan\delta), \qquad \mu_r(\omega) = \mu_r'(1 - j\tan\delta_m).$$

```python
import metasurface_sim as msim
fr4 = msim.ConstantDielectric(name="FR-4", er=4.3, tan_d=0.025)
```

### 2.1.2 Causal Wideband Djordjevic–Sarkar Model (`DjordjevicSarkarDielectric`)
In commercial solvers (CST Studio / HFSS), constant-$\tan\delta$ models violate Kramers–Kronig causality over multi-octave bands. The **Djordjevic–Sarkar (2001)** model enforces exact causal dispersion across $[\omega_1, \omega_2] = [2\pi f_{\text{low}}, 2\pi f_{\text{high}}]$ (defaults $10\text{ kHz}$ to $1\text{ THz}$):

$$\varepsilon_r(\omega) = \varepsilon_\infty + \frac{\Delta\varepsilon}{\ln(\omega_2 / \omega_1)} \ln\!\left(\frac{\omega_2 + j\omega}{\omega_1 + j\omega}\right)$$

where $\Delta\varepsilon$ and $\varepsilon_\infty$ are solved automatically so that $\operatorname{Re}\{\varepsilon_r(\omega_{\text{ref}})\} = \varepsilon_{r,\text{ref}}$ and $\tan\delta(\omega_{\text{ref}}) = \tan\delta_{\text{ref}}$ **exactly** at `f_ref_ghz`:

$$\Delta\varepsilon = \frac{-\varepsilon_{r,\text{ref}}\tan\delta_{\text{ref}}}{\operatorname{Im}\!\left[\frac{1}{\ln(\omega_2/\omega_1)}\ln\!\left(\frac{\omega_2+j\omega_{\text{ref}}}{\omega_1+j\omega_{\text{ref}}}\right)\right]}, \qquad \varepsilon_\infty = \varepsilon_{r,\text{ref}} - \Delta\varepsilon\,\operatorname{Re}\!\left[\frac{1}{\ln(\omega_2/\omega_1)}\ln\!\left(\frac{\omega_2+j\omega_{\text{ref}}}{\omega_1+j\omega_{\text{ref}}}\right)\right].$$

As required by physical normal dispersion, $\operatorname{Re}\{\varepsilon_r(f)\}$ decreases gently with increasing frequency while $\operatorname{Im}\{\varepsilon_r(f)\} \le 0$ across all frequencies.

### 2.1.3 Uniaxial & Biaxial Anisotropic Dielectrics (`AnisotropicDielectric`)
Models diagonal permittivity tensors $\bar{\varepsilon}_r = \operatorname{diag}(\varepsilon_x, \varepsilon_y, \varepsilon_z)$ with independent loss tangents $(\tan\delta_x, \tan\delta_y, \tan\delta_z)$:
- **RWG EFIE-MoM (`multilayer_green.py`)**: Uses exact uniaxial TM dispersion $k_{z,\text{TM}}^2 = k_0^2 \varepsilon_t \mu_r - \frac{\varepsilon_t}{\varepsilon_z} k_t^2$.
- **2D RCWA (`rcwa.py`) & 3D NGSolve FEM (`fem_ngsolve.py`)**: Solve the full biaxial $(\varepsilon_x \ne \varepsilon_y \ne \varepsilon_z)$ tensor exactly, capturing birefringent phase retarders and waveplates.

### 2.1.4 Frequency-Tabulated CSV Dielectrics (`TabulatedDielectric`)
Interpolates measured VNA/TDS substrate data `(freq_ghz, er, tan_d)` linearly via `TabulatedDielectric.from_csv("MeasuredFR4", Path("fr4_measured.csv"))`.

---

## 2.2 Conductive, Plasmonic & Tunable 2D/3D Sheet Models

Every conductive/tunable material implements `ConductorMaterial`:
- `surface_impedance(freq_ghz, thickness_m) -> complex` ($Z_s$ in $\Omega/\text{sq}$)
- `surface_conductivity(freq_ghz, thickness_m) -> complex` ($\sigma_s = 1 / Z_s$ in $\text{S}$)
- `bulk_eps_r(freq_ghz, thickness_m) -> complex` (equivalent bulk $\varepsilon_r$ for volumetric solvers)

### 2.2.1 Ideal PEC & Resistive Sheets (`PEC`, `ResistiveSheet`)
- **`PEC`**: $Z_s = 0 + 0j\ \Omega/\text{sq}$.
- **`ResistiveSheet`**: Constant complex sheet impedance $Z_s = R_s + j X_s$ (e.g., ITO films, carbon-loaded inks, or exact Salisbury screen $R_s = \eta_0 \approx 376.7303\ \Omega/\text{sq}$).

### 2.2.2 Exact Finite-Thickness Diffusion Metal (`LossyMetal`)
Real metallic traces (e.g., $35\ \mu\text{m}$ PCB copper or $200\text{ nm}$ evaporated THz gold) transition between thin-film DC sheet resistance ($t \ll \delta$) and thick Leontovich skin-effect impedance ($t \gg \delta$). `LossyMetal` evaluates the **exact 1D magnetic diffusion transition** across arbitrary film thickness $t$:

$$\delta(\omega) = \sqrt{\frac{2}{\omega \mu_0 \sigma}}, \qquad Z_s(\omega, t) = \frac{1 + j}{\sigma \delta} \coth\!\left(\frac{(1 + j)\,t}{\delta}\right).$$

**Asymptotic limits (verified in `tests/test_materials.py`):**
- Thick limit ($t / \delta \gg 1$): $Z_s \to (1 + j)\sqrt{\frac{\omega \mu_0}{2\sigma}}$ (classic Leontovich surface impedance).
- Thin limit ($t / \delta \ll 1$): $Z_s \to \frac{1}{\sigma t}$ (pure DC sheet resistance).

### 2.2.3 Dispersive Drude Metal (`DrudeMetal`)
For high-THz, infrared, and optical bands where carrier inertia ($\omega \sim \gamma$) becomes significant (e.g., Gold with $\omega_p = 1.37 \times 10^{16}\text{ rad/s}$, $\gamma = 4.05 \times 10^{13}\text{ rad/s}$):

$$\varepsilon_r(\omega) = \varepsilon_\infty - \frac{\omega_p^2}{\omega^2 - j\omega\gamma}, \qquad \sigma(\omega) = \frac{\varepsilon_0 \omega_p^2}{\gamma + j\omega}, \qquad \gamma_m = \sqrt{j\omega\mu_0\sigma(\omega)}, \qquad Z_s(\omega, t) = \frac{\gamma_m}{\sigma(\omega)}\coth(\gamma_m t).$$

### 2.2.4 Monolayer Graphene — Kubo Formula (`GrapheneKubo`)
Implements Hanson's (2008) complex monolayer graphene surface conductivity under $e^{+j\omega t}$ as a function of chemical potential / Fermi level $\mu_c$ (eV), electron relaxation time $\tau$ (ps), and temperature $T$ (K):

$$\sigma_s(\omega) = \sigma_{\text{intra}}(\omega) + \sigma_{\text{inter}}(\omega)$$

$$\sigma_{\text{intra}}(\omega) = \frac{q_e^2 k_B T}{\pi \hbar^2 (j\omega + \tau^{-1})} \left[ \frac{\mu_c}{k_B T} + 2 \ln\!\left(e^{-\mu_c / (k_B T)} + 1\right) \right]$$

$$\sigma_{\text{inter}}(\omega) \approx \frac{q_e^2}{4\hbar} \left[ \frac{1}{2} + \frac{1}{\pi}\arctan\!\left(\frac{\hbar\omega - 2|\mu_c|}{2 k_B T}\right) + \frac{j}{2\pi}\ln\!\left(\frac{(\hbar\omega + 2|\mu_c|)^2}{(\hbar\omega - 2|\mu_c|)^2 + (2 k_B T)^2}\right) \right].$$

Note the passive inductive signature in the THz band: $\operatorname{Re}(\sigma_{\text{intra}}) > 0$ and $\operatorname{Im}(\sigma_{\text{intra}}) < 0$, yielding $\operatorname{Im}(Z_s) > 0$ (kinetic inductance supporting tightly confined graphene surface plasmon polaritons whose resonance frequency scales as $f_{\text{res}} \propto \sqrt{\mu_c}$).

### 2.2.5 Phase-Change Vanadium Dioxide (`VO2Model`)
Models the thermally/electrically driven insulator-to-metal phase transition of $\text{VO}_2$ ($\sigma_{\text{ins}} \approx 10\text{–}20\text{ S/m}$ at $300\text{ K}$ to $\sigma_{\text{met}} \approx 2 \times 10^5\text{ S/m}$ above $340\text{ K}$):

$$\varepsilon_r(\omega) = \varepsilon_\infty - \frac{\omega_p^2(\sigma)}{\omega^2 - j\omega\gamma}, \qquad \omega_p^2(\sigma) = \frac{\sigma}{\sigma_{\text{ref}}} \omega_{p,\text{ref}}^2, \qquad Z_s(\omega, t) = \frac{1}{j\omega\varepsilon_0(\varepsilon_r(\omega) - 1)\,t}.$$

### 2.2.6 Thermally Tunable Indium Antimonide (`InSbModel`)
Models intrinsic carrier thermal excitation in narrow-bandgap ($E_g = 0.26\text{ eV}$) THz InSb semiconductors ($T \in [160, 400]\text{ K}$):

$$N(T) = 5.76 \times 10^{20}\, T^{3/2} \exp\!\left(-\frac{E_g}{2 k_B T}\right)\ [\text{m}^{-3}], \qquad \omega_p^2(T) = \frac{N(T)\, q_e^2}{\varepsilon_0 m^*}, \qquad \varepsilon_r(\omega, T) = \varepsilon_\infty - \frac{\omega_p^2(T)}{\omega^2 - j\omega\gamma}.$$

---

## 2.3 Lumped Circuit Elements (`LumpedLoad`)

`LumpedLoad` models linearized small-signal SMD chip resistors, RLC networks, PIN diodes, and varactors directly across conformal delta-gap RWG edges (`LumpedPortSpec`):

- **Series topology:** $Z(\omega) = R + j\omega L + \frac{1}{j\omega C}$ (omitting $C$ when `c_pf=None` acts as a DC short).
- **Parallel topology:** $Y(\omega) = \frac{1}{R} + \frac{1}{j\omega L} + j\omega C$, $Z(\omega) = 1 / Y(\omega)$.

Convenience factory constructors:
```python
pin_on  = msim.LumpedLoad.pin_diode_on(r_on_ohm=2.0, l_pkg_nh=0.4)
pin_off = msim.LumpedLoad.pin_diode_off(r_off_ohm=5.0, l_pkg_nh=0.4, c_off_pf=0.05)
var     = msim.LumpedLoad.varactor(c_pf=0.35, r_s_ohm=1.5, l_pkg_nh=0.4)
```

---

## 2.4 Built-In Standard Material Catalog

Accessible via `get_standard_dielectric(name)`, `get_standard_conductor(name)`, or CLI `msim material-info <name> --freq-ghz <f>`:

| Dielectric Key | Model | Parameters | Conductor Key | Model | Parameters |
|---|---|---|---|---|---|
| `air` / `vacuum` | Constant | $\varepsilon_r = 1.0, \tan\delta = 0$ | `pec` | PEC | $Z_s = 0$ |
| `fr4` | Constant | $\varepsilon_r = 4.3, \tan\delta = 0.025$ | `copper` | LossyMetal | $\sigma = 5.8 \times 10^7\text{ S/m}$ |
| `fr4causal` | Djordjevic–Sarkar | $4.3, 0.025$ @ $10\text{ GHz}$ | `gold` | LossyMetal | $\sigma = 4.56 \times 10^7\text{ S/m}$ |
| `rogers5880` | Constant | $\varepsilon_r = 2.2, \tan\delta = 0.0009$ | `silver` | LossyMetal | $\sigma = 6.3 \times 10^7\text{ S/m}$ |
| `ro4350b` | Constant | $\varepsilon_r = 3.66, \tan\delta = 0.0037$ | `aluminum` | LossyMetal | $\sigma = 3.56 \times 10^7\text{ S/m}$ |
| `f4b` | Constant | $\varepsilon_r = 2.65, \tan\delta = 0.002$ | `golddrude` | DrudeMetal | Au THz/IR |
| `polyimide` | Constant | $\varepsilon_r = 3.5, \tan\delta = 0.027$ | `salisbury` | ResistiveSheet | $376.73\ \Omega/\text{sq}$ |
| `sio2` | Constant | $\varepsilon_r = 3.9, \tan\delta = 0.002$ | `graphene` | GrapheneKubo | $\mu_c=0.5\text{ eV}, \tau=0.5\text{ ps}$ |
| `topas` | Constant | $\varepsilon_r = 2.35, \tan\delta = 0.001$ | `vo2metal` / `vo2insulator` | VO2Model | $2\times 10^5$ / $20\text{ S/m}$ |
| `fr4lossless` | Constant | $\varepsilon_r = 4.3, \tan\delta = 0$ | `insb` | InSbModel | $T = 300\text{ K}$ |
