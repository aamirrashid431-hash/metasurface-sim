# `metasurface-sim` v1.1.0 — Enterprise Technical Reference & User Manual

> **Hybrid Full-Wave Python Electromagnetic Simulator for Periodic Microwave & Terahertz Metasurfaces**
> **Version:** `v1.1.0` | **Time-Harmonic Convention:** $e^{+j\omega t}$ | **Build Date:** `2027-01-01`
> **Solvers:** Conformal Periodic RWG EFIE-MoM · Aperture MFIE-MoM · 2D Anisotropic Li-RCWA · 3D Volumetric NGSolve $H(\text{curl})$ FEM
> **Interactive HTML Edition:** Open [`docs/USER_MANUAL.html`](USER_MANUAL.html) in any browser for sidebar navigation, full-text search, KaTeX math rendering, interactive Mermaid diagrams, and offline embedded figures.

---

## Table of Contents

- **[Chapter 1: Executive Overview, Architecture & Installation](#chapter-1-executive-overview-architecture-installation)**
  - [1.1 Purpose & Target Audience](#11-purpose-target-audience)
  - [1.2 System Architecture](#12-system-architecture)
  - [1.3 Solver Selection Matrix](#13-solver-selection-matrix)
  - [1.4 Electromagnetic Sign & Unit Conventions](#14-electromagnetic-sign-unit-conventions)
  - [1.5 Installation & Environment Setup](#15-installation-environment-setup)
- **[Chapter 2: Electromagnetic Material Physics & Library](#chapter-2-electromagnetic-material-physics-library)**
  - [2.1 Dielectric & Bulk Media Models](#21-dielectric-bulk-media-models)
  - [2.2 Conductive, Plasmonic & Tunable 2D/3D Sheet Models](#22-conductive-plasmonic-tunable-2d3d-sheet-models)
  - [2.3 Lumped Circuit Elements (`LumpedLoad`)](#23-lumped-circuit-elements-lumpedload)
  - [2.4 Built-In Standard Material Catalog](#24-built-in-standard-material-catalog)
- **[Chapter 3: Parametric CAD, Conformal Meshing & RWG Basis Theory](#chapter-3-parametric-cad-conformal-meshing-rwg-basis-theory)**
  - [3.1 Declarative Shapely CAD API (`metasurface_sim.geometry.cad`)](#31-declarative-shapely-cad-api-metasurfacesimgeometrycad)
  - [3.2 Conformal Periodic Triangular Meshing (`mesher.py`)](#32-conformal-periodic-triangular-meshing-mesherpy)
  - [3.3 Rao–Wilton–Glisson (RWG) Periodic Vector Basis Functions](#33-raowiltonglisson-rwg-periodic-vector-basis-functions)
- **[Chapter 4: Full-Wave Electromagnetic Solver Theory](#chapter-4-full-wave-electromagnetic-solver-theory)**
  - [4.1 Overflow-Safe Multilayer Periodic Spectral Dyadic Green's Function (`multilayer_green.py`)](#41-overflow-safe-multilayer-periodic-spectral-dyadic-greens-function-multilayergreenpy)
  - [4.2 Conformal Periodic RWG EFIE-MoM Solver (`rwg_mom.py`)](#42-conformal-periodic-rwg-efie-mom-solver-rwgmompy)
  - [4.3 Enhanced 2D / Anisotropic RCWA Solver (`rcwa.py`)](#43-enhanced-2d-anisotropic-rcwa-solver-rcwapy)
  - [4.4 3D Volumetric Periodic $H(\text{curl})$ FEM Cross-Validator (`fem_ngsolve.py`)](#44-3d-volumetric-periodic-htextcurl-fem-cross-validator-femngsolvepy)
  - [4.5 Multilayer Periodic Aperture MFIE-MoM Solver (`aperture_mfie.py`, v1.1.0)](#45-multilayer-periodic-aperture-mfie-mom-solver-aperturemfiepy-v110)
  - [4.6 Unified Scattering Observables (`SimulationResult`)](#46-unified-scattering-observables-simulationresult)
- **[Chapter 5: Physical Post-Processing, Sweeps & Publication Figures](#chapter-5-physical-post-processing-sweeps-publication-figures)**
  - [5.1 NRW / Smith Effective Parameter Retrieval (`retrieve_effective_parameters`)](#51-nrw-smith-effective-parameter-retrieval-retrieveeffectiveparameters)
  - [5.2 Rozanov Causal Thickness Limit (`compute_rozanov_bound`)](#52-rozanov-causal-thickness-limit-computerozanovbound)
  - [5.3 Exact Per-Channel Power-Loss Breakdown (`compute_power_loss_breakdown`)](#53-exact-per-channel-power-loss-breakdown-computepowerlossbreakdown)
  - [5.4 2D Surface Currents $\mathbf{J}_s(x,y)$ & Tangential Near-Fields $\mathbf{E}_t(x,y)$](#54-2d-surface-currents-mathbfjsxy-tangential-near-fields-mathbfetxy)
  - [5.5 Multi-Branch RLC Equivalent Circuit Extraction (`fit_rlc_equivalent_circuit`)](#55-multi-branch-rlc-equivalent-circuit-extraction-fitrlcequivalentcircuit)
  - [5.6 Parametric & Oblique Angular Sweeps (`metasurface_sim.sweep`)](#56-parametric-oblique-angular-sweeps-metasurfacesimsweep)
  - [5.7 IEEE / MDPI Publication Figure Suite (`metasurface_sim.plotting`)](#57-ieee-mdpi-publication-figure-suite-metasurfacesimplotting)
- **[Chapter 6: Quantitative Benchmarking, CAD I/O, Figure 1 Tracer & Evaluator Integration](#chapter-6-quantitative-benchmarking-cad-io-figure-1-tracer-evaluator-integration)**
  - [6.1 Quantitative Benchmarking & Publication Auditing (`metasurface_sim.benchmark`)](#61-quantitative-benchmarking-publication-auditing-metasurfacesimbenchmark)
  - [6.2 Bidirectional CAD Geometry I/O (`metasurface_sim.io.cad_io`)](#62-bidirectional-cad-geometry-io-metasurfacesimiocadio)
  - [6.3 Figure 1 Image-to-Geometry Tracer & Symmetry Analyzer (`image_tracer.py`)](#63-figure-1-image-to-geometry-tracer-symmetry-analyzer-imagetracerpy)
  - [6.4 Commercial EM Solver Exporters (`eda_export.py`)](#64-commercial-em-solver-exporters-edaexportpy)
  - [6.5 Drop-In Integration with `metasurface-article-evaluator`](#65-drop-in-integration-with-metasurface-article-evaluator)
- **[Chapter 7: End-to-End Worked Demos & Verified Case Studies](#chapter-7-end-to-end-worked-demos-verified-case-studies)**
  - [7.1 Demo 01: Analytical Verification, NRW Retrieval & 3-Way Cross-Validation](#71-demo-01-analytical-verification-nrw-retrieval-3-way-cross-validation)
  - [7.2 Demo 02: Full Publication Discrepancy Audit (Zhou et al., 2019)](#72-demo-02-full-publication-discrepancy-audit-zhou-et-al-2019)
  - [7.3 Demo 03: Lumped SMD Resistor-Loaded Absorber — Power Loss, RLC Fit & Resistance Sweep](#73-demo-03-lumped-smd-resistor-loaded-absorber-power-loss-rlc-fit-resistance-sweep)
  - [7.4 Demo 04: Electrically Tunable Monolayer Graphene THz Absorber](#74-demo-04-electrically-tunable-monolayer-graphene-thz-absorber)
  - [7.5 Demo 05: All-Dielectric Silicon Mie Pillar Array & Biaxial Crystal (RCWA vs. 3D FEM)](#75-demo-05-all-dielectric-silicon-mie-pillar-array-biaxial-crystal-rcwa-vs-3d-fem)
  - [7.6 Demo 06: Figure 1 Image-to-Simulation Workflow](#76-demo-06-figure-1-image-to-simulation-workflow)
- **[Chapter 8: CLI Reference, Python API Reference & Troubleshooting Guide](#chapter-8-cli-reference-python-api-reference-troubleshooting-guide)**
  - [8.1 Complete Command-Line Reference (`msim`)](#81-complete-command-line-reference-msim)
  - [8.2 Top-Level Python API Index (`import metasurface_sim as msim`)](#82-top-level-python-api-index-import-metasurfacesim-as-msim)
  - [8.3 Troubleshooting & Numerical Best Practices](#83-troubleshooting-numerical-best-practices)

---

# Chapter 1: Executive Overview, Architecture & Installation

## 1.1 Purpose & Target Audience

**`metasurface-sim` (v1.0.0)** is an open-source, publication-grade hybrid Python electromagnetic simulator engineered specifically for **periodic microwave, millimeter-wave, and terahertz (THz) metasurfaces**. It is built for:

- **Electromagnetics & Photonics Researchers** designing absorbers, polarization converters, anisotropic/birefringent slabs, all-dielectric Mie-resonator arrays, chiral/asymmetric transmitters, and tunable graphene/$\text{VO}_2$/InSb THz surfaces.
- **Peer Reviewers & Comment Authors** independently verifying published simulation claims—specifically exposing omitted cross-polarization reflection ($R_{xy}$), neglected higher-order Floquet grating lobes, Rozanov causal thickness violations, and unphysical lossless-substrate absorption paradoxes.
- **RF / Microwave CAD Engineers** needing scriptable Python parametric sweeps, lumped SMD RLC / PIN-diode / varactor optimization, Touchstone `.s2p`/`.s4p` export, and bidirectional CST Studio Suite / Ansys HFSS verification macros.

Unlike general-purpose black-box FDTD/FEM packages that require minutes to hours per sweep or hide Floquet port conventions, `metasurface-sim` combines **three independent, physics-verified full-wave periodic Maxwell solvers** behind a single unified `SimulationResult` API, delivering **sub-second sweeps** with **$<1\text{–}2\%$ agreement** against commercial CST Studio Suite and Ansys HFSS.

---

## 1.2 System Architecture

```mermaid
flowchart TD
    subgraph Inputs["1. Geometry & Material Inputs"]
        CAD["Parametric Shapely CAD<br/>(rect, ring, split_ring, l_shape, booleans)"]
        IO["CAD Importers<br/>(DXF, GDSII, SVG)"]
        IMG["Figure 1 Image Tracer<br/>(PNG/JPG -> Marching Squares -> Symmetry Check)"]
        MAT["Dispersive & Tunable Materials<br/>(Djordjevic-Sarkar, Anisotropic, Drude, Kubo Graphene, VO2, InSb, Lumped RLC)"]
    end

    STACK["MetasurfaceStack<br/>(Multilayer Dielectrics + Inclusions + PatternedPlanes + LumpedPorts + Vias)"]

    CAD --> STACK
    IO --> STACK
    IMG --> STACK
    MAT --> STACK

    subgraph Solvers["2. Three Independent Full-Wave Periodic Solvers"]
        MOM["Conformal Periodic RWG EFIE-MoM<br/>(Numba JIT + BLAS ZGEMM + Multilayer Green's)"]
        RCWA["Enhanced 2D / Anisotropic RCWA<br/>(Li Inverse Rule + Redheffer S-Matrix)"]
        FEM["3D Volumetric H(curl) FEM<br/>(NGSolve Order-2 Nedelec + Bloch Curl)"]
    end

    STACK --> MOM
    STACK --> RCWA
    STACK --> FEM

    RES["Unified SimulationResult<br/>(2x2 Jones R & T, Grating Lobes, A_co vs A_true, PCR, AR, AT, u-v, Passivity/Reciprocity)"]
    MOM --> RES
    RCWA --> RES
    FEM --> RES

    subgraph Outputs["3. Analysis, Benchmarking & Commercial Export"]
        ANA["Physics Extraction<br/>(NRW/Smith, Rozanov, Loss Breakdown, J_s/E_t Maps, RLC Fit)"]
        BENCH["Quantitative Benchmark<br/>(Touchstone .s2p/.s4p, CSV Audit, 3-Way CV, Convergence)"]
        SWEEP["Parametric & Angular Sweeps<br/>(Heatmaps, Bandwidth Tracking)"]
        PLOT["IEEE/MDPI 300-DPI & Vector PDF Figures"]
        EDA["Commercial Exporters<br/>(CST VBA .bas, HFSS PyAEDT .py, DXF/GDS/SVG)"]
        EVAL["metasurface-article-evaluator<br/>(Drop-In Verification Backend)"]
    end

    RES --> ANA
    RES --> BENCH
    RES --> SWEEP
    RES --> PLOT
    STACK --> EDA
    RES --> EVAL
```

---

## 1.3 Solver Selection Matrix

Choosing the right solver maximizes both speed and numerical accuracy for a given metasurface topology:

| Topology / Physics Requirement | Recommended Primary Solver | Recommended Cross-Validator | Typical Runtime (25 freqs) |
|---|---|---|---|
| Planar metallic/copper/PEC patches, split-rings, $45^\circ$ cut-wires, circular rings | **`rwg_mom`** (zero staircasing) | `fem` (NGSolve 3D) | **0.3 – 1.5 s** |
| Lumped SMD resistors, RLC loads, PIN diodes, varactors, vertical vias | **`rwg_mom`** (native delta-gap) | `export_cst_vba` / `export_hfss_pyaedt` | **0.3 – 1.0 s** |
| Tunable monolayer graphene, ITO, resistive sheets, Salisbury screens | **`rwg_mom`** or **`rcwa`** | `rcwa` / `fem` | **0.2 – 1.0 s** |
| Multilayer stacked metallic planes ($2\text{–}5$ patterned layers) | **`rwg_mom`** (exact $G_{pq}$) | `fem` | **0.8 – 3.0 s** |
| All-dielectric Mie resonators, silicon pillars, 2D photonic crystal slabs | **`rcwa`** (Li inverse rule) | **`fem`** (3D volumetric) | **0.8 – 4.0 s** |
| Biaxial / uniaxial anisotropic dielectric stacks ($\varepsilon_x \ne \varepsilon_y \ne \varepsilon_z$) | **`rcwa`** (exact tensor) | **`fem`** (3D tensor CF) | **0.1 – 1.0 s** |
| Exact volumetric 3D validation / thick patterned conductors | **`fem`** (NGSolve 3D) | `rwg_mom` / `rcwa` | **5 – 30 s** |

---

## 1.4 Electromagnetic Sign & Unit Conventions

**Every single module in `metasurface-sim` strictly obeys the electrical engineering time-harmonic convention $e^{+j\omega t}$** (matching CST Studio Suite, Ansys HFSS, Pozar, Balanis, and IEEE microwave/THz literature). Mixing $e^{+j\omega t}$ and $e^{-i\omega t}$ is the #1 source of unphysical gain bugs in custom EM codes; `metasurface-sim` enforces the following invariants everywhere:

| Quantity | Formula under $e^{+j\omega t}$ | Passivity Constraint |
|---|---|---|
| Time-harmonic phasor | $\mathcal{E}(\mathbf{r}, t) = \operatorname{Re}\{\mathbf{E}(\mathbf{r})\,e^{+j\omega t}\}$ | — |
| Plane wave propagating in $+z$ | $\mathbf{E}(\mathbf{r}) = \mathbf{E}_0\,e^{-j k_z z}$ | $\operatorname{Re}(k_z) \ge 0,\; \operatorname{Im}(k_z) \le 0$ |
| Incident wave from $z = +\infty$ (toward $-z$) | $\mathbf{E}^{\text{inc}}(x,y,z) = \mathbf{E}_0\,e^{-j(k_{x0}x + k_{y0}y)}\,e^{+j k_{z0}(z - z_{\text{top}})}$ | $k_{z0} = k_0 \cos\theta > 0$ |
| Complex relative permittivity | $\varepsilon_r(\omega) = \varepsilon_r'(1 - j\tan\delta) = \varepsilon_r' - j\varepsilon_r''$ | $\operatorname{Im}(\varepsilon_r) \le 0$ |
| Complex relative permeability | $\mu_r(\omega) = \mu_r'(1 - j\tan\delta_m)$ | $\operatorname{Im}(\mu_r) \le 0$ |
| Complex refractive index | $n = n' + j n''$ with $e^{-j n k_0 d}$ | $\operatorname{Im}(n) \le 0$ |
| Surface conductivity & impedance | $\mathbf{J}_s = \sigma_s \mathbf{E}_t = Z_s^{-1}\mathbf{E}_t$ | $\operatorname{Re}(\sigma_s) \ge 0,\; \operatorname{Re}(Z_s) \ge 0$ |
| Lumped series RLC impedance | $Z_{\text{RLC}}(\omega) = R + j\omega L + \frac{1}{j\omega C}$ | $R \ge 0,\; L \ge 0,\; C > 0$ |
| Free-space constants (`constants.py`) | $c_0 = 299{,}792{,}458\text{ m/s}$, $\eta_0 = \sqrt{\mu_0/\varepsilon_0} \approx 376.7303\ \Omega$ | Exact SI 2019 |

> **Internal Coordinate Units:** All internal geometric coordinates (`period_x_m`, `thickness_m`, Shapely polygons, mesh vertices) are stored in **SI meters**. Convenience constructors `mm(val)`, `um(val)`, and `nm(val)` convert millimeter, micrometer, and nanometer dimensions cleanly. All frequencies are passed in **GHz** (so $1\text{ THz} = 1000\text{ GHz}$).

---

## 1.5 Installation & Environment Setup

### Requirements
- Python **3.11 or 3.12** (Linux, macOS, or Windows).
- Core dependencies: `numpy`, `scipy`, `shapely>=2.0`, `numba`, `pydantic>=2.6`, `matplotlib`, `pillow`, `click`, `rich`.

### Installation Profiles

```bash
# Clone the repository
git clone https://github.com/aamirrashid431-hash/metasurface-sim.git
cd metasurface-sim
python3 -m venv .venv
source .venv/bin/activate

# 1. Core installation (RWG EFIE-MoM, 2D/Anisotropic RCWA, Analysis, Sweeps, Plotting, Image Tracer)
pip install -e .

# 2. Full enterprise installation (adds NGSolve 3D FEM + DXF/GDSII CAD I/O + pytest)
pip install -e ".[fem,cad,dev]"
```

### Verifying the Installation

```bash
# Run the complete 56-test verification suite
pytest -v

# Check CLI availability and list all 14 built-in benchmark presets
msim list-presets

# Run an instant 0.5-second benchmark simulation
msim run --preset zhou_2019_wrcm
```

On the very first invocation, Numba JIT-compiles the closed-form RWG triangle Fourier transform kernel (`~2–3 s`, cached on disk via `cache=True`); all subsequent runs execute at native compiled C/SIMD speed.

---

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

---

# Chapter 3: Parametric CAD, Conformal Meshing & RWG Basis Theory

## 3.1 Declarative Shapely CAD API (`metasurface_sim.geometry.cad`)

Unit cells are centered at $(0, 0)$ over $[-P_x/2, P_x/2] \times [-P_y/2, P_y/2]$ in SI meters. All geometric primitives return standard Shapely 2.x `Polygon` / `MultiPolygon` objects, enabling full constructive solid geometry (CSG) with arbitrary rotations, nested holes, and smooth curves:

| Helper Function | Signature | Description |
|---|---|---|
| `mm(v)`, `um(v)`, `nm(v)` | `(float) -> float` | Unit conversions to meters ($10^{-3}, 10^{-6}, 10^{-9}$) |
| `rect` | `(cx, cy, wx, wy, angle_deg=0.0)` | Centered rectangle rotated CCW by `angle_deg` |
| `circle` | `(cx, cy, radius, n_seg=48)` | Conformal $n_{\text{seg}}$-gon disk |
| `ring` | `(cx, cy, r_outer, r_inner, n_seg=48)` | Circular annulus with true interior hole |
| `square_ring` | `(cx, cy, w_outer, w_inner, angle_deg=0.0)` | Square metallic loop with interior cutout |
| `split_ring` | `(cx, cy, w_outer, w_inner, gap_width, gap_side='top', gap_offset=0.0, angle_deg=0.0)` | Split-ring resonator with configurable gap side/offset/rotation |
| `cross` | `(cx, cy, length, width, angle_deg=0.0)` | Symmetric cross resonator |
| `l_shape` | `(corner_x, corner_y, len_x, len_y, width, dir_x=1, dir_y=1)` | L-shaped resonator anchored at outer corner |
| `polygon` | `(vertices)` | Arbitrary user-defined closed polygon |
| `union`, `difference` | `(*geoms)` / `(base, *cuts)` | Exact GEOS boolean union & subtraction |

### Multilayer Stack & Interface Indexing (`MetasurfaceStack`)

A `MetasurfaceStack` defines $N$ homogeneous or patterned dielectric layers ordered **bottom-to-top** ($\ell = 0, \dots, N-1$) creating $N + 1$ horizontal interfaces ($p = 0, 1, \dots, N$):

```text
   z = z_N (interface N, default PatternedPlane)  ───────  Upper Free Space (z > z_N)
   ┌─────────────────────────────────────────────┐
   │  Layer N-1  (material, thickness, inclusions)│
   └─────────────────────────────────────────────┘
   z = z_1 (interface 1, buried PatternedPlane)   ───────
   ┌─────────────────────────────────────────────┐
   │  Layer 0    (material, thickness, inclusions)│
   └─────────────────────────────────────────────┘
   z = 0   (interface 0)                          ───────  PEC/Lossy Ground OR Lower Free Space
```

- **`DielectricLayerSpec(material, thickness_m, inclusions=[...])`**: Homogeneous layer, or patterned volumetric dielectric when `inclusions` contains `DielectricInclusion(geometry, material)` objects (e.g., silicon Mie pillars for RCWA & 3D FEM).
- **`PatternedPlane(geometry, conductor, thickness_m, interface_idx=None, lumped_ports=[...])`**: Planar metallic, resistive, or tunable sheet placed at `interface_idx` (defaults to top interface $N$).
- **`LumpedPortSpec(p1, p2, load, label)`**: Delta-gap port slicing across segment $\mathbf{p}_1 \to \mathbf{p}_2$ on a `PatternedPlane`.
- **`ViaSpec(x_m, y_m, radius_m, from_interface=0, to_interface=1, conductivity_s_m=5.8e7)`**: Vertical metallic via modeled with Goldfarb–Pucel cylindrical inductance and skin-effect resistance.

---

## 3.2 Conformal Periodic Triangular Meshing (`mesher.py`)

Classical rectangular-grid rooftop MoM suffers from **staircasing errors** on circular rings and $45^\circ$ diagonal resonators, injecting spurious artificial cross-polarization and shifting resonant frequencies by $3\text{–}8\%$. `mesh_patterned_plane` eliminates staircasing entirely through a 4-stage conformal pipeline:

1. **Unit-Cell Clipping & Lumped-Port Slicing**: Clips the plane geometry to $[-P_x/2, P_x/2] \times [-P_y/2, P_y/2]$ and splits polygons cleanly along every `LumpedPortSpec` line segment (`shapely.ops.split`), guaranteeing collinear triangle edges directly along every delta-gap port.
2. **GEOS Constrained Delaunay Triangulation (CDT)**: Densifies exterior and interior hole boundaries to $\le h_{\max}$ via `shapely.segmentize`, then runs native C++ `shapely.constrained_delaunay_triangles`, welding shared vertices and enforcing counter-clockwise (CCW) orientation.
3. **Rivara Longest-Edge Bisection with Synchronized Periodic Walls**: Iteratively bisects any triangle edge exceeding $1.45\,h_{\max}$ without hanging nodes (splitting 1-, 2-, or 3-marked triangles cleanly). Whenever an edge lying on $x = \pm P_x/2$ or $y = \pm P_y/2$ is marked for bisection, its periodic twin on the opposite wall is **automatically co-marked**, preserving exact 1-to-1 periodic mesh conformity across unit-cell walls.
4. **Interior & Periodic RWG Edge Extraction**: Pairs every shared interior triangle edge and every opposite-wall periodic edge into an `RWGMesh`.

---

## 3.3 Rao–Wilton–Glisson (RWG) Periodic Vector Basis Functions

For each shared edge $e$ of length $l_e$ separating triangle $T_e^+$ (area $A_e^+$, free vertex $\mathbf{v}_e^+$) and triangle $T_e^-$ (area $A_e^-$, free vertex $\mathbf{v}_e^-$), the RWG surface-current basis function is:

$$\mathbf{f}_e(\mathbf{r}) = \begin{cases} +\dfrac{l_e}{2 A_e^+} (\mathbf{r} - \mathbf{v}_e^+), & \mathbf{r} \in T_e^+, \\[8pt] -\dfrac{l_e}{2 A_e^-} (\mathbf{r} - \mathbf{v}_e^-), & \mathbf{r} \in T_e^-, \\[6pt] \mathbf{0}, & \text{otherwise.} \end{cases}$$

Key mathematical properties of RWG basis functions:
1. **Continuous normal current across shared edge $e$**: $\mathbf{f}_e \cdot \hat{\mathbf{n}}_e = 1$ along edge $e$, so total current flowing from $T_e^+$ into $T_e^-$ is exactly $I_{\text{cross}, e} = l_e I_e$ with **zero spurious line charges**.
2. **Zero normal component on outer metal edges**: Automatically enforces the boundary condition $\mathbf{J}_s \cdot \hat{\mathbf{n}} = 0$ on open conductor edges.
3. **Piecewise-constant surface divergence**: $\nabla_s \cdot \mathbf{f}_e = \pm \frac{l_e}{A_e^\pm}$ on $T_e^\pm$, ensuring exact charge conservation ($\iint \nabla_s \cdot \mathbf{f}_e\, dS = 0$).

### Periodic Boundary Edge Folding under Oblique Floquet Incidence
For a periodic edge straddling a unit-cell wall with shift vector $\mathbf{S}_e = (s_x P_x, s_y P_y)$ where $s_x, s_y \in \{0, +1\}$ (so $T_e^- + \mathbf{S}_e$ physically touches $T_e^+$), Floquet periodicity $\mathbf{J}_s(\mathbf{r} + \mathbf{L}_{mn}) = \mathbf{J}_s(\mathbf{r})\,e^{-j\mathbf{k}_{t0}\cdot\mathbf{L}_{mn}}$ folds the $T_e^-$ half back into the home unit cell with exact phase factor:

$$\mathbf{f}_e^{\text{per}}(\mathbf{r}) = \mathbf{f}_e^+(\mathbf{r})\,\mathbf{1}_{T_e^+} + e^{+j(s_x k_{x0} P_x + s_y k_{y0} P_y)}\,\mathbf{f}_e^-(\mathbf{r})\,\mathbf{1}_{T_e^-}.$$

This allows continuous metallic sheets (such as Salisbury screens, inductive meshes, and connected FSS grids) to carry exact Floquet currents across unit-cell boundaries at arbitrary oblique angles $(\theta, \phi)$.

### Signed Multi-Edge Delta-Gap Lumped Port Coupling
When a lumped element (`LumpedPortSpec`) spans multiple collinear RWG edges $\{k \in \mathcal{E}_{\text{port}}\}$, arbitrary triangle indexing can assign opposite edge normals $\hat{\mathbf{n}}_k$ to adjacent edges. `build_lumped_port_vectors` aligns every edge against a consistent port normal $\hat{\mathbf{n}}_{\text{port}} = (-\hat{t}_y, \hat{t}_x)$:

$$s_k = \operatorname{sign}\!\big((\mathbf{m}_k - \mathbf{v}_k^+) \cdot \hat{\mathbf{n}}_{\text{port}}\big) \in \{+1, -1\}, \qquad c_k = s_k l_k, \qquad I_{\text{port}} = \sum_{k \in \mathcal{E}_{\text{port}}} c_k I_k.$$

Testing the localized delta-gap electric field $\mathbf{E}_t^{\text{lumped}} = Z_{\text{load}}(\omega)\,I_{\text{port}}\,\delta(n)\,\hat{\mathbf{n}}_{\text{port}}$ with $\mathbf{f}_k^*$ adds a symmetric, strictly passive rank-1 impedance update:

$$\mathbf{Z}_{\text{lumped}}(\omega) = Z_{\text{load}}(\omega)\,\mathbf{c}\,\mathbf{c}^T.$$

---

# Chapter 4: Full-Wave Electromagnetic Solver Theory

`metasurface-sim` implements three mathematically independent periodic full-wave Maxwell solvers. Having three distinct formulations—a **2D Surface Integral Equation (RWG EFIE-MoM)**, a **Fourier Modal Method (2D/Anisotropic RCWA)**, and a **3D Volumetric Finite-Element Method (NGSolve $H(\text{curl})$ FEM)**—allows rigorous self-verification of any metasurface design without relying on a single numerical discretization.

---

## 4.1 Overflow-Safe Multilayer Periodic Spectral Dyadic Green's Function (`multilayer_green.py`)

For a doubly periodic array of periods $(P_x, P_y)$ illuminated at polar angle $\theta$ and azimuth $\phi$, the Floquet spatial-harmonic transverse wavevectors are:

$$\mathbf{k}_{mn} = (k_{x,m},\; k_{y,n}) = \left(k_0\sin\theta\cos\phi + \frac{2\pi m}{P_x},\; k_0\sin\theta\sin\phi + \frac{2\pi n}{P_y}\right), \qquad m, n \in [-M, M].$$

For each harmonic $\mathbf{k}_{mn}$ ($k_t = \|\mathbf{k}_{mn}\|$), we define the orthonormal in-plane TM/TE polarization basis:

$$\hat{\mathbf{u}}_{\text{TM}} = \frac{(k_x, k_y)}{k_t}, \qquad \hat{\mathbf{u}}_{\text{TE}} = \frac{(-k_y, k_x)}{k_t} \qquad (\text{at } k_t = 0:\; \hat{\mathbf{u}}_{\text{TM}} = \hat{\mathbf{x}},\; \hat{\mathbf{u}}_{\text{TE}} = \hat{\mathbf{y}}).$$

### TE and TM Transmission-Line Wave Admittances
In homogeneous layer $\ell$ with permittivity $(\varepsilon_t, \varepsilon_z)$ and permeability $\mu_r$, defining the equivalent transmission-line voltage $\mathbf{V} = \tilde{\mathbf{E}}_t$ and current $\mathbf{I} = \tilde{\mathbf{H}}_t \times \hat{\mathbf{z}}$ yields decoupled 1D transmission lines for TE and TM polarizations:

$$k_{z,\text{TE}} = \sqrt{k_0^2 \varepsilon_t \mu_r - k_t^2}, \qquad Y_{\text{TE}} = \frac{k_{z,\text{TE}}}{k_0 \eta_0 \mu_r}$$

$$k_{z,\text{TM}} = \sqrt{k_0^2 \varepsilon_t \mu_r - \frac{\varepsilon_t}{\varepsilon_z} k_t^2}, \qquad Y_{\text{TM}} = \frac{k_0 \varepsilon_t}{\eta_0 k_{z,\text{TM}}}$$

with passive square-root branch $\operatorname{Im}(k_z) \le 0$ (and $\operatorname{Re}(k_z) \ge 0$ when $\operatorname{Im}(k_z) = 0$).

### Overflow-Safe Wave-Amplitude Recursion
Naive transfer-matrix implementations using $\cos(k_z d)$ or $\sinh(k_z d)$ overflow floating-point arithmetic (`exp(+500) = inf`) on high-order evanescent Floquet modes or thick dielectric stacks. `multilayer_green.py` instead uses bounded layer propagation factors $P_\ell = e^{-j k_{z,\ell} d_\ell}$ ($|P_\ell| \le 1$ **always**) and local reflection coefficients $\Gamma_{\text{dn},\ell}$, $\Gamma_{\text{up},\ell}$:

1. **Reflection sweeps**: Using interface Fresnel reflection $r_{a,b} = \frac{Y_a - Y_b}{Y_a + Y_b}$, propagate $\Gamma_{\text{dn}}$ bottom-to-top ($\Gamma_{\text{dn},\ell}^{\text{top}} = \Gamma_{\text{dn},\ell}^{\text{bot}} P_\ell^2$) and $\Gamma_{\text{up}}$ top-to-bottom ($\Gamma_{\text{up},\ell}^{\text{bot}} = \Gamma_{\text{up},\ell}^{\text{top}} P_\ell^2$).
2. **Self-interface spectral impedance (zero $0/0$ singularity even on PEC cavities)**:
   $$Z_{\text{eq}}(q) = \frac{1}{Y_{\text{up}}(q) + Y_{\text{dn}}(q)} = \frac{(1 + \Gamma_{\text{up},q}^{\text{bot}})(1 + \Gamma_{\text{dn},q}^{\text{bot}})}{2 Y_q \,(1 - \Gamma_{\text{up},q}^{\text{bot}} \Gamma_{\text{dn},q}^{\text{bot}})}.$$
3. **Inter-plane mutual coupling $Z_{pq}$ ($p \ne q$)**: Propagating upward wave amplitude $B_q^+ = \frac{1 + \Gamma_{\text{dn},q}^{\text{bot}}}{2 Y_q(1 - \Gamma_{\text{up},q}^{\text{bot}}\Gamma_{\text{dn},q}^{\text{bot}})}$ (for $p > q$) or downward amplitude $A_{q-1}^-$ (for $p < q$) cancels all $(1+\Gamma)$ factors analytically, guaranteeing exact reciprocity $\overline{\mathbf{Z}}_{pq}(\mathbf{k}_{mn}) = \overline{\mathbf{Z}}_{qp}^T(\mathbf{k}_{mn})$ to machine precision ($<10^{-14}$) even for $|k_z d| > 500$.

The Cartesian $2 \times 2$ spectral impedance dyadic mapping sheet current $\tilde{\mathbf{J}}_{s,q}$ on interface $q$ to scattered tangential field $-\tilde{\mathbf{E}}_{t,p}^{\text{scat}}$ on interface $p$ is:

$$\overline{\mathbf{Z}}_{pq}(\mathbf{k}_{mn}) = Z_{pq}^{\text{TM}}\,\hat{\mathbf{u}}_{\text{TM}}\hat{\mathbf{u}}_{\text{TM}}^T + Z_{pq}^{\text{TE}}\,\hat{\mathbf{u}}_{\text{TE}}\hat{\mathbf{u}}_{\text{TE}}^T.$$

---

## 4.2 Conformal Periodic RWG EFIE-MoM Solver (`rwg_mom.py`)

### Galerkin Spectral-Domain EFIE
Enforcing the tangential electric field boundary condition $\mathbf{E}_t^{\text{bare}} + \mathbf{E}_t^{\text{scat}} = Z_{s,p}\mathbf{J}_{s,p} + \mathbf{E}_t^{\text{lumped}}$ on every patterned plane $p$, expanding $\mathbf{J}_{s,q}(\mathbf{r}) = \sum_j I_{q,j}\mathbf{f}_{q,j}^{\text{per}}(\mathbf{r})$, testing with $\mathbf{f}_{p,i}^{\text{per}*}(\mathbf{r})$, and applying Parseval's identity yields the block linear system $\mathbf{Z}\mathbf{I} = \mathbf{V}$:

$$\mathbf{Z}_{(p,i),(q,j)} = \frac{1}{P_x P_y} \sum_{m,n} \tilde{\mathbf{f}}_{p,i}^*(\mathbf{k}_{mn}) \cdot \overline{\mathbf{Z}}_{pq}(\mathbf{k}_{mn}) \cdot \tilde{\mathbf{f}}_{q,j}(\mathbf{k}_{mn}) + \delta_{pq}\left[ Z_{s,p}(\omega) M_{ij}^{(p)} + \sum_{\text{port } r} Z_{\text{load},r}(\omega)\,c_{r,i} c_{r,j} \right]$$

$$V_{p,i} = \tilde{\mathbf{f}}_{p,i}^*(\mathbf{k}_{00}) \cdot \mathbf{E}_{0,p}^{\text{bare}}.$$

### Exact Analytic Triangle Fourier Transform (`_simplex_iu`)
Evaluating $\tilde{\mathbf{f}}_e(\mathbf{k}) = \iint \mathbf{f}_e^{\text{per}}(\mathbf{r})\,e^{+j\mathbf{k}\cdot\mathbf{r}}\,dS$ on each half-triangle $(\mathbf{r}_0, \mathbf{r}_1, \mathbf{r}_2)$ in barycentric coordinates $(u, v) \in \Delta$ cancels the triangle area $2A_T$ analytically:

$$\iint_T \mathbf{f}^\pm(\mathbf{r})\,e^{+j\mathbf{k}\cdot\mathbf{r}}\,dS = \pm l_e\,e^{+j\mathbf{k}\cdot\mathbf{r}_0}\Big[ (\mathbf{r}_1 - \mathbf{r}_0)\,I_u(\alpha, \beta) + (\mathbf{r}_2 - \mathbf{r}_0)\,I_u(\beta, \alpha) \Big]$$

where $\alpha = \mathbf{k}\cdot(\mathbf{r}_1 - \mathbf{r}_0)$, $\beta = \mathbf{k}\cdot(\mathbf{r}_2 - \mathbf{r}_0)$, and:

$$I_u(\alpha, \beta) = \iint_\Delta u\,e^{j(\alpha u + \beta v)}\,du\,dv = \frac{e^{j\beta} G(j(\alpha - \beta)) - G(j\alpha)}{j\beta}, \qquad G(z) = \frac{(z - 1)e^z + 1}{z^2}.$$

Because $G(z)$ is entire (smooth at $z = 0$ with $G(0) = 1/2$), this identity eliminates the classic $\alpha \approx \beta$ cancellation singularity entirely! For $|\beta| < 0.05$, `_simplex_iu` switches to 8-point Gauss–Legendre quadrature ($|\alpha| < 8$) or stable upward recursion on $K_m(j\alpha)$ ($|\alpha| \ge 8$), achieving $< 10^{-14}$ accuracy everywhere. Compiled with `@numba.njit(parallel=True)` and precomputed once for normal-incidence sweeps, per-frequency matrix assembly reduces to four BLAS `ZGEMM` calls.

### Exact Surface-Impedance Gram Matrix & Relative Convergence Rule
- **Gram Matrix**: $M_{ij} = \iint \mathbf{f}_i^* \cdot \mathbf{f}_j\, dS$ is evaluated via the 3-edge-midpoint triangle Gauss rule, which is **100% exact** for quadratic integrands.
- **Spectral Relative Convergence**: In spectral-domain MoM, truncating Floquet harmonics below the RWG spatial bandwidth makes the spectral matrix $\mathbf{Z}_{\text{spec}}$ rank-deficient, creating spurious null-space currents on low-loss copper. Leaving `n_harmonics=None` automatically enforces $(2M + 1)^2 \ge 3 N_{\text{edges,max}}$, guaranteeing clean physical convergence.

### Vertical Metallic Vias (`ViaSpec`)
Vertical vias of height $h$ and radius $a$ connecting interfaces are modeled using the Goldfarb–Pucel (IEEE MGWL 1991) cylindrical inductance plus skin-effect resistance:

$$L_{\text{via}} = \frac{\mu_0}{2\pi}\left[ h\ln\!\left(\frac{h + \sqrt{a^2 + h^2}}{a}\right) + \frac{3}{2}\left(a - \sqrt{a^2 + h^2}\right) \right], \qquad R_{\text{via}} = \frac{h}{2\pi a \sigma \min(\delta, a/2)}.$$

---

## 4.3 Enhanced 2D / Anisotropic RCWA Solver (`rcwa.py`)

Using normalized coordinates $\tilde{z} = k_0 z$, $\tilde{\mathbf{k}}_t = \mathbf{k}_t / k_0$, and normalized magnetic field $\tilde{\mathbf{H}} = -j\eta_0\mathbf{H}$, Maxwell's curl equations under $e^{+j\omega t}$ take the symmetric form $\tilde{\nabla}\times\mathbf{E} = \bar{\mu}_r\tilde{\mathbf{H}}$ and $\tilde{\nabla}\times\tilde{\mathbf{H}} = \bar{\varepsilon}_r\mathbf{E}$. Eliminating $E_z$ and $\tilde{H}_z$ in the 2D Fourier basis yields the coupled first-order ODE system:

$$\frac{\partial}{\partial\tilde{z}}\begin{bmatrix}\mathbf{e}_x \\ \mathbf{e}_y\end{bmatrix} = \mathbf{P}\begin{bmatrix}\tilde{\mathbf{h}}_x \\ \tilde{\mathbf{h}}_y\end{bmatrix}, \qquad \frac{\partial}{\partial\tilde{z}}\begin{bmatrix}\tilde{\mathbf{h}}_x \\ \tilde{\mathbf{h}}_y\end{bmatrix} = \mathbf{Q}\begin{bmatrix}\mathbf{e}_x \\ \mathbf{e}_y\end{bmatrix}, \qquad \frac{\partial^2}{\partial\tilde{z}^2}\begin{bmatrix}\mathbf{e}_x \\ \mathbf{e}_y\end{bmatrix} = \underbrace{(\mathbf{P}\mathbf{Q})}_{\mathbf{\Omega}^2}\begin{bmatrix}\mathbf{e}_x \\ \mathbf{e}_y\end{bmatrix}$$

where for diagonal anisotropic permittivity $(\mathbf{E}_{xx}, \mathbf{E}_{yy}, \mathbf{E}_{zz})$ and permeability $\mu_r$:

$$\mathbf{P} = \begin{bmatrix} \mathbf{K}_x \mathbf{E}_{zz}^{-1} \mathbf{K}_y & \mu_r\mathbf{I} - \mathbf{K}_x \mathbf{E}_{zz}^{-1} \mathbf{K}_x \\ \mathbf{K}_y \mathbf{E}_{zz}^{-1} \mathbf{K}_y - \mu_r\mathbf{I} & -\mathbf{K}_y \mathbf{E}_{zz}^{-1} \mathbf{K}_x \end{bmatrix}, \qquad \mathbf{Q} = \begin{bmatrix} \mu_r^{-1}\mathbf{K}_x\mathbf{K}_y & \mathbf{E}_{yy} - \mu_r^{-1}\mathbf{K}_x^2 \\ \mu_r^{-1}\mathbf{K}_y^2 - \mathbf{E}_{xx} & -\mu_r^{-1}\mathbf{K}_x\mathbf{K}_y \end{bmatrix}.$$

- **Li's Inverse Fourier Factorization Rule (1997)**: For patterned volumetric dielectrics (`DielectricInclusion`), $\mathbf{E}_{zz}$ uses direct 2D Toeplitz convolution $\llbracket \varepsilon_z \rrbracket$, while $\mathbf{E}_{xx}$ applies the inverse rule ($\llbracket 1/\varepsilon_x \rrbracket_x^{-1}$) along $x$ and direct transform along $y$ (and vice versa for $\mathbf{E}_{yy}$), dramatically accelerating convergence on high-index silicon/$\text{TiO}_2$ pillars.
- **Fast Homogeneous Anisotropic Layer Path**: Unpatterned homogeneous isotropic/biaxial layers decouple into $N_m$ independent $2\times 2$ eigenproblems ($O(N_m)$ instead of $O(N_m^3)$).
- **Redheffer Star Product S-Matrix Cascade**: Every layer is referenced to a zero-thickness free-space gap $(\mathbf{W}_0 = \mathbf{I}, \mathbf{V}_0 = \mathbf{Q}_0\mathbf{\Lambda}_0^{-1})$ with bounded propagator $\mathbf{X} = \operatorname{diag}(e^{-\lambda k_0 d})$ ($\operatorname{Re}(\lambda) \ge 0$), eliminating numerical overflow.
- **Exact Zero-Thickness Patterned Sheet S-Matrix**: Patterned conductive/graphene/resistive sheets are inserted directly into the Redheffer cascade via the jump condition $\tilde{\mathbf{h}}^+ - \tilde{\mathbf{h}}^- = -j\eta_0\mathbf{J}_{\text{rot}}\llbracket \sigma_s \rrbracket\mathbf{e}_t$:
  $$\mathbf{S}_{12} = \mathbf{S}_{21} = \big(2\mathbf{V}_0 - j\eta_0\mathbf{J}_{\text{rot}}\llbracket \sigma_s \rrbracket\big)^{-1}(2\mathbf{V}_0), \qquad \mathbf{S}_{11} = \mathbf{S}_{22} = \mathbf{S}_{12} - \mathbf{I}.$$

---

## 4.4 3D Volumetric Periodic $H(\text{curl})$ FEM Cross-Validator (`fem_ngsolve.py`)

When `ngsolve` is installed (`pip install metasurface-sim[fem]`), `solve_fem_ngsolve` constructs a true 3D periodic tetrahedral unit-cell mesh via OpenCASCADE (`netgen.occ`), enforces exact periodic face identifications (`IdentificationType.PERIODIC`) on $x = \pm P_x/2$ and $y = \pm P_y/2$, and solves Maxwell's vector wave equation on order-2 Nédélec $H(\text{curl})$ elements for the Bloch envelope $\mathbf{u}(\mathbf{r}) = \mathbf{E}(\mathbf{r})\,e^{+j\mathbf{k}_{t0}\cdot\mathbf{r}}$:

$$\int_\Omega \left[ \mu_r^{-1}(\nabla_{\mathbf{k}} \times \mathbf{u})\cdot(\nabla_{-\mathbf{k}} \times \mathbf{v}) - k_0^2 (\bar{\varepsilon}_r \mathbf{u})\cdot\mathbf{v} \right] d\Omega + j k_0 \int_{\Gamma_{\text{ports}}} \mathbf{u}_t \cdot \overline{\mathbf{y}}_0 \cdot \mathbf{v}_t \, dS + \sum_p j k_0 \frac{\eta_0}{Z_{s,p}} \int_{\Gamma_p} \mathbf{u}_t \cdot \mathbf{v}_t \, dS = 2 j k_0 \int_{\Gamma_{\text{top}}} \mathbf{E}^{\text{inc}} \cdot \overline{\mathbf{y}}_0 \cdot \mathbf{v}_t \, dS$$

where $\nabla_{\pm\mathbf{k}}\times\mathbf{w} = \nabla\times\mathbf{w} \mp j\mathbf{k}_{t0}\times\mathbf{w}$ handles arbitrary oblique incidence $(\theta, \phi)$, PEC planes/grounds are enforced as exact Dirichlet constraints (`dirichlet=...`), finite-impedance sheets use internal-face IBCs (`ds(...)`), high-index dielectric inclusions automatically refine local tetrahedral size as $h_{\max}/\sqrt{\varepsilon_r}$, and complex specular reflection/transmission coefficients are phase-de-embedded by $e^{+2j k_{z0} h_{\text{air}}}$.

---

## 4.5 Multilayer Periodic Aperture MFIE-MoM Solver (`aperture_mfie.py`, v1.1.0)

For slotted screens and narrow-aperture frequency-selective / chiral metasurfaces where the metallic fill factor approaches unity (e.g., narrow twisted V-slots in a full copper sheet), discretizing electric currents $\mathbf{J}_s$ over the metallic complement requires thousands of RWG edges and high Floquet orders. `solve_aperture_mfie` solves the dual **Magnetic Field Integral Equation (MFIE)** using Schelkunoff's equivalence principle:

1. Close every patterned aperture $\Omega_p^{\text{ap}} = \text{Cell} \setminus \Omega_p^{\text{metal}}$ with a PEC sheet and place opposite equivalent magnetic surface currents $\mathbf{M}_p^\pm = \pm \mathbf{E}_{t,p} \times \hat{\mathbf{z}}$ on its upper and lower faces, guaranteeing tangential $\mathbf{E}_t$ continuity automatically.
2. Expand $\mathbf{M}_p(\mathbf{r}) = \sum_j V_{p,j}\,\mathbf{f}_{p,j}^{\text{per}}(\mathbf{r})$ strictly on the narrow aperture triangles (typically $10\text{–}20\times$ fewer DOF than EFIE) with zero-normal boundary condition along the surrounding PEC walls.
3. Enforce tangential $\mathbf{H}_t$ continuity across each aperture via the overflow-safe multilayer short-circuit cavity admittance dyadic $\overline{\mathbf{Y}}_{pq}(\mathbf{k}_{mn})$:
   $$\mathbf{Y}_{(p,i),(q,j)} = \frac{1}{P_x P_y}\sum_{m,n} \tilde{\mathbf{f}}_{p,i}^*(\mathbf{k}_{mn}) \cdot \overline{\mathbf{Y}}_{pq}(\mathbf{k}_{mn}) \cdot \tilde{\mathbf{f}}_{q,j}(\mathbf{k}_{mn}), \qquad \mathbf{Y}\mathbf{V} = \mathbf{I}^{\text{sc}}$$
   where $\mathbf{I}^{\text{sc}}$ is the short-circuit tangential magnetic field induced by the incident plane wave (top or bottom illumination) on the PEC-closed screen.

By electromagnetic duality, complementary patch (EFIE) and slot (MFIE) free-standing screens satisfy exact Babinet duality ($R_{xx}^{\text{slot}} + T_{yy}^{\text{patch}} = 0$, $R_{yy}^{\text{slot}} + T_{xx}^{\text{patch}} = 0$, $R_{xy}^{\text{slot}} = T_{xy}^{\text{patch}}$) to machine precision ($\sim 10^{-14}$).

---

## 4.6 Unified Scattering Observables (`SimulationResult`)

All four solvers output the identical `SimulationResult` container:

- **Power-Normalized Specular $2\times 2$ Jones Matrices**: $(R_{xx}, R_{xy}, R_{yx}, R_{yy})$ and $(T_{xx}, T_{xy}, T_{yx}, T_{yy})$. At oblique $\theta > 0$, index $0$ corresponds to TM ($\mathbf{E}_t^{\text{inc}} = \cos\theta\,\hat{\mathbf{u}}_{\text{TM}}$) and index $1$ to TE ($\mathbf{E}_t^{\text{inc}} = \hat{\mathbf{u}}_{\text{TE}}$), normalized so both carry identical incident $z$-power $P_z^{\text{inc}} = \frac{\cos\theta}{2\eta_0}$.
- **Higher-Order Propagating Floquet Grating Lobes**: Every propagating harmonic $m \ne (0,0)$ with $k_{z0,m} > 0$ contributes exact normalized power $\frac{1}{\cos\theta}\big(\frac{k_0}{k_{z0,m}}|E_{\text{TM},m}|^2 + \frac{k_{z0,m}}{k_0}|E_{\text{TE},m}|^2\big)$ to `p_grating_ref` and `p_grating_trans`; call `floquet_diffraction_angles(px, py)` to compute exact mode cut-on frequencies and bistatic angles $\theta_{m,n}(f)$.
- **Co-Only vs. True Physical Absorption**:
  $$A_{\text{co},x} = 1 - |R_{xx}|^2 - |T_{xx}|^2, \qquad A_{\text{true},x} = 1 - |R_{xx}|^2 - |R_{yx}|^2 - |T_{xx}|^2 - |T_{yx}|^2 - P_{\text{grating,ref},x} - P_{\text{grating,trans},x}.$$
- **Polarization Conversion Ratio (PCR), Total Efficiency ($\eta_{\text{CPC}}$) & Extinction Ratio (PER)**: $\text{PCR}_x = \frac{|R_{yx}|^2}{|R_{xx}|^2 + |R_{yx}|^2}$, $\eta_{\text{CPC},x} = |R_{yx}|^2$ (distinguishing lossless vs. FR-4-dissipated polarizers), and `per_ref_x_db` / `per_ref_y_db` (dB).
- **Zero-Cost Polarization-Angle Sweep**: `polarization_angle_sweep(phi_pol_deg)` analytically rotates incident linear polarization $\phi_{\text{pol}} \in [0^\circ, 90^\circ]$ at normal incidence without extra solves.
- **Circular Polarization (IEEE RHCP/LHCP) & Axial Ratio**:
  $$\text{AR}_{\text{dB}} = 20\log_{10}\!\left(\frac{1}{|\tan\chi|}\right), \qquad \chi = \frac{1}{2}\arcsin\!\left(\frac{2\operatorname{Im}(E_x^* E_y)}{|E_x|^2 + |E_y|^2}\right).$$
- **Asymmetric Transmission (AT)**: $\Delta_{\text{lin}}^x = |T_{yx}|^2 - |T_{xy}|^2$ and $\Delta_{\text{circ}} = |T_{RL}|^2 - |T_{LR}|^2$.
- **Diagonal $u$-$v$ Decomposition**: $R_{uu} = \frac{1}{2}(R_{xx}+R_{yy}+R_{xy}+R_{yx})$, $R_{vv} = \frac{1}{2}(R_{xx}+R_{yy}-R_{xy}-R_{yx})$, $\Delta\phi_{uv} = \arg(R_{uu}/R_{vv})$.
- **Physical Sanity Diagnostics**: `max_passivity_violation = max(0, max(-A_true))` and single-side reflection reciprocity `max_reciprocity_error = max(|R_xy - R_yx|)` (bi-directional Lorentz transmission reciprocity $T_{xy}^{\text{top}} = T_{yx}^{\text{bottom}}$ is verified directly by comparing `incidence_side="top"` and `incidence_side="bottom"`).

---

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

---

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

---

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

![Demo 01 — 3-Way Cross-Validation on Salisbury Screen](assets/demos/demo_01/fig_salisbury_3way.png)

![Demo 01 — NRW/Smith Effective Parameter Retrieval on Lossy FR-4 Slab](assets/demos/demo_01/fig_nrw_fr4_slab.png)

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

![Demo 02 — Zhou 2019 Co-Only vs. True Absorption & PCR](assets/demos/demo_02/fig_zhou2019_scattering_pcr.png)

![Demo 02 — Zhou 2019 Reconstructed 2D Surface Current Density at Peak PCR](assets/demos/demo_02/fig_zhou2019_surface_current.png)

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

![Demo 03 — Exact Per-Channel Power-Loss Breakdown](assets/demos/demo_03/fig_resistor_power_loss.png)

![Demo 03 — Full-Wave vs. Fitted Series-RLC Equivalent Circuit](assets/demos/demo_03/fig_resistor_rlc_fit.png)

![Demo 03 — 2D Parametric Sweep Heatmap of Absorption vs. SMD Resistance](assets/demos/demo_03/fig_resistor_r_sweep.png)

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

![Demo 04 — Graphene THz Absorption Tunability Heatmap vs. Fermi Level](assets/demos/demo_04/fig_graphene_tunability_heatmap.png)

---

## 7.5 Demo 05: All-Dielectric Silicon Mie Pillar Array & Biaxial Crystal (RCWA vs. 3D FEM)
**Script:** `examples/demo_05_all_dielectric_3way_fem.py`

Cross-validates two completely independent volumetric Maxwell formulations—**2D Li-factorized RCWA** (`81` harmonics, **0.60 s**) and **3D Volumetric NGSolve Order-2 $H(\text{curl})$ FEM** (`37,320` DOFs, local $1/\sqrt{\varepsilon_r}$ mesh refinement)—on a high-index silicon ($\varepsilon_r = 11.7$) square pillar array (`5×5×3.5 mm` in `10 mm` period) and a biaxial anisotropic crystal ($\varepsilon_x = 2.5, \varepsilon_y = 6.0, \varepsilon_z = 4.0$):

- **Silicon Mie Pillar Array (`rcwa` vs. `fem` across 6–18 GHz):**
  - **`RMSE(|R_xx|) = 0.0023` (0.23%!)**, **`Max Abs Error = 0.0028`**, **`Pearson r = 1.0000`**, **`Peak Shift = 0.00%`**, **PASS**.
- **Biaxial Anisotropic Crystal (`rcwa` vs. `fem` across 6–16 GHz):**
  - Maximum birefringence $|R_{xx} - R_{yy}| = 0.436$, zero cross-pol ($0.0$), `RMSE(R_xx) = 0.00115`, `RMSE(R_yy) = 0.01625`.

![Demo 05 — All-Dielectric Silicon Mie Pillar Array: 2D Li-RCWA vs. 3D Volumetric NGSolve FEM](assets/demos/demo_05/fig_silicon_pillar_rcwa_vs_fem.png)

---

## 7.6 Demo 06: Figure 1 Image-to-Simulation Workflow
**Script:** `examples/demo_06_figure1_image_to_simulation.py`

Demonstrates going from a **raw raster PNG of a paper's Figure 1** (golden $45^\circ$-rotated split-ring resonator on green FR-4) directly to conformal vector CAD, symmetry risk diagnosis, full-wave RWG EFIE-MoM simulation, and CST/HFSS verification scripts—with **zero manual CAD redrawing**:

- **Automated Image Trace (`mode="hsv_gold"`):** `1 polygon, fill_fraction = 28.0%`.
- **Automated Symmetry Diagnosis:** `C4_IoU = 0.870`, `Mx_IoU = 0.870`, `My_IoU = 0.870`, `Diag_IoU = 1.000` $\implies$ **`Cross-Pol Risk = HIGH`**.
- **Direct Full-Wave RWG EFIE-MoM on Traced Geometry (34 freqs in 0.57 s):**
  - Peak naive $A_{\text{co}} = \mathbf{98.3\%}$ vs. true physical $A_{\text{true}} = \mathbf{56.0\%}$, **Peak PCR = `97.8%`**!

![Demo 06 — Input Figure 1 Image vs. Traced Vector Shapely Geometry & Symmetry Verdict](assets/demos/demo_06/fig_traced_overlay.png)

![Demo 06 — Full-Wave RWG EFIE-MoM Response Computed Directly from Traced Figure 1 Image](assets/demos/demo_06/fig_traced_simulation.png)

---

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
