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
