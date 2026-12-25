# metasurface-sim

**Publication-grade hybrid Python electromagnetic simulator for benchmarking periodic microwave and terahertz metasurfaces.**

Built for independent verification of published metasurface absorbers, polarization converters, all-dielectric Mie/grating structures, chiral/asymmetric transmitters, and tunable THz/microwave designs (`exp(+j*omega*t)` convention throughout).

## Features (Milestones 1 & 2)

- **Three Independent Periodic EM Solvers (Shared `SimulationResult` API):**
  1. **Conformal Periodic RWG EFIE-MoM** (`solve_rwg_mom`): Numba-JIT closed-form triangle Fourier transforms + BLAS `ZGEMM` + exact multilayer spectral Green's function + native delta-gap lumped RLC/PIN/varactor ports + vertical vias.
  2. **Enhanced 2D / Anisotropic RCWA** (`solve_rcwa`): Li's inverse Fourier factorization rule for patterned volumetric dielectrics, exact full-tensor diagonal anisotropy $(\varepsilon_{xx}, \varepsilon_{yy}, \varepsilon_{zz})$, overflow-safe Redheffer Star Product S-matrix cascade, and exact zero-thickness sheet-admittance S-matrices.
  3. **3D Volumetric Periodic $H(\text{curl})$ FEM Cross-Validator** (`solve_fem_ngsolve`, optional `pip install metasurface-sim[fem]`): NGSolve Nédélec edge elements on true 3D periodic tetrahedral meshes with Bloch-shifted oblique incidence, extruded 3D `DielectricInclusion`s, PEC Dirichlet surfaces, and finite-impedance IBC sheets.
- **Dispersive, Anisotropic & Tunable Material Library** (`metasurface_sim.materials`):
  - `ConstantDielectric`, causal `DjordjevicSarkarDielectric`, `AnisotropicDielectric`, `TabulatedDielectric`, `PEC`, `ResistiveSheet`, finite-thickness `LossyMetal`, `DrudeMetal`, Kubo `GrapheneKubo`, `VO2Model`, `InSbModel`, `LumpedLoad`.
- **Quantitative Benchmark & Publication-Audit Harness** (`metasurface_sim.benchmark`):
  - CST/HFSS Touchstone `.s2p` / `.s4p` reader & writer (`RI`/`MA`/`DB`), WebPlotDigitizer CSV loader, RMSE / MAE / Pearson $r$ / resonance peak shift ($\Delta f_{\text{res}}$), automated `A_co` vs. `A_true` cross-pol omission audit, mesh/harmonic convergence studies, and multi-solver cross-validation reports.

## Quick Start

```bash
pip install -e ".[fem,dev]"
msim list-presets
msim run --preset zhou_2019_wrcm --solver rwg_mom --s2p-out zhou2019.s2p
msim cross-validate --preset diagonal_cutwire --solvers rwg_mom,fem --metric pcr_x
msim cross-validate --preset all_dielectric_grating --solvers rcwa,fem --metric abs_rxx
msim converge --preset symmetric_patch --solver rwg_mom
```

```python
import numpy as np
from metasurface_sim import cross_validate_solvers, get_preset

stack = get_preset("diagonal_cutwire").builder()
report = cross_validate_solvers(
    stack, np.linspace(10.0, 14.0, 5), solvers=["rwg_mom", "fem"], metric="pcr_x"
)
print(report.to_markdown())
```

## License

MIT License — see [LICENSE](LICENSE).
