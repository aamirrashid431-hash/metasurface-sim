# metasurface-sim

**Publication-grade Python electromagnetic simulator for benchmarking periodic microwave and terahertz metasurfaces.**

Built for independent verification of published metasurface absorbers, polarization converters, chiral/asymmetric transmitters, and tunable THz/microwave designs (`exp(+j*omega*t)` convention throughout).

## Features (Milestone 1)

- **Dispersive, Anisotropic & Tunable Material Library** (`metasurface_sim.materials`):
  - Dielectrics: `ConstantDielectric`, causal wideband `DjordjevicSarkarDielectric` (FR-4/Rogers), `AnisotropicDielectric`, `TabulatedDielectric` (CSV).
  - Conductors & Tunable Sheets: `PEC`, `ResistiveSheet`, exact finite-thickness `LossyMetal`, `DrudeMetal` (Au/Cu), Kubo-formula `GrapheneKubo` (intraband + interband), phase-change `VO2Model`, thermally tunable `InSbModel`.
  - Lumped Circuit Elements: `LumpedLoad` (series/parallel SMD RLC, PIN diode ON/OFF, varactors).
- **Declarative Shapely CAD & Conformal Periodic RWG Mesher** (`metasurface_sim.geometry`):
  - Parametric primitives (`rect`, `circle`, `ring`, `square_ring`, `split_ring`, `cross`, `l_shape`, arbitrary polygons, boolean `union`/`difference`, rotations).
  - Conformal GEOS Constrained Delaunay triangulation + Rivara longest-edge bisection with synchronized periodic-wall splits (zero staircasing on curves and diagonal strips) and collinear delta-gap lumped-port edge slicing.
- **Exact Overflow-Safe Multilayer Periodic Spectral Dyadic Green's Function** (`metasurface_sim.solvers.multilayer_green`):
  - Arbitrary $N$-layer dielectric stacks, arbitrary $M$ patterned planes (self and mutual coupling), oblique $(\theta, \phi)$ incidence, PEC/lossy ground plane or ungrounded transmissive stacks.
- **Conformal Periodic RWG EFIE-MoM Solver** (`metasurface_sim.solvers.rwg_mom`):
  - Numba-JIT closed-form triangle Fourier transforms + BLAS `ZGEMM` Galerkin assembly.
  - Full $2\times 2$ specular Jones $R$ and $T$ matrices, higher-order propagating Floquet grating-lobe powers, $A_{\text{co}}$ vs. $A_{\text{true}}$, PCR, circular polarization & Axial Ratio, Asymmetric Transmission (AT), $u$-$v$ diagonal decomposition, passivity & reciprocity residuals, native delta-gap lumped ports, and vertical metallic vias.

## Quick Start

```bash
pip install -e .
msim list-presets
msim run --preset salisbury_screen
msim run --preset zhou_2019_wrcm --out zhou2019.csv
msim material-info graphene --freq-ghz 1000
```

```python
import numpy as np
from metasurface_sim import get_preset, solve_rwg_mom

stack = get_preset("diagonal_cutwire").builder()
res = solve_rwg_mom(stack, np.linspace(6.0, 18.0, 37), n_harmonics=8)
print(res.summary_dict())
```

## License

MIT License — see [LICENSE](LICENSE).
