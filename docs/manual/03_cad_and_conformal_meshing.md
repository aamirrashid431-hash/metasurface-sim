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
