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
