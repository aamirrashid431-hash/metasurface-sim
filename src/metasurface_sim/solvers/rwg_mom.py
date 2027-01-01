"""Conformal Periodic RWG Triangle-Mesh EFIE-MoM Solver (Numba + BLAS ZGEMM accelerated).

Solves arbitrary multilayer periodic metasurfaces with:
  - Conformal triangular RWG basis functions (zero staircasing on curves/diagonals)
  - Exact closed-form triangle Fourier transform via analytic phi/G functions
  - Exact periodic boundary edge pairing with oblique Floquet phase shift
  - Exact multilayer spectral Green's dyadic (self & mutual plane coupling)
  - Exact 3-edge-midpoint RWG Gram matrix for finite-thickness/dispersive/tunable sheets
  - Native multi-edge delta-gap lumped ports (SMD R/L/C, PIN diodes, varactors)
  - Passive thin-wire vertical via shunt coupling
  - Full 2x2 Jones R & T matrices, higher-order Floquet grating lobes, A_co vs A_true,
    PCR, circular polarization & axial ratio, asymmetric transmission, u-v decomposition,
    and passivity/reciprocity verification.
"""

from __future__ import annotations

import cmath
import math
import time
from dataclasses import dataclass, field

import numba as nb
import numpy as np

from metasurface_sim.constants import MU0, ghz_to_k0, ghz_to_omega
from metasurface_sim.geometry.cad import MetasurfaceStack, ViaSpec
from metasurface_sim.geometry.mesher import RWGMesh, mesh_patterned_plane
from metasurface_sim.solvers.multilayer_green import compute_multilayer_greens


# =============================================================================
# Numba-JIT Exact Analytic Fourier Transform of RWG Half-Basis Functions
# =============================================================================


@nb.njit(cache=True)
def _g_func(z: complex) -> complex:
    """Evaluate G(z) = int_0^1 u * exp(z * u) du = ((z - 1)*exp(z) + 1) / z^2 smoothly for all z."""
    if abs(z) < 0.05:
        # Power series: sum_{n=0}^{10} z^n / (n! * (n + 2))
        s = 0.5 + 0.0j
        term = 1.0 + 0.0j
        for n in range(1, 11):
            term = term * z / float(n)
            s += term / float(n + 2)
        return s
    return ((z - 1.0) * cmath.exp(z) + 1.0) / (z * z)


@nb.njit(cache=True)
def _phi1(z: complex) -> complex:
    """Evaluate phi_1(z) = (exp(z) - 1) / z smoothly for all z."""
    if abs(z) < 0.05:
        s = 1.0 + 0.0j
        term = 1.0 + 0.0j
        for n in range(1, 11):
            term = term * z / float(n + 1)
            s += term
        return s
    return (cmath.exp(z) - 1.0) / z


# 8-point Gauss-Legendre nodes and weights on [0, 1]
_GL8_X = np.array(
    [
        0.019855071751231884,
        0.101666761293186630,
        0.237233795041835507,
        0.408282678752175098,
        0.591717321247824902,
        0.762766204958164493,
        0.898333238706813370,
        0.980144928248768116,
    ],
    dtype=np.float64,
)
_GL8_W = np.array(
    [
        0.050614268145188130,
        0.111190517226687235,
        0.156853322938943644,
        0.181341891689180991,
        0.181341891689180991,
        0.156853322938943644,
        0.111190517226687235,
        0.050614268145188130,
    ],
    dtype=np.float64,
)


@nb.njit(cache=True)
def _simplex_iu(alpha: float, beta: float) -> complex:
    """Exact integral I_u(alpha, beta) = int_{u>=0, v>=0, u+v<=1} u * exp(j*(alpha*u + beta*v)) du dv.

    Machine-precision (~1e-15) across all (alpha, beta), including alpha==beta, alpha==0, beta==0,
    and large oscillatory arguments.
    """
    a = complex(0.0, alpha)
    b = complex(0.0, beta)

    if abs(beta) >= 0.05:
        # Exact identity: I_u(a, b) = (exp(b) * G(a - b) - G(a)) / b  (no 1/(a-b) pole!)
        return (cmath.exp(b) * _g_func(a - b) - _g_func(a)) / b

    # Small |beta| < 0.05:
    if abs(alpha) < 8.0:
        # 8-point Gauss-Legendre in u on [0, 1] of u*(1-u)*exp(a*u)*phi_1(b*(1-u)) -> ~1e-15 exact
        acc = 0.0 + 0.0j
        for k in range(8):
            u = _GL8_X[k]
            om_u = 1.0 - u
            acc += _GL8_W[k] * u * om_u * cmath.exp(a * u) * _phi1(b * om_u)
        return acc

    # Small |beta| < 0.05 and large |alpha| >= 8.0:
    # Expand phi_1(b*(1-u)) = sum_{k=0}^{7} b^k (1-u)^k / (k+1)!
    # Use stable upward recursion K_m(a) = int_0^1 (1-u)^m exp(a*u) du = (m*K_{m-1}(a) - 1)/a
    # Then int_0^1 u*(1-u)^m exp(a*u) du = K_m(a) - K_{m+1}(a).
    k_vals = np.empty(10, dtype=np.complex128)
    k_vals[0] = _phi1(a)
    for m in range(1, 10):
        k_vals[m] = (float(m) * k_vals[m - 1] - 1.0) / a

    acc = 0.0 + 0.0j
    b_pow = 1.0 + 0.0j
    fact = 1.0
    for k in range(8):
        fact *= float(k + 1)
        m_k = k_vals[k + 1] - k_vals[k + 2]
        acc += (b_pow / fact) * m_k
        b_pow *= b
    return acc


@nb.njit(parallel=True, cache=True)
def compute_rwg_fourier_matrices(
    vertices: np.ndarray,
    t_plus: np.ndarray,
    t_minus: np.ndarray,
    v_plus: np.ndarray,
    v_minus: np.ndarray,
    edge_v0: np.ndarray,
    edge_v1: np.ndarray,
    edge_lengths: np.ndarray,
    periodic_shift: np.ndarray,
    triangles: np.ndarray,
    kx: np.ndarray,
    ky: np.ndarray,
    kx0: float,
    ky0: float,
    px: float,
    py: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 2D Fourier transform matrices F_x, F_y of shape (Ne, Nm) for all RWG bases.

    F_tilde[e, m] = int_cell f_e^per(r) * exp(+j * (kx[m]*x + ky[m]*y)) dS.
    """
    n_edges = t_plus.shape[0]
    n_modes = kx.shape[0]
    fx = np.empty((n_edges, n_modes), dtype=np.complex128)
    fy = np.empty((n_edges, n_modes), dtype=np.complex128)

    # Pre-extract triangle vertex geometry for every edge (plus and minus halves)
    for e in nb.prange(n_edges):
        le = edge_lengths[e]
        sx = periodic_shift[e, 0]
        sy = periodic_shift[e, 1]
        # Floquet phase on T^- when folded back into home cell
        phase_minus = cmath.exp(complex(0.0, sx * kx0 * px + sy * ky0 * py))

        # --- T^+ half ---
        vp = v_plus[e]
        ev0 = edge_v0[e]
        ev1 = edge_v1[e]
        r0x_p = vertices[vp, 0]
        r0y_p = vertices[vp, 1]
        d1x_p = vertices[ev0, 0] - r0x_p
        d1y_p = vertices[ev0, 1] - r0y_p
        d2x_p = vertices[ev1, 0] - r0x_p
        d2y_p = vertices[ev1, 1] - r0y_p

        # --- T^- half ---
        # Find the two shared-edge vertices belonging to t_minus (excluding v_minus)
        tm = t_minus[e]
        vm = v_minus[e]
        ta = triangles[tm, 0]
        tb = triangles[tm, 1]
        tc = triangles[tm, 2]
        if ta == vm:
            m1, m2 = tb, tc
        elif tb == vm:
            m1, m2 = tc, ta
        else:
            m1, m2 = ta, tb

        r0x_m = vertices[vm, 0]
        r0y_m = vertices[vm, 1]
        d1x_m = vertices[m1, 0] - r0x_m
        d1y_m = vertices[m1, 1] - r0y_m
        d2x_m = vertices[m2, 0] - r0x_m
        d2y_m = vertices[m2, 1] - r0y_m

        for m in range(n_modes):
            kxm = kx[m]
            kym = ky[m]

            # Plus half: +le * exp(j*k.r0) * (d1 * Iu(a, b) + d2 * Iu(b, a))
            ep = cmath.exp(complex(0.0, kxm * r0x_p + kym * r0y_p))
            ap = kxm * d1x_p + kym * d1y_p
            bp = kxm * d2x_p + kym * d2y_p
            iu_p = _simplex_iu(ap, bp)
            iv_p = _simplex_iu(bp, ap)
            val_x = le * ep * (d1x_p * iu_p + d2x_p * iv_p)
            val_y = le * ep * (d1y_p * iu_p + d2y_p * iv_p)

            # Minus half: -le * phase_minus * exp(j*k.r0_m) * (d1_m * Iu + d2_m * Iv)
            em = cmath.exp(complex(0.0, kxm * r0x_m + kym * r0y_m)) * phase_minus
            am = kxm * d1x_m + kym * d1y_m
            bm = kxm * d2x_m + kym * d2y_m
            iu_m = _simplex_iu(am, bm)
            iv_m = _simplex_iu(bm, am)
            val_x -= le * em * (d1x_m * iu_m + d2x_m * iv_m)
            val_y -= le * em * (d1y_m * iu_m + d2y_m * iv_m)

            fx[e, m] = val_x
            fy[e, m] = val_y

    return fx, fy


# =============================================================================
# Exact RWG Surface-Impedance Gram Matrix & Lumped-Port / Via Matrices
# =============================================================================


def build_rwg_gram_matrix(
    mesh: RWGMesh,
    kx0: float,
    ky0: float,
    px: float,
    py: float,
) -> np.ndarray:
    """Assemble exact Hermitian RWG Gram matrix M_ij = int_cell f_i*(r) . f_j(r) dS.

    Uses the 3-edge-midpoint Gauss rule on every triangle (100% exact for degree-2 integrands).
    """
    n_e = mesh.num_edges
    m_mat = np.zeros((n_e, n_e), dtype=np.complex128)
    if n_e == 0:
        return m_mat

    # Group half-basis functions by triangle index:
    # tri_entries[t] = list of (edge_idx, coeff_complex, free_vertex_xy)
    # where f_e^per(r) on triangle t = coeff_complex * (r - free_vertex_xy)
    tri_entries: list[list[tuple[int, complex, np.ndarray]]] = [
        [] for _ in range(mesh.num_triangles)
    ]

    for e in range(n_e):
        le = mesh.edge_lengths[e]
        tp = int(mesh.t_plus[e])
        tm = int(mesh.t_minus[e])
        vp = mesh.vertices[mesh.v_plus[e]]
        vm = mesh.vertices[mesh.v_minus[e]]
        sx, sy = int(mesh.periodic_shift[e, 0]), int(mesh.periodic_shift[e, 1])
        phase_m = cmath.exp(complex(0.0, sx * kx0 * px + sy * ky0 * py))

        tri_entries[tp].append((e, complex(le / (2.0 * mesh.tri_areas[tp]), 0.0), vp))
        tri_entries[tm].append((e, -phase_m * (le / (2.0 * mesh.tri_areas[tm])), vm))

    for t_idx, entries in enumerate(tri_entries):
        if not entries:
            continue
        area = mesh.tri_areas[t_idx]
        v0, v1, v2 = mesh.triangles[t_idx]
        p0, p1, p2 = mesh.vertices[v0], mesh.vertices[v1], mesh.vertices[v2]
        # 3 edge midpoints
        qpts = (0.5 * (p0 + p1), 0.5 * (p1 + p2), 0.5 * (p2 + p0))
        w = area / 3.0

        # Evaluate vectors at the 3 quadrature points for each local basis
        n_loc = len(entries)
        vecs = np.empty((n_loc, 3, 2), dtype=np.complex128)
        e_ids = [item[0] for item in entries]
        for idx, (_, coeff, v_free) in enumerate(entries):
            for q in range(3):
                d = qpts[q] - v_free
                vecs[idx, q, 0] = coeff * d[0]
                vecs[idx, q, 1] = coeff * d[1]

        for a in range(n_loc):
            ea = e_ids[a]
            for b in range(n_loc):
                eb = e_ids[b]
                dot_sum = np.sum(np.conj(vecs[a]) * vecs[b])
                m_mat[ea, eb] += w * dot_sum

    return m_mat


def build_lumped_port_vectors(mesh: RWGMesh) -> list[tuple[np.ndarray, object]]:
    """Precompute signed delta-gap coupling vectors c_p (length Ne) for every LumpedPortBinding.

    For a port across segment p1 -> p2 with unit normal n_port = (-t_y, t_x):
      c_p[k] = s_k * l_k  for k in port.edge_indices, else 0
    where s_k = sign((midpoint_k - v_plus_k) . n_port) guarantees consistent current direction
    across all edges spanning a multi-edge lumped port.
    Then Z_lumped(freq) = sum_p Z_load_p(freq) * np.outer(c_p, c_p).
    """
    out: list[tuple[np.ndarray, object]] = []
    n_e = mesh.num_edges
    for binding in mesh.lumped_bindings:
        if not binding.edge_indices:
            continue
        p1, p2 = binding.port.p1, binding.port.p2
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        norm = math.hypot(dx, dy)
        if norm < 1e-18:
            continue
        # Unit normal perpendicular to the port segment
        nx, ny = -dy / norm, dx / norm

        c_vec = np.zeros(n_e, dtype=np.float64)
        for e in binding.edge_indices:
            mid = 0.5 * (mesh.vertices[mesh.edge_v0[e]] + mesh.vertices[mesh.edge_v1[e]])
            vp = mesh.vertices[mesh.v_plus[e]]
            proj = (mid[0] - vp[0]) * nx + (mid[1] - vp[1]) * ny
            sign = 1.0 if proj >= 0.0 else -1.0
            c_vec[e] = sign * mesh.edge_lengths[e]
        out.append((c_vec, binding.port.load))
    return out


def via_shunt_impedance(via: ViaSpec, height_m: float, freq_ghz: float) -> complex:
    """Goldfarb-Pucel analytical vertical metallic via impedance Z_via = R_skin + j*omega*L_via."""
    w = ghz_to_omega(freq_ghz)
    h = max(height_m, 1e-9)
    a = max(via.radius_m, 1e-9)
    hyp = math.hypot(a, h)
    # Goldfarb & Pucel (IEEE MGWL 1991) closed-form cylindrical via inductance
    l_via = (MU0 / (2.0 * math.pi)) * (
        h * math.log((h + hyp) / a) + 1.5 * (a - hyp)
    )
    l_via = max(l_via, 1e-14)
    delta = math.sqrt(2.0 / (w * MU0 * via.conductivity_s_m))
    r_via = h / (2.0 * math.pi * a * via.conductivity_s_m * min(delta, 0.5 * a))
    return complex(r_via, w * l_via)


# =============================================================================
# Simulation Result Container & Post-Processing Diagnostics
# =============================================================================


@dataclass
class SimulationResult:
    """Complete multi-frequency electromagnetic response and physical diagnostic suite."""

    stack_name: str
    freqs_ghz: np.ndarray
    theta_deg: float
    phi_deg: float

    # Full 2x2 specular Jones reflection & transmission matrices
    # At theta=0, phi=0: (xx, xy, yx, yy) in Cartesian (x, y).
    # At oblique theta>0: power-normalized (TM, TE) basis (TM=0, TE=1; coincides with x,y at phi=0).
    r_xx: np.ndarray
    r_xy: np.ndarray
    r_yx: np.ndarray
    r_yy: np.ndarray
    t_xx: np.ndarray
    t_xy: np.ndarray
    t_yx: np.ndarray
    t_yy: np.ndarray

    # Higher-order propagating Floquet grating-lobe normalized powers (reflected & transmitted)
    p_grating_ref_x: np.ndarray
    p_grating_ref_y: np.ndarray
    p_grating_trans_x: np.ndarray
    p_grating_trans_y: np.ndarray

    # Co-polarized naive absorption vs true physical absorption
    a_co_x: np.ndarray
    a_co_y: np.ndarray
    a_true_x: np.ndarray
    a_true_y: np.ndarray

    # Polarization Conversion Ratios (reflection & transmission)
    pcr_x: np.ndarray
    pcr_y: np.ndarray
    pcr_t_x: np.ndarray
    pcr_t_y: np.ndarray

    # Circular polarization Jones matrices (IEEE RHCP/LHCP basis) & reflection axial ratios (dB)
    r_rr: np.ndarray
    r_rl: np.ndarray
    r_lr: np.ndarray
    r_ll: np.ndarray
    t_rr: np.ndarray
    t_rl: np.ndarray
    t_lr: np.ndarray
    t_ll: np.ndarray
    ar_ref_x_db: np.ndarray
    ar_ref_y_db: np.ndarray

    # Asymmetric Transmission (linear & circular)
    at_lin_x: np.ndarray
    at_circ: np.ndarray

    # Diagonal u-v reflection decomposition (u = (x+y)/sqrt(2), v = (-x+y)/sqrt(2))
    r_uu: np.ndarray
    r_vv: np.ndarray
    phase_diff_uv_deg: np.ndarray

    # Physical sanity metrics
    max_passivity_violation: float
    max_reciprocity_error: float

    # Solver diagnostics
    num_edges: int
    num_triangles: int
    num_modes: int
    elapsed_s: float
    meshes: list[RWGMesh] = field(default_factory=list, repr=False)
    j_coeffs: np.ndarray | None = field(default=None, repr=False)

    @property
    def eta_cpc_x(self) -> np.ndarray:
        """True reflected cross-polarization power conversion efficiency |R_yx|^2 (not loss-normalized)."""
        return np.abs(self.r_yx) ** 2

    @property
    def eta_cpc_y(self) -> np.ndarray:
        """True reflected cross-polarization power conversion efficiency |R_xy|^2 (not loss-normalized)."""
        return np.abs(self.r_xy) ** 2

    @property
    def per_ref_x_db(self) -> np.ndarray:
        """Reflection Polarization Extinction Ratio (dB) for x-pol: 20*log10(|R_xx + j*R_yx| / |R_xx - j*R_yx|)."""
        num = np.maximum(np.abs(self.r_xx + 1j * self.r_yx), 1e-12)
        den = np.maximum(np.abs(self.r_xx - 1j * self.r_yx), 1e-12)
        return 20.0 * np.log10(num / den)

    @property
    def per_ref_y_db(self) -> np.ndarray:
        """Reflection Polarization Extinction Ratio (dB) for y-pol: 20*log10(|R_xy + j*R_yy| / |R_xy - j*R_yy|)."""
        num = np.maximum(np.abs(self.r_xy + 1j * self.r_yy), 1e-12)
        den = np.maximum(np.abs(self.r_xy - 1j * self.r_yy), 1e-12)
        return 20.0 * np.log10(num / den)

    def polarization_angle_sweep(
        self,
        phi_pol_deg: list[float] | np.ndarray,
    ) -> dict[float, dict[str, np.ndarray]]:
        """Analytically sweep incident linear polarization angle phi_pol (deg from +x) at zero extra solve cost.

        Exact at normal incidence (theta_deg == 0). Returns per-angle r_co, r_cr, t_co, t_cr,
        a_co, a_true, and pcr arrays.
        """
        out: dict[float, dict[str, np.ndarray]] = {}
        for ang in phi_pol_deg:
            rad = math.radians(float(ang))
            c = math.cos(rad)
            s = math.sin(rad)
            er_x = self.r_xx * c + self.r_xy * s
            er_y = self.r_yx * c + self.r_yy * s
            et_x = self.t_xx * c + self.t_xy * s
            et_y = self.t_yx * c + self.t_yy * s

            r_co = c * er_x + s * er_y
            r_cr = -s * er_x + c * er_y
            t_co = c * et_x + s * et_y
            t_cr = -s * et_x + c * et_y

            p_gr_r = (c * c) * self.p_grating_ref_x + (s * s) * self.p_grating_ref_y
            p_gr_t = (c * c) * self.p_grating_trans_x + (s * s) * self.p_grating_trans_y

            abs_rco2 = np.abs(r_co) ** 2
            abs_rcr2 = np.abs(r_cr) ** 2
            abs_tco2 = np.abs(t_co) ** 2
            abs_tcr2 = np.abs(t_cr) ** 2

            a_co = 1.0 - abs_rco2 - abs_tco2
            a_true = 1.0 - abs_rco2 - abs_rcr2 - abs_tco2 - abs_tcr2 - p_gr_r - p_gr_t
            pcr = np.where(
                abs_rco2 + abs_rcr2 > 1e-24,
                abs_rcr2 / np.maximum(abs_rco2 + abs_rcr2, 1e-24),
                0.0,
            )
            out[float(ang)] = {
                "r_co": r_co,
                "r_cr": r_cr,
                "t_co": t_co,
                "t_cr": t_cr,
                "a_co": a_co,
                "a_true": a_true,
                "pcr": pcr,
            }
        return out

    def floquet_diffraction_angles(
        self,
        period_x_m: float,
        period_y_m: float,
        max_order: int = 2,
    ) -> list[dict[str, object]]:
        """Compute cut-on frequencies and diffraction angles theta_mn(f) for propagating higher-order Floquet modes."""
        from metasurface_sim.constants import C0

        theta_rad = math.radians(self.theta_deg)
        phi_rad = math.radians(self.phi_deg)
        st_cp = math.sin(theta_rad) * math.cos(phi_rad)
        st_sp = math.sin(theta_rad) * math.sin(phi_rad)

        modes_info: list[dict[str, object]] = []
        for m in range(-max_order, max_order + 1):
            for n in range(-max_order, max_order + 1):
                if m == 0 and n == 0:
                    continue
                gx = m / period_x_m
                gy = n / period_y_m
                lam = C0 / (self.freqs_ghz * 1e9)
                sin_mn = np.hypot(st_cp + gx * lam, st_sp + gy * lam)
                propagating = sin_mn < 1.0
                if not np.any(propagating):
                    continue
                theta_mn_deg = np.where(
                    propagating, np.degrees(np.arcsin(np.clip(sin_mn, 0.0, 1.0))), np.nan
                )
                a_q = gx * gx + gy * gy
                b_q = 2.0 * (st_cp * gx + st_sp * gy)
                c_q = math.sin(theta_rad) ** 2 - 1.0
                disc = max(0.0, b_q * b_q - 4.0 * a_q * c_q)
                lam_cut = (-b_q + math.sqrt(disc)) / (2.0 * a_q)
                f_cut_ghz = (C0 / lam_cut) * 1e-9 if lam_cut > 0 else float("inf")
                modes_info.append(
                    {
                        "m": m,
                        "n": n,
                        "f_cuton_ghz": round(float(f_cut_ghz), 4),
                        "theta_mn_deg": theta_mn_deg,
                        "propagating_mask": propagating,
                    }
                )
        modes_info.sort(key=lambda d: float(d["f_cuton_ghz"]))  # type: ignore[arg-type]
        return modes_info

    def summary_dict(self) -> dict[str, float | int | str]:
        return {
            "stack_name": self.stack_name,
            "theta_deg": self.theta_deg,
            "phi_deg": self.phi_deg,
            "num_freqs": int(self.freqs_ghz.shape[0]),
            "num_edges": self.num_edges,
            "num_triangles": self.num_triangles,
            "num_modes": self.num_modes,
            "elapsed_s": round(self.elapsed_s, 4),
            "max_a_co_x": float(np.max(self.a_co_x)),
            "max_a_true_x": float(np.max(self.a_true_x)),
            "max_pcr_x": float(np.max(self.pcr_x)),
            "max_eta_cpc_x": float(np.max(self.eta_cpc_x)),
            "max_at_lin_x": float(np.max(np.abs(self.at_lin_x))),
            "max_passivity_violation": self.max_passivity_violation,
            "max_reciprocity_error": self.max_reciprocity_error,
        }


def _axial_ratio_db(ex: np.ndarray, ey: np.ndarray) -> np.ndarray:
    """Compute IEEE Axial Ratio in dB from complex field components (Ex, Ey)."""
    s0 = np.abs(ex) ** 2 + np.abs(ey) ** 2
    s3 = 2.0 * np.imag(np.conj(ex) * ey)
    ratio = np.where(s0 > 1e-30, np.clip(np.abs(s3) / np.maximum(s0, 1e-30), 0.0, 1.0), 0.0)
    chi = 0.5 * np.arcsin(ratio)
    tan_chi = np.tan(chi)
    ar = 1.0 / np.maximum(tan_chi, 1e-6)
    return 20.0 * np.log10(ar)


# =============================================================================
# Main Conformal Periodic RWG EFIE-MoM Solver
# =============================================================================


def build_floquet_indices(
    n_harmonics: int,
    *,
    circular: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 2D Floquet mode index arrays (m, n) with (0, 0) placed strictly at index 0.

    If circular=True, keeps m^2 + n^2 <= M^2 (~22% fewer modes with isotropic spatial cutoff).
    """
    m_list = [0]
    n_list = [0]
    m2_max = n_harmonics * n_harmonics
    for m in range(-n_harmonics, n_harmonics + 1):
        for n in range(-n_harmonics, n_harmonics + 1):
            if m == 0 and n == 0:
                continue
            if circular and (m * m + n * n > m2_max):
                continue
            m_list.append(m)
            n_list.append(n)
    return np.asarray(m_list, dtype=np.int32), np.asarray(n_list, dtype=np.int32)


def solve_rwg_mom(
    stack: MetasurfaceStack,
    freqs_ghz: np.ndarray | list[float],
    *,
    theta_deg: float = 0.0,
    phi_deg: float = 0.0,
    n_harmonics: int | None = None,
    h_max: float | None = None,
    store_currents: bool = False,
    circular_truncation: bool = False,
    incidence_side: str = "top",
) -> SimulationResult:
    """Solve a multilayer periodic metasurface using Conformal Periodic RWG EFIE-MoM.

    Parameters
    ----------
    stack : MetasurfaceStack
        Complete unit-cell geometry, dielectric stack, materials, lumped ports, and vias.
    freqs_ghz : array-like of float
        Frequency grid in GHz.
    theta_deg : float
        Polar incidence angle from +z normal in degrees (0 <= theta < 89).
    phi_deg : float
        Azimuthal incidence angle in degrees.
    n_harmonics : int | None
        Floquet truncation order M; uses (2*M + 1)^2 spatial harmonics (or circular m^2+n^2<=M^2).
        If None, automatically selects M >= 8 satisfying the spectral-domain MoM
        relative convergence condition (N_modes >= 3 * max_plane_edges, up to M=30).
    h_max : float | None
        Maximum conformal triangle edge length in meters (default: max(Px, Py) / 12).
    store_currents : bool
        If True, retain solved RWG current vectors (Nf, N_total_edges, 2) in result.j_coeffs.
    circular_truncation : bool
        If True, use circular Floquet truncation m^2 + n^2 <= M^2 (~22% fewer modes).
    incidence_side : {"top", "bottom"}
        Illuminated side ("top" = -z propagation; "bottom" = +z propagation for ungrounded stacks).
    """
    import warnings

    t_start = time.perf_counter()
    freqs = np.asarray(freqs_ghz, dtype=np.float64)
    n_freqs = freqs.shape[0]
    if n_freqs == 0:
        raise ValueError("freqs_ghz must contain at least one frequency.")
    if not (0.0 <= theta_deg < 89.0):
        raise ValueError(f"theta_deg must be in [0, 89), got {theta_deg}.")
    if incidence_side not in ("top", "bottom"):
        raise ValueError(f"incidence_side must be 'top' or 'bottom', got {incidence_side!r}.")
    if incidence_side == "bottom" and stack.has_ground_plane:
        raise ValueError("incidence_side='bottom' requires an ungrounded stack (has_ground_plane=False).")

    px = stack.period_x_m
    py = stack.period_y_m
    lat = stack.resolved_lattice()
    area_cell = lat.area_m2

    theta = math.radians(theta_deg)
    phi = math.radians(phi_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    cos_p = math.cos(phi)
    sin_p = math.sin(phi)

    # 1. Mesh all patterned planes conformally
    meshes: list[RWGMesh] = []
    plane_ifaces: list[int] = []
    for p_idx, plane in enumerate(stack.planes):
        iface = stack.resolved_interface_idx(plane)
        msh = mesh_patterned_plane(
            plane, px, py, h_max=h_max, plane_index=p_idx, interface_idx=iface
        )
        meshes.append(msh)
        plane_ifaces.append(iface)

    active_interfaces = sorted(set(plane_ifaces))
    iface_to_slot = {iface: idx for idx, iface in enumerate(active_interfaces)}
    plane_slots = [iface_to_slot[iface] for iface in plane_ifaces]

    edge_offsets: list[int] = []
    total_edges = 0
    total_tris = 0
    max_plane_edges = 0
    for msh in meshes:
        edge_offsets.append(total_edges)
        total_edges += msh.num_edges
        total_tris += msh.num_triangles
        max_plane_edges = max(max_plane_edges, msh.num_edges)

    if n_harmonics is None:
        # Enforce spectral relative convergence: N_modes >= 3 * max_plane_edges, up to M=30
        min_modes = max(289, 3 * max_plane_edges)
        if circular_truncation:
            m_auto = int(math.ceil(math.sqrt(min_modes / math.pi)))
        else:
            m_auto = int(math.ceil(0.5 * (math.sqrt(min_modes) - 1.0)))
        n_harmonics = max(8, min(30, m_auto))
        if m_auto > 30:
            warnings.warn(
                f"Auto Floquet order capped at M=30 (plane has {max_plane_edges} edges; "
                f"recommended M>={m_auto} for N_modes >= 3*N_edges relative convergence).",
                UserWarning,
                stacklevel=2,
            )

    # Precompute lumped-port coupling vectors per plane
    plane_lumped_vecs = [build_lumped_port_vectors(msh) for msh in meshes]

    # Map vertical vias to nearest RWG edges on their connected top plane (if any)
    via_bindings: list[tuple[ViaSpec, int, list[int], float]] = []
    if stack.vias and total_edges > 0:
        z_ifaces = [0.0]
        for layer in stack.dielectric_layers:
            z_ifaces.append(z_ifaces[-1] + layer.thickness_m)
        for via in stack.vias:
            z_h = abs(z_ifaces[via.to_interface] - z_ifaces[via.from_interface])
            for p_idx, msh in enumerate(meshes):
                if msh.interface_idx == via.to_interface and msh.num_edges > 0:
                    mids = 0.5 * (msh.vertices[msh.edge_v0] + msh.vertices[msh.edge_v1])
                    dists = np.hypot(mids[:, 0] - via.x_m, mids[:, 1] - via.y_m)
                    k_near = min(3, msh.num_edges)
                    near_ids = np.argsort(dists)[:k_near].tolist()
                    via_bindings.append((via, p_idx, near_ids, z_h))
                    break

    # 2. Build Floquet spatial-harmonic grid (supports rectangular, hexagonal, and oblique Bravais lattices)
    m_idx, n_idx = build_floquet_indices(n_harmonics, circular=circular_truncation)
    n_modes = m_idx.shape[0]
    if max_plane_edges > 250 and n_modes < 2 * max_plane_edges:
        warnings.warn(
            f"Spectral relative convergence warning: n_modes={n_modes} < 2*max_plane_edges "
            f"({2 * max_plane_edges}). Increase n_harmonics to avoid spurious resonance shift.",
            UserWarning,
            stacklevel=2,
        )
    gx, gy = lat.floquet_wavevectors(m_idx, n_idx)

    # Normal incidence optimization: k_mn is frequency-independent!
    # Precompute RWG Fourier matrices and Gram matrices ONCE before the frequency loop.
    is_normal = abs(theta_deg) < 1e-12
    cached_fx: list[np.ndarray] = []
    cached_fy: list[np.ndarray] = []
    cached_gram: list[np.ndarray] = []

    if is_normal and total_edges > 0:
        for msh in meshes:
            if msh.num_edges > 0:
                fx_p, fy_p = compute_rwg_fourier_matrices(
                    msh.vertices,
                    msh.t_plus,
                    msh.t_minus,
                    msh.v_plus,
                    msh.v_minus,
                    msh.edge_v0,
                    msh.edge_v1,
                    msh.edge_lengths,
                    msh.periodic_shift,
                    msh.triangles,
                    gx,
                    gy,
                    0.0,
                    0.0,
                    px,
                    py,
                )
                cached_fx.append(fx_p)
                cached_fy.append(fy_p)
                cached_gram.append(build_rwg_gram_matrix(msh, 0.0, 0.0, px, py))
            else:
                cached_fx.append(np.zeros((0, n_modes), dtype=np.complex128))
                cached_fy.append(np.zeros((0, n_modes), dtype=np.complex128))
                cached_gram.append(np.zeros((0, 0), dtype=np.complex128))

    # Allocate output arrays
    r_xx = np.zeros(n_freqs, dtype=np.complex128)
    r_xy = np.zeros(n_freqs, dtype=np.complex128)
    r_yx = np.zeros(n_freqs, dtype=np.complex128)
    r_yy = np.zeros(n_freqs, dtype=np.complex128)
    t_xx = np.zeros(n_freqs, dtype=np.complex128)
    t_xy = np.zeros(n_freqs, dtype=np.complex128)
    t_yx = np.zeros(n_freqs, dtype=np.complex128)
    t_yy = np.zeros(n_freqs, dtype=np.complex128)

    p_grating_ref_x = np.zeros(n_freqs, dtype=np.float64)
    p_grating_ref_y = np.zeros(n_freqs, dtype=np.float64)
    p_grating_trans_x = np.zeros(n_freqs, dtype=np.float64)
    p_grating_trans_y = np.zeros(n_freqs, dtype=np.float64)
    j_store = (
        np.zeros((n_freqs, total_edges, 2), dtype=np.complex128)
        if store_currents
        else None
    )

    # Incident polarization basis vectors in (x, y) plane:
    # Mode 0 unit vectors: u_tm = (cos_p, sin_p), u_te = (-sin_p, cos_p)
    # At theta=0, phi=0: pol 0 = x_hat, pol 1 = y_hat.
    # For unit total |E_inc| = 1:
    #   Pol 0 (TM): E_t_inc = cos(theta) * u_tm
    #   Pol 1 (TE): E_t_inc = 1.0        * u_te
    u0_tm = np.array([cos_p, sin_p], dtype=np.float64)
    u0_te = np.array([-sin_p, cos_p], dtype=np.float64)
    e_inc_mat = np.column_stack([cos_t * u0_tm, u0_te]).astype(np.complex128)  # (2, 2)

    # 3. Frequency Sweep
    for fi in range(n_freqs):
        f_ghz = float(freqs[fi])
        k0 = ghz_to_k0(f_ghz)
        kx0 = k0 * sin_t * cos_p
        ky0 = k0 * sin_t * sin_p
        kx = kx0 + gx
        ky = ky0 + gy

        # Compute exact multilayer spectral Green's dyadic
        spec = compute_multilayer_greens(
            stack, f_ghz, kx, ky, active_interfaces, incidence_side=incidence_side
        )

        # Bare-stack specular fields for the two incident polarizations:
        # e_ref_0, e_trans_0 have shape (2, 2): [cart_comp, inc_pol]
        e_ref_0 = spec.r_bare @ e_inc_mat
        e_trans_0 = spec.t_bare @ e_inc_mat

        # Higher-order scattered fields (shape (Nm, 2, 2): [mode, cart_comp, inc_pol])
        e_ref_modes = np.zeros((n_modes, 2, 2), dtype=np.complex128)
        e_trans_modes = np.zeros((n_modes, 2, 2), dtype=np.complex128)
        e_ref_modes[0] = e_ref_0
        e_trans_modes[0] = e_trans_0

        if total_edges > 0:
            if is_normal:
                fx_list = cached_fx
                fy_list = cached_fy
                gram_list = cached_gram
            else:
                fx_list = []
                fy_list = []
                gram_list = []
                for msh in meshes:
                    if msh.num_edges > 0:
                        fx_p, fy_p = compute_rwg_fourier_matrices(
                            msh.vertices,
                            msh.t_plus,
                            msh.t_minus,
                            msh.v_plus,
                            msh.v_minus,
                            msh.edge_v0,
                            msh.edge_v1,
                            msh.edge_lengths,
                            msh.periodic_shift,
                            msh.triangles,
                            kx,
                            ky,
                            kx0,
                            ky0,
                            px,
                            py,
                        )
                        fx_list.append(fx_p)
                        fy_list.append(fy_p)
                        gram_list.append(build_rwg_gram_matrix(msh, kx0, ky0, px, py))
                    else:
                        fx_list.append(np.zeros((0, n_modes), dtype=np.complex128))
                        fy_list.append(np.zeros((0, n_modes), dtype=np.complex128))
                        gram_list.append(np.zeros((0, 0), dtype=np.complex128))

            # Assemble full Galerkin impedance matrix Z_sys and RHS V_sys (both pols simultaneously)
            z_sys = np.zeros((total_edges, total_edges), dtype=np.complex128)
            v_sys = np.zeros((total_edges, 2), dtype=np.complex128)
            inv_area = 1.0 / area_cell

            for p_idx, msh_p in enumerate(meshes):
                ne_p = msh_p.num_edges
                if ne_p == 0:
                    continue
                off_p = edge_offsets[p_idx]
                sl_p = slice(off_p, off_p + ne_p)
                slot_p = plane_slots[p_idx]

                fx_p = fx_list[p_idx]
                fy_p = fy_list[p_idx]
                fx_p_h = np.conj(fx_p)
                fy_p_h = np.conj(fy_p)

                # RHS excitation: V_p[i, pol] = conj(F_p[i, 0]) . E_bare(z_p, pol)
                e_bare_p = spec.e_bare_interfaces[slot_p] @ e_inc_mat  # (2, 2)
                v_sys[sl_p, 0] = fx_p_h[:, 0] * e_bare_p[0, 0] + fy_p_h[:, 0] * e_bare_p[1, 0]
                v_sys[sl_p, 1] = fx_p_h[:, 0] * e_bare_p[0, 1] + fy_p_h[:, 0] * e_bare_p[1, 1]

                # Spectral Green's blocks via BLAS ZGEMM
                for q_idx, msh_q in enumerate(meshes):
                    ne_q = msh_q.num_edges
                    if ne_q == 0:
                        continue
                    off_q = edge_offsets[q_idx]
                    sl_q = slice(off_q, off_q + ne_q)
                    slot_q = plane_slots[q_idx]

                    z_d = spec.z_dyadic[slot_p, slot_q]  # (Nm, 2, 2)
                    fx_q = fx_list[q_idx]
                    fy_q = fy_list[q_idx]

                    # Weighted mode matrices: (Ne_p, Nm) @ (Nm, Ne_q) via 4 fast ZGEMM calls
                    z_blk = (
                        (fx_p_h * z_d[:, 0, 0]) @ fx_q.T
                        + (fx_p_h * z_d[:, 0, 1]) @ fy_q.T
                        + (fy_p_h * z_d[:, 1, 0]) @ fx_q.T
                        + (fy_p_h * z_d[:, 1, 1]) @ fy_q.T
                    ) * inv_area
                    z_sys[sl_p, sl_q] += z_blk

                # Surface impedance Gram block on plane p
                plane_p = stack.planes[p_idx]
                zs_p = plane_p.conductor.surface_impedance(f_ghz, thickness_m=plane_p.thickness_m)
                if abs(zs_p) > 0.0:
                    z_sys[sl_p, sl_p] += zs_p * gram_list[p_idx]

                # Delta-gap lumped port blocks on plane p
                for c_vec, load in plane_lumped_vecs[p_idx]:
                    z_load = load.impedance(f_ghz)
                    z_sys[sl_p, sl_p] += z_load * np.outer(c_vec, c_vec)

            # Add passive vertical via shunt loading if vias exist
            for via, p_idx, near_ids, z_h in via_bindings:
                z_v = via_shunt_impedance(via, z_h, f_ghz)
                off_p = edge_offsets[p_idx]
                msh_p = meshes[p_idx]
                c_via = np.zeros(msh_p.num_edges, dtype=np.float64)
                for e_id in near_ids:
                    c_via[e_id] = msh_p.edge_lengths[e_id] / len(near_ids)
                sl_p = slice(off_p, off_p + msh_p.num_edges)
                z_sys[sl_p, sl_p] += z_v * np.outer(c_via, c_via)

            # Solve linear system Z_sys @ I = V_sys for both polarizations simultaneously
            j_sol = np.linalg.solve(z_sys, v_sys)  # (total_edges, 2)
            if j_store is not None:
                j_store[fi] = j_sol

            # Compute scattered fields for ALL Floquet modes (m, n)
            for q_idx, msh_q in enumerate(meshes):
                ne_q = msh_q.num_edges
                if ne_q == 0:
                    continue
                off_q = edge_offsets[q_idx]
                j_q = j_sol[off_q : off_q + ne_q]  # (Ne_q, 2)
                slot_q = plane_slots[q_idx]

                # Spectral surface current J_tilde(m, comp, pol) = F_q^T @ j_q
                jx_tilde = fx_list[q_idx].T @ j_q  # (Nm, 2)
                jy_tilde = fy_list[q_idx].T @ j_q  # (Nm, 2)

                zt = spec.z_to_top[slot_q] if incidence_side == "top" else spec.z_to_bot[slot_q]
                e_ref_modes[:, 0, :] -= inv_area * (
                    zt[:, 0, 0:1] * jx_tilde + zt[:, 0, 1:2] * jy_tilde
                )
                e_ref_modes[:, 1, :] -= inv_area * (
                    zt[:, 1, 0:1] * jx_tilde + zt[:, 1, 1:2] * jy_tilde
                )

                if not stack.has_ground_plane:
                    zb = spec.z_to_bot[slot_q] if incidence_side == "top" else spec.z_to_top[slot_q]
                    e_trans_modes[:, 0, :] -= inv_area * (
                        zb[:, 0, 0:1] * jx_tilde + zb[:, 0, 1:2] * jy_tilde
                    )
                    e_trans_modes[:, 1, :] -= inv_area * (
                        zb[:, 1, 0:1] * jx_tilde + zb[:, 1, 1:2] * jy_tilde
                    )

        # 4. Project specular (mode 0) fields onto power-normalized (TM, TE) Jones matrix
        # Remember: for TM, E_t = cos(theta)*E_tot_tm, so divide by cos(theta) for power-normalized S-params!
        r_tm_0 = (u0_tm[0] * e_ref_modes[0, 0, :] + u0_tm[1] * e_ref_modes[0, 1, :]) / cos_t
        r_te_0 = u0_te[0] * e_ref_modes[0, 0, :] + u0_te[1] * e_ref_modes[0, 1, :]
        r_xx[fi] = r_tm_0[0]
        r_xy[fi] = r_tm_0[1]
        r_yx[fi] = r_te_0[0]
        r_yy[fi] = r_te_0[1]

        if not stack.has_ground_plane:
            t_tm_0 = (u0_tm[0] * e_trans_modes[0, 0, :] + u0_tm[1] * e_trans_modes[0, 1, :]) / cos_t
            t_te_0 = u0_te[0] * e_trans_modes[0, 0, :] + u0_te[1] * e_trans_modes[0, 1, :]
            t_xx[fi] = t_tm_0[0]
            t_xy[fi] = t_tm_0[1]
            t_yx[fi] = t_te_0[0]
            t_yy[fi] = t_te_0[1]

        # 5. Sum propagating higher-order Floquet grating-lobe normalized powers (modes m >= 1)
        if n_modes > 1:
            kz_ho = spec.kz0[1:]
            prop_mask = (kz_ho.real > 1e-9) & (np.abs(kz_ho.imag) < 1e-9)
            if np.any(prop_mask):
                p_idx_ho = np.nonzero(prop_mask)[0] + 1
                kx_p = kx[p_idx_ho]
                ky_p = ky[p_idx_ho]
                kt_p = np.hypot(kx_p, ky_p)
                kz_p = spec.kz0[p_idx_ho].real
                cos_m = kz_p / k0

                nz = kt_p > 1e-12
                utm_x = np.where(nz, kx_p / np.where(nz, kt_p, 1.0), 1.0)
                utm_y = np.where(nz, ky_p / np.where(nz, kt_p, 1.0), 0.0)
                ute_x = -utm_y
                ute_y = utm_x

                # Reflected grating lobes
                er_x = e_ref_modes[p_idx_ho, 0, :]
                er_y = e_ref_modes[p_idx_ho, 1, :]
                er_tm = utm_x[:, None] * er_x + utm_y[:, None] * er_y
                er_te = ute_x[:, None] * er_x + ute_y[:, None] * er_y
                p_ref_ho = (
                    (np.abs(er_tm) ** 2) / cos_m[:, None]
                    + (np.abs(er_te) ** 2) * cos_m[:, None]
                ) / cos_t
                p_grating_ref_x[fi] = float(np.sum(p_ref_ho[:, 0]))
                p_grating_ref_y[fi] = float(np.sum(p_ref_ho[:, 1]))

                # Transmitted grating lobes
                if not stack.has_ground_plane:
                    et_x = e_trans_modes[p_idx_ho, 0, :]
                    et_y = e_trans_modes[p_idx_ho, 1, :]
                    et_tm = utm_x[:, None] * et_x + utm_y[:, None] * et_y
                    et_te = ute_x[:, None] * et_x + ute_y[:, None] * et_y
                    p_tr_ho = (
                        (np.abs(et_tm) ** 2) / cos_m[:, None]
                        + (np.abs(et_te) ** 2) * cos_m[:, None]
                    ) / cos_t
                    p_grating_trans_x[fi] = float(np.sum(p_tr_ho[:, 0]))
                    p_grating_trans_y[fi] = float(np.sum(p_tr_ho[:, 1]))

    # 6. Derived physical observables
    abs_rxx2 = np.abs(r_xx) ** 2
    abs_rxy2 = np.abs(r_xy) ** 2
    abs_ryx2 = np.abs(r_yx) ** 2
    abs_ryy2 = np.abs(r_yy) ** 2

    abs_txx2 = np.abs(t_xx) ** 2
    abs_txy2 = np.abs(t_xy) ** 2
    abs_tyx2 = np.abs(t_yx) ** 2
    abs_tyy2 = np.abs(t_yy) ** 2

    a_co_x = 1.0 - abs_rxx2 - abs_txx2
    a_co_y = 1.0 - abs_ryy2 - abs_tyy2
    a_true_x = 1.0 - abs_rxx2 - abs_ryx2 - abs_txx2 - abs_tyx2 - p_grating_ref_x - p_grating_trans_x
    a_true_y = 1.0 - abs_ryy2 - abs_rxy2 - abs_tyy2 - abs_txy2 - p_grating_ref_y - p_grating_trans_y

    pcr_x = np.where(abs_rxx2 + abs_ryx2 > 1e-24, abs_ryx2 / np.maximum(abs_rxx2 + abs_ryx2, 1e-24), 0.0)
    pcr_y = np.where(abs_ryy2 + abs_rxy2 > 1e-24, abs_rxy2 / np.maximum(abs_ryy2 + abs_rxy2, 1e-24), 0.0)
    pcr_t_x = np.where(abs_txx2 + abs_tyx2 > 1e-24, abs_tyx2 / np.maximum(abs_txx2 + abs_tyx2, 1e-24), 0.0)
    pcr_t_y = np.where(abs_tyy2 + abs_txy2 > 1e-24, abs_txy2 / np.maximum(abs_tyy2 + abs_txy2, 1e-24), 0.0)

    # Circular polarization Jones matrices (IEEE convention)
    t_rr = 0.5 * ((t_xx + t_yy) + 1j * (t_xy - t_yx))
    t_rl = 0.5 * ((t_xx - t_yy) - 1j * (t_xy + t_yx))
    t_lr = 0.5 * ((t_xx - t_yy) + 1j * (t_xy + t_yx))
    t_ll = 0.5 * ((t_xx + t_yy) - 1j * (t_xy - t_yx))

    # Reflection swaps handedness (RHCP incident reflects as LHCP from PEC mirror: R_lr = -1, R_rr = 0)
    r_rr = 0.5 * ((r_xx - r_yy) + 1j * (r_xy + r_yx))
    r_rl = 0.5 * ((r_xx + r_yy) - 1j * (r_xy - r_yx))
    r_lr = 0.5 * ((r_xx + r_yy) + 1j * (r_xy - r_yx))
    r_ll = 0.5 * ((r_xx - r_yy) - 1j * (r_xy + r_yx))

    ar_ref_x_db = _axial_ratio_db(r_xx, r_yx)
    ar_ref_y_db = _axial_ratio_db(r_xy, r_yy)

    at_lin_x = abs_tyx2 - abs_txy2
    at_circ = np.abs(t_rl) ** 2 - np.abs(t_lr) ** 2

    # Diagonal u-v decomposition
    r_uu = 0.5 * (r_xx + r_yy + r_xy + r_yx)
    r_vv = 0.5 * (r_xx + r_yy - r_xy - r_yx)
    phase_diff_uv_deg = np.degrees(np.angle(r_uu / np.where(np.abs(r_vv) > 1e-24, r_vv, 1e-24)))

    max_passivity_violation = float(max(0.0, float(np.max(-a_true_x)), float(np.max(-a_true_y))))
    # Lorentz reflection reciprocity at normal incidence: R_xy == R_yx
    # (Forward transmission T_xy != T_yx is physically required for chiral asymmetric transmission;
    #  verify transmission reciprocity via bi-directional T_xy(top) == T_yx(bottom)!)
    max_reciprocity_error = float(np.max(np.abs(r_xy - r_yx)))

    elapsed_s = time.perf_counter() - t_start

    return SimulationResult(
        stack_name=stack.name,
        freqs_ghz=freqs,
        theta_deg=theta_deg,
        phi_deg=phi_deg,
        r_xx=r_xx,
        r_xy=r_xy,
        r_yx=r_yx,
        r_yy=r_yy,
        t_xx=t_xx,
        t_xy=t_xy,
        t_yx=t_yx,
        t_yy=t_yy,
        p_grating_ref_x=p_grating_ref_x,
        p_grating_ref_y=p_grating_ref_y,
        p_grating_trans_x=p_grating_trans_x,
        p_grating_trans_y=p_grating_trans_y,
        a_co_x=a_co_x,
        a_co_y=a_co_y,
        a_true_x=a_true_x,
        a_true_y=a_true_y,
        pcr_x=pcr_x,
        pcr_y=pcr_y,
        pcr_t_x=pcr_t_x,
        pcr_t_y=pcr_t_y,
        r_rr=r_rr,
        r_rl=r_rl,
        r_lr=r_lr,
        r_ll=r_ll,
        t_rr=t_rr,
        t_rl=t_rl,
        t_lr=t_lr,
        t_ll=t_ll,
        ar_ref_x_db=ar_ref_x_db,
        ar_ref_y_db=ar_ref_y_db,
        at_lin_x=at_lin_x,
        at_circ=at_circ,
        r_uu=r_uu,
        r_vv=r_vv,
        phase_diff_uv_deg=phase_diff_uv_deg,
        max_passivity_violation=max_passivity_violation,
        max_reciprocity_error=max_reciprocity_error,
        num_edges=total_edges,
        num_triangles=total_tris,
        num_modes=n_modes,
        elapsed_s=elapsed_s,
        meshes=meshes,
        j_coeffs=j_store,
    )
