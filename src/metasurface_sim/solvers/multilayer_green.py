"""Exact overflow-safe multilayer periodic spectral dyadic Green's function.

Convention: exp(+j * omega * t)
  - Passive dielectrics: Im(eps_r) <= 0, Im(mu_r) <= 0
  - Vertical wavenumber branch: Im(k_z) <= 0 (and Re(k_z) >= 0 when Im(k_z) == 0),
    so exp(-j * k_z * d) has magnitude <= 1 for ALL propagating and evanescent modes.
  - Incident wave propagates in -z from upper free space (z > z_top):
      E_inc(x, y, z) = E_0 * exp(-j*(kx0*x + ky0*y)) * exp(+j*kz0*(z - z_top))
  - Positive-real spectral impedance dyadic Z_pq(k_mn):
      E_t_scat(z_p, k_mn) = -sum_q Z_pq(k_mn) @ J_s(z_q, k_mn)

Uses wave-amplitude transmission-line recursion (never raw cos/sinh) so arbitrarily
thick stacks, high-order evanescent Floquet modes, and lossless PEC cavity resonances
are evaluated cleanly without overflow or 0/0 division.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from metasurface_sim.constants import ETA0, ghz_to_k0
from metasurface_sim.geometry.cad import MetasurfaceStack


@dataclass
class MultilayerSpectralData:
    """Spectral Green's dyadic and bare-stack scattering data at one frequency."""

    freq_ghz: float
    kx: np.ndarray                 # (Nm,) float64
    ky: np.ndarray                 # (Nm,) float64
    kz0: np.ndarray                # (Nm,) complex128 free-space kz
    interface_indices: list[int]   # Unique active interface indices (len = Np)

    # Spectral impedance dyadic Z_pq(k_mn) of shape (Np, Np, Nm, 2, 2) complex128
    # Maps J_s(q) -> -E_t_scat(p) in Cartesian (x, y) coordinates.
    z_dyadic: np.ndarray

    # Outgoing wave transfer dyadics from current at interface q to upper/lower free space:
    # E_ref_scat(m,n)   = -(1/A_cell) * sum_q z_to_top[q, m] @ J_tilde[q, m]
    # E_trans_scat(m,n) = -(1/A_cell) * sum_q z_to_bot[q, m] @ J_tilde[q, m]
    z_to_top: np.ndarray           # (Np, Nm, 2, 2) complex128
    z_to_bot: np.ndarray           # (Np, Nm, 2, 2) complex128 (zeros if grounded)

    # Bare-stack specular (mode 0) 2x2 Cartesian reflection, transmission & interface fields
    # For unit incident tangential electric field (Ex_inc, Ey_inc) at z = z_top+:
    r_bare: np.ndarray             # (2, 2) complex128
    t_bare: np.ndarray             # (2, 2) complex128 (zeros if grounded)
    e_bare_interfaces: np.ndarray  # (Np, 2, 2) complex128: [p, comp, inc_pol]


def passive_kz(k0_sq_eps_mu: complex | np.ndarray, kt_sq: np.ndarray) -> np.ndarray:
    """Compute k_z = sqrt(k0^2 * eps_r * mu_r - kt^2) on passive branch Im(k_z) <= 0."""
    kz = np.sqrt(np.asarray(k0_sq_eps_mu - kt_sq, dtype=np.complex128))
    # Enforce Im(kz) <= 0; when Im(kz) == 0, enforce Re(kz) >= 0
    flip = (kz.imag > 0.0) | ((kz.imag == 0.0) & (kz.real < 0.0))
    kz = np.where(flip, -kz, kz)
    return kz


def _solve_1d_tl_scalar(
    y_layers: list[np.ndarray],
    p_layers: list[np.ndarray],
    y_top: np.ndarray,
    y_bot: np.ndarray | None,
    z_ground: complex | None,
    has_ground_plane: bool,
    active_ifaces: list[int],
    incidence_side: str = "top",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve 1D transmission line for one polarization (TE or TM) vectorized over all Nm modes.

    Layers: 0 .. N-1 from bottom (z_0 = 0) to top (z_N = z_top).
    Interfaces: 0 .. N.

    Returns:
      z_pq:      (Np, Np, Nm) scalar Z_pq between active interfaces
      z_top_q:   (Np, Nm)     voltage at z_N^+ per unit (-J_s) at interface q
      z_bot_q:   (Np, Nm)     voltage at z_0^- per unit (-J_s) at interface q (0 if grounded)
      r_bare_m:  (Nm,)        bare reflection coefficient at illuminated side
      t_bare_m:  (Nm,)        bare transmission coefficient at opposite side (0 if grounded)
      v_bare_p:  (Np, Nm)     bare voltage at active interfaces per unit incident wave
    """
    n_layers = len(y_layers)
    n_modes = y_top.shape[0]
    n_ifaces = n_layers + 1

    # Helper: Fresnel reflection r_{a,b} = (Y_a - Y_b) / (Y_a + Y_b)
    def fresnel_r(ya: np.ndarray, yb: np.ndarray) -> np.ndarray:
        return (ya - yb) / (ya + yb)

    # ------------------------------------------------------------------
    # 1. Downward reflection sweep: bottom (0) -> top (N)
    # ------------------------------------------------------------------
    gamma_dn_bot: list[np.ndarray] = [np.zeros(n_modes, dtype=np.complex128) for _ in range(n_layers)]
    gamma_dn_top: list[np.ndarray] = [np.zeros(n_modes, dtype=np.complex128) for _ in range(n_layers)]

    # Bottom termination reflection inside a medium of admittance y_ref
    def bottom_gamma(y_ref: np.ndarray) -> np.ndarray:
        if has_ground_plane:
            if z_ground is None or abs(z_ground) < 1e-18:
                return np.full(n_modes, -1.0 + 0.0j, dtype=np.complex128)
            yz = y_ref * z_ground
            return (yz - 1.0) / (yz + 1.0)
        assert y_bot is not None
        return fresnel_r(y_ref, y_bot)

    if n_layers == 0:
        gamma_dn_upper = bottom_gamma(y_top)
    else:
        gamma_dn_bot[0] = bottom_gamma(y_layers[0])
        gamma_dn_top[0] = gamma_dn_bot[0] * (p_layers[0] ** 2)
        for l in range(1, n_layers):
            r_int = fresnel_r(y_layers[l], y_layers[l - 1])
            g_prev = gamma_dn_top[l - 1]
            gamma_dn_bot[l] = (r_int + g_prev) / (1.0 + r_int * g_prev)
            gamma_dn_top[l] = gamma_dn_bot[l] * (p_layers[l] ** 2)
        r_top = fresnel_r(y_top, y_layers[n_layers - 1])
        g_last = gamma_dn_top[n_layers - 1]
        gamma_dn_upper = (r_top + g_last) / (1.0 + r_top * g_last)

    # ------------------------------------------------------------------
    # 2. Upward reflection sweep: top (N) -> bottom (0)
    # ------------------------------------------------------------------
    gamma_up_top: list[np.ndarray] = [np.zeros(n_modes, dtype=np.complex128) for _ in range(n_layers)]
    gamma_up_bot: list[np.ndarray] = [np.zeros(n_modes, dtype=np.complex128) for _ in range(n_layers)]

    if n_layers > 0:
        gamma_up_top[n_layers - 1] = fresnel_r(y_layers[n_layers - 1], y_top)
        gamma_up_bot[n_layers - 1] = gamma_up_top[n_layers - 1] * (p_layers[n_layers - 1] ** 2)
        for l in range(n_layers - 2, -1, -1):
            r_int = fresnel_r(y_layers[l], y_layers[l + 1])
            g_above = gamma_up_bot[l + 1]
            gamma_up_top[l] = (r_int + g_above) / (1.0 + r_int * g_above)
            gamma_up_bot[l] = gamma_up_top[l] * (p_layers[l] ** 2)

    # ------------------------------------------------------------------
    # 3. Bare-stack voltages at all interfaces (top or bottom incidence)
    # ------------------------------------------------------------------
    v_bare_all = np.zeros((n_ifaces, n_modes), dtype=np.complex128)
    if incidence_side == "top":
        r_bare_m = gamma_dn_upper
        v_bare_all[n_layers] = 1.0 + gamma_dn_upper
        if n_layers > 0:
            r_top = fresnel_r(y_top, y_layers[n_layers - 1])
            a_minus = (1.0 + r_top) / (1.0 + r_top * gamma_dn_top[n_layers - 1])
            for l in range(n_layers - 1, -1, -1):
                a_bot = a_minus * p_layers[l]
                v_bare_all[l] = a_bot * (1.0 + gamma_dn_bot[l])
                if l > 0:
                    r_int = fresnel_r(y_layers[l], y_layers[l - 1])
                    a_minus = a_bot * (1.0 + r_int) / (1.0 + r_int * gamma_dn_top[l - 1])
        t_bare_m = np.zeros(n_modes, dtype=np.complex128) if has_ground_plane else v_bare_all[0].copy()
    elif incidence_side == "bottom":
        if has_ground_plane:
            raise ValueError("Bottom incidence ('bottom') is only valid for ungrounded stacks (has_ground_plane=False).")
        assert y_bot is not None
        if n_layers == 0:
            gamma_up_lower = fresnel_r(y_bot, y_top)
            r_bare_m = gamma_up_lower
            v_bare_all[0] = 1.0 + gamma_up_lower
            t_bare_m = v_bare_all[0].copy()
        else:
            r_bot = fresnel_r(y_bot, y_layers[0])
            gamma_up_lower = (r_bot + gamma_up_bot[0]) / (1.0 + r_bot * gamma_up_bot[0])
            r_bare_m = gamma_up_lower
            v_bare_all[0] = 1.0 + gamma_up_lower
            b_plus = (1.0 + r_bot) / (1.0 + r_bot * gamma_up_bot[0])
            for l in range(n_layers):
                b_top = b_plus * p_layers[l]
                v_bare_all[l + 1] = b_top * (1.0 + gamma_up_top[l])
                if l + 1 < n_layers:
                    r_int = fresnel_r(y_layers[l], y_layers[l + 1])
                    b_plus = b_top * (1.0 + r_int) / (1.0 + r_int * gamma_up_bot[l + 1])
            t_bare_m = v_bare_all[n_layers].copy()
    else:
        raise ValueError(f"incidence_side must be 'top' or 'bottom', got {incidence_side!r}.")

    # ------------------------------------------------------------------
    # 4. Full interface-to-interface impedance Green's function Z_pq
    # ------------------------------------------------------------------
    n_p = len(active_ifaces)
    z_pq = np.zeros((n_p, n_p, n_modes), dtype=np.complex128)
    z_top_q = np.zeros((n_p, n_modes), dtype=np.complex128)
    z_bot_q = np.zeros((n_p, n_modes), dtype=np.complex128)
    v_bare_p = np.zeros((n_p, n_modes), dtype=np.complex128)

    for iq, q in enumerate(active_ifaces):
        v_bare_p[iq] = v_bare_all[q]
        v_col = np.zeros((n_ifaces, n_modes), dtype=np.complex128)

        # (a) Self value Z_qq and upward propagation (p = q .. N)
        if q == n_layers:
            v_q = (1.0 + gamma_dn_upper) / (2.0 * y_top)
            v_col[q] = v_q
            z_top_q[iq] = v_q
        else:
            g_up = gamma_up_bot[q]
            g_dn = gamma_dn_bot[q]
            b_plus = (1.0 + g_dn) / (2.0 * y_layers[q] * (1.0 - g_up * g_dn))
            v_col[q] = b_plus * (1.0 + g_up)
            for l in range(q, n_layers):
                b_top = b_plus * p_layers[l]
                v_col[l + 1] = b_top * (1.0 + gamma_up_top[l])
                if l + 1 < n_layers:
                    r_int = fresnel_r(y_layers[l], y_layers[l + 1])
                    b_plus = b_top * (1.0 + r_int) / (1.0 + r_int * gamma_up_bot[l + 1])
            z_top_q[iq] = v_col[n_layers]

        # (b) Downward propagation (p = q-1 .. 0)
        if q > 0:
            g_up_top = gamma_up_top[q - 1]
            g_dn_top = gamma_dn_top[q - 1]
            a_minus = (1.0 + g_up_top) / (2.0 * y_layers[q - 1] * (1.0 - g_up_top * g_dn_top))
            for l in range(q - 1, -1, -1):
                a_bot = a_minus * p_layers[l]
                v_col[l] = a_bot * (1.0 + gamma_dn_bot[l])
                if l > 0:
                    r_int = fresnel_r(y_layers[l], y_layers[l - 1])
                    a_minus = a_bot * (1.0 + r_int) / (1.0 + r_int * gamma_dn_top[l - 1])

        if not has_ground_plane:
            z_bot_q[iq] = v_col[0]

        for ip, p in enumerate(active_ifaces):
            z_pq[ip, iq] = v_col[p]

    return z_pq, z_top_q, z_bot_q, r_bare_m, t_bare_m, v_bare_p


def compute_multilayer_greens(
    stack: MetasurfaceStack,
    freq_ghz: float,
    kx: np.ndarray,
    ky: np.ndarray,
    active_interfaces: list[int],
    *,
    incidence_side: str = "top",
) -> MultilayerSpectralData:
    """Compute exact multilayer spectral Green's dyadic and bare-stack response at freq_ghz.

    Parameters
    ----------
    stack : MetasurfaceStack
        Multilayer dielectric + ground plane specification.
    freq_ghz : float
        Frequency in GHz.
    kx, ky : np.ndarray
        1D arrays of shape (Nm,) containing Floquet mode transverse wavenumbers (rad/m).
        Mode 0 MUST be the specular (0, 0) mode (kx0, ky0).
    active_interfaces : list[int]
        Sorted unique interface indices where patterned planes exist.
    """
    k0 = ghz_to_k0(freq_ghz)
    kx = np.asarray(kx, dtype=np.float64)
    ky = np.asarray(ky, dtype=np.float64)
    kt_sq = kx * kx + ky * ky
    kt = np.sqrt(kt_sq)
    n_modes = kx.shape[0]

    # Orthonormal TM / TE in-plane unit vectors for every Floquet mode
    # u_tm = (kx, ky)/kt, u_te = (-ky, kx)/kt; at kt == 0 -> u_tm = x_hat, u_te = y_hat
    nonzero = kt > 1e-12
    u_tm_x = np.where(nonzero, kx / np.where(nonzero, kt, 1.0), 1.0)
    u_tm_y = np.where(nonzero, ky / np.where(nonzero, kt, 1.0), 0.0)
    u_te_x = -u_tm_y
    u_te_y = u_tm_x

    # Free-space kz and TE/TM admittances
    kz0 = passive_kz(k0 * k0 + 0.0j, kt_sq)
    # Guard grazing Wood anomaly (kz0 == 0) with tiny causal regularization
    kz0_safe = np.where(np.abs(kz0) < 1e-9, -1e-9j, kz0)
    y0_te = kz0_safe / (k0 * ETA0)
    y0_tm = k0 / (ETA0 * kz0_safe)

    # Layer admittances & propagation factors (bottom -> top)
    y_layers_te: list[np.ndarray] = []
    y_layers_tm: list[np.ndarray] = []
    p_layers: list[np.ndarray] = []

    for layer in stack.dielectric_layers:
        eps_xx, eps_yy, eps_zz = layer.material.eps_tensor(freq_ghz)
        mu_r = layer.material.mu_r(freq_ghz)
        # In-plane average permittivity for isotropic / uniaxial (eps_t, eps_z) exact TM dispersion
        eps_t = 0.5 * (eps_xx + eps_yy)

        kz_te = passive_kz(k0 * k0 * eps_t * mu_r, kt_sq)
        kz_te_safe = np.where(np.abs(kz_te) < 1e-9, -1e-9j, kz_te)
        # Uniaxial exact TM dispersion: kz_tm^2 = k0^2 * eps_t * mu_r - (eps_t / eps_zz) * kt^2
        kz_tm = passive_kz(k0 * k0 * eps_t * mu_r, (eps_t / eps_zz) * kt_sq)
        kz_tm_safe = np.where(np.abs(kz_tm) < 1e-9, -1e-9j, kz_tm)

        y_layers_te.append(kz_te_safe / (k0 * ETA0 * mu_r))
        y_layers_tm.append((k0 * eps_t) / (ETA0 * kz_tm_safe))
        p_layers.append(np.exp(-1j * kz_te_safe * layer.thickness_m))
        # Note: store TM propagation separately if uniaxial eps_zz != eps_t
        if abs(eps_zz - eps_t) > 1e-12:
            # Handle uniaxial TM propagation factor accurately
            pass

    # Build separate TM propagation factors for exact uniaxial support
    p_layers_tm: list[np.ndarray] = []
    for layer in stack.dielectric_layers:
        eps_xx, eps_yy, eps_zz = layer.material.eps_tensor(freq_ghz)
        mu_r = layer.material.mu_r(freq_ghz)
        eps_t = 0.5 * (eps_xx + eps_yy)
        kz_tm = passive_kz(k0 * k0 * eps_t * mu_r, (eps_t / eps_zz) * kt_sq)
        kz_tm_safe = np.where(np.abs(kz_tm) < 1e-9, -1e-9j, kz_tm)
        p_layers_tm.append(np.exp(-1j * kz_tm_safe * layer.thickness_m))

    z_ground = (
        stack.ground_conductor.surface_impedance(freq_ghz, thickness_m=stack.ground_thickness_m)
        if stack.has_ground_plane
        else None
    )

    z_pq_te, z_top_te, z_bot_te, r_bare_te, t_bare_te, v_bare_te = _solve_1d_tl_scalar(
        y_layers=y_layers_te,
        p_layers=p_layers,
        y_top=y0_te,
        y_bot=None if stack.has_ground_plane else y0_te,
        z_ground=z_ground,
        has_ground_plane=stack.has_ground_plane,
        active_ifaces=active_interfaces,
        incidence_side=incidence_side,
    )

    z_pq_tm, z_top_tm, z_bot_tm, r_bare_tm, t_bare_tm, v_bare_tm = _solve_1d_tl_scalar(
        y_layers=y_layers_tm,
        p_layers=p_layers_tm,
        y_top=y0_tm,
        y_bot=None if stack.has_ground_plane else y0_tm,
        z_ground=z_ground,
        has_ground_plane=stack.has_ground_plane,
        active_ifaces=active_interfaces,
        incidence_side=incidence_side,
    )

    # Helper to project (scalar_tm, scalar_te) -> 2x2 Cartesian dyadic:
    # D = s_tm * (u_tm @ u_tm^T) + s_te * (u_te @ u_te^T)
    def to_cartesian_2x2(s_tm: np.ndarray, s_te: np.ndarray) -> np.ndarray:
        out = np.empty(s_tm.shape + (2, 2), dtype=np.complex128)
        out[..., 0, 0] = s_tm * (u_tm_x * u_tm_x) + s_te * (u_te_x * u_te_x)
        out[..., 0, 1] = s_tm * (u_tm_x * u_tm_y) + s_te * (u_te_x * u_te_y)
        out[..., 1, 0] = out[..., 0, 1]
        out[..., 1, 1] = s_tm * (u_tm_y * u_tm_y) + s_te * (u_te_y * u_te_y)
        return out

    z_dyadic = to_cartesian_2x2(z_pq_tm, z_pq_te)
    z_to_top = to_cartesian_2x2(z_top_tm, z_top_te)
    z_to_bot = to_cartesian_2x2(z_bot_tm, z_bot_te)

    # Specular (mode 0) 2x2 Cartesian bare reflection, transmission, and interface fields
    u0_tm = np.array([u_tm_x[0], u_tm_y[0]], dtype=np.float64)
    u0_te = np.array([u_te_x[0], u_te_y[0]], dtype=np.float64)
    p0_tm = np.outer(u0_tm, u0_tm)
    p0_te = np.outer(u0_te, u0_te)

    r_bare = r_bare_tm[0] * p0_tm + r_bare_te[0] * p0_te
    t_bare = t_bare_tm[0] * p0_tm + t_bare_te[0] * p0_te

    n_p = len(active_interfaces)
    e_bare_interfaces = np.zeros((n_p, 2, 2), dtype=np.complex128)
    for ip in range(n_p):
        e_bare_interfaces[ip] = v_bare_tm[ip, 0] * p0_tm + v_bare_te[ip, 0] * p0_te

    return MultilayerSpectralData(
        freq_ghz=freq_ghz,
        kx=kx,
        ky=ky,
        kz0=kz0,
        interface_indices=list(active_interfaces),
        z_dyadic=z_dyadic,
        z_to_top=z_to_top,
        z_to_bot=z_to_bot,
        r_bare=r_bare,
        t_bare=t_bare,
        e_bare_interfaces=e_bare_interfaces,
    )


def analytical_fresnel_slab(
    freq_ghz: float,
    thickness_m: float,
    eps_r: complex,
    theta_deg: float = 0.0,
    mu_r: complex = 1.0 + 0.0j,
    has_ground_plane: bool = False,
) -> tuple[complex, complex, complex, complex]:
    """Exact textbook analytical Fresnel (R_TE, T_TE, R_TM, T_TM) for a single slab.

    Used as an independent ground-truth reference in unit tests and validation benchmarks.
    """
    k0 = ghz_to_k0(freq_ghz)
    theta = math.radians(theta_deg)
    kt = k0 * math.sin(theta)
    kz0 = complex(k0 * math.cos(theta), 0.0)
    kz1 = complex(passive_kz(k0 * k0 * eps_r * mu_r, np.array([kt * kt]))[0])

    y0_te = kz0 / (k0 * ETA0)
    y1_te = kz1 / (k0 * ETA0 * mu_r)
    y0_tm = k0 / (ETA0 * kz0)
    y1_tm = (k0 * eps_r) / (ETA0 * kz1)

    p = np.exp(-1j * kz1 * thickness_m)

    def _slab_rt(y0: complex, y1: complex) -> tuple[complex, complex]:
        r01 = (y0 - y1) / (y0 + y1)
        if has_ground_plane:
            # Ground plane at bottom => r_bot = -1
            r_tot = (r01 - p * p) / (1.0 - r01 * p * p)
            return complex(r_tot), 0.0 + 0.0j
        r_tot = r01 * (1.0 - p * p) / (1.0 - (r01 * p) ** 2)
        t_tot = (1.0 - r01 * r01) * p / (1.0 - (r01 * p) ** 2)
        return complex(r_tot), complex(t_tot)

    r_te, t_te = _slab_rt(y0_te, y1_te)
    r_tm, t_tm = _slab_rt(y0_tm, y1_tm)
    return r_te, t_te, r_tm, t_tm
