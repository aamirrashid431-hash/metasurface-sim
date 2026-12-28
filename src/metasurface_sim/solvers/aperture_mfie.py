"""Multilayer Periodic Aperture Magnetic-Current (MFIE-MoM) Slot Solver.

Complementary dual formulation to `solve_rwg_mom` tailored for perforated metallic screens,
narrow-slot FSS, and bi-layer/multilayer chiral slot metasurfaces (e.g. Ullah & Rashid, MOTL 2021).

Physics & Formulation (strictly under exp(+j * omega * t)):
  - Closes every aperture Omega_q^ap = Cell \\ Metal_q with a PEC short via Schelkunoff equivalence.
  - Expands the unknown tangential equivalent magnetic surface current
        M_q(r) = E_t(r, z_q) x z_hat
    exclusively on conformal periodic RWG triangles meshing the narrow APERTURE Omega_q^ap,
    automatically enforcing E_t . t_rim = 0 (n_rim . M_q = 0) along every metallic slot rim.
  - Enforces tangential magnetic field continuity H_t(z_q^+) = H_t(z_q^-) using exact,
    overflow-safe multilayer stratified cavity short-circuit admittance matrices Y_pq(k_mn).
  - Reuses the Numba-JIT analytic triangle Fourier transform and BLAS ZGEMM assembly from rwg_mom.
  - Supports arbitrary multilayer stacks, grounded or ungrounded, oblique incidence (theta, phi),
    and bi-directional illumination ('top' or 'bottom'), returning the exact same SimulationResult.
"""

from __future__ import annotations

import math
import time
import warnings

import numpy as np

from metasurface_sim.constants import ETA0, ghz_to_k0
from metasurface_sim.geometry.cad import MetasurfaceStack, PatternedPlane
from metasurface_sim.geometry.mesher import RWGMesh, mesh_patterned_plane
from metasurface_sim.materials import PEC
from metasurface_sim.solvers.multilayer_green import passive_kz
from metasurface_sim.solvers.rwg_mom import (
    SimulationResult,
    _axial_ratio_db,
    build_floquet_indices,
    compute_rwg_fourier_matrices,
)


# =============================================================================
# Overflow-Safe 1D Multilayer Cavity Short-Circuit Admittance Builders
# =============================================================================


def _stack_region_admittance_2port(
    y_layers: list[np.ndarray],
    p_layers: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact overflow-safe 2x2 short-circuit admittance matrix of a multilayer dielectric cavity.

    A cavity bounded by closed PEC screens at bottom (port a) and top (port b) containing
    layers 0..L-1 (ordered bottom -> top) satisfies:
      I_a  = Y_aa * V_a + Y_ab * V_b      (upward current leaving bottom aperture a)
     -I_b  = Y_ba * V_a + Y_bb * V_b      (downward current leaving top aperture b)
    where I = -z_hat x H_t and V = E_t.

    Uses Redheffer wave-matrix cascade of single-layer admittances (strictly |P| <= 1, zero overflow).
    """
    n_layers = len(y_layers)
    if n_layers == 0:
        raise ValueError("Internal cavity between two screens must contain at least one dielectric layer.")

    def single_layer_y(yd: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p2 = p * p
        denom = 1.0 - p2
        # Guard lossless half-wave cavity pole (1 - P^2 == 0) with tiny passive regularization
        denom = np.where(np.abs(denom) < 1e-12, 1e-12 + 0.0j, denom)
        y_self = yd * (1.0 + p2) / denom
        y_mut = -yd * (2.0 * p) / denom
        return y_self, y_mut, y_mut, y_self

    yaa, yab, yba, ybb = single_layer_y(y_layers[0], p_layers[0])
    for l in range(1, n_layers):
        zaa, zab, zba, zbb = single_layer_y(y_layers[l], p_layers[l])
        # Star-cascade two 2-port admittance blocks sharing internal node m (ybb + zaa)
        ym = ybb + zaa
        ym = np.where(np.abs(ym) < 1e-12, 1e-12 + 0.0j, ym)
        inv_ym = 1.0 / ym
        new_yaa = yaa - (yab * yba) * inv_ym
        new_yab = -(yab * zab) * inv_ym
        new_yba = -(zba * yba) * inv_ym
        new_ybb = zbb - (zba * zab) * inv_ym
        yaa, yab, yba, ybb = new_yaa, new_yab, new_yba, new_ybb

    return yaa, yab, yba, ybb


def _halfspace_input_admittance_and_transfer(
    y_layers: list[np.ndarray],
    p_layers: list[np.ndarray],
    y_ext: np.ndarray,
    *,
    is_grounded_bottom: bool = False,
    z_ground: complex | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute input admittance Y_in looking out of an outer aperture through 0+ dielectric layers.

    Layers are ordered from the APERTURE outward toward the exterior boundary (free space or ground).

    Returns:
      y_in:        (Nm,) admittance seen looking outward from the aperture (I_out / V_ap)
      v_to_ext:    (Nm,) voltage transfer ratio V_ext / V_ap from aperture to exterior free space (0 if grounded)
      h_sc_ratio:  (Nm,) short-circuit current I_sc / V_inc at closed aperture for unit wave incident from exterior
    """
    n_modes = y_ext.shape[0]
    if len(y_layers) == 0:
        if is_grounded_bottom:
            # Grounded directly at the aperture -> cannot happen for an open aperture, guard with huge Y
            return np.full(n_modes, 1e12 + 0.0j, dtype=np.complex128), np.zeros(n_modes, dtype=np.complex128), np.zeros(n_modes, dtype=np.complex128)
        return y_ext.copy(), np.ones(n_modes, dtype=np.complex128), 2.0 * y_ext

    # Combine all dielectric layers between aperture (port a) and exterior interface (port b)
    yaa, yab, yba, ybb = _stack_region_admittance_2port(y_layers, p_layers)

    if is_grounded_bottom:
        if z_ground is None or abs(z_ground) < 1e-18:
            # Shorted at exterior boundary (V_b = 0)
            return yaa, np.zeros(n_modes, dtype=np.complex128), np.zeros(n_modes, dtype=np.complex128)
        y_term = np.full(n_modes, 1.0 / z_ground, dtype=np.complex128)
        denom = ybb + y_term
        denom = np.where(np.abs(denom) < 1e-12, 1e-12 + 0.0j, denom)
        y_in = yaa - (yab * yba) / denom
        return y_in, np.zeros(n_modes, dtype=np.complex128), np.zeros(n_modes, dtype=np.complex128)

    # Terminated by exterior free space of admittance y_ext at port b:
    # Port b condition (no incident wave): -I_b = -y_ext * V_b => (ybb + y_ext) * V_b = -yba * V_a
    denom = ybb + y_ext
    denom = np.where(np.abs(denom) < 1e-12, 1e-12 + 0.0j, denom)
    v_to_ext = -yba / denom
    y_in = yaa + yab * v_to_ext

    # Short-circuit current at closed aperture (V_a = 0) under unit exterior incident wave V_inc at port b:
    # At port b: (-I_b) + y_ext * V_b = 2 * y_ext * V_inc => (ybb + y_ext) * V_b = 2 * y_ext * V_inc
    # Then I_sc = -I_a(V_a=0) = -yab * V_b = -2 * y_ext * yab / (ybb + y_ext)
    h_sc_ratio = (-2.0 * y_ext * yab) / denom
    return y_in, v_to_ext, h_sc_ratio


def _build_aperture_spectral_system(
    stack: MetasurfaceStack,
    freq_ghz: float,
    kx: np.ndarray,
    ky: np.ndarray,
    active_interfaces: list[int],
    incidence_side: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact spectral magnetic-current admittance dyadic Y_M(p, q, m, 2, 2) and transfers.

    Returns:
      y_m_dyadic: (Np, Np, Nm, 2, 2) spectral admittance dyadic acting on M_tilde
      h_sc_top:   (2, 2) short-circuit H_t excitation on illuminated outer aperture (comp, pol_basis_tm_te)
      t_to_top:   (Nm, 2, 2) E_t transfer dyadic from topmost screen aperture to upper free space
      t_to_bot:   (Nm, 2, 2) E_t transfer dyadic from bottommost screen aperture to lower free space
      r_closed:   (2, 2) bare reflection of closed PEC top/bottom screen (mode 0)
      kz0:        (Nm,) free-space vertical wavenumber
      illum_slot: int (Np-1 for 'top', 0 for 'bottom')
    """
    k0 = ghz_to_k0(freq_ghz)
    kt_sq = kx * kx + ky * ky
    kt = np.sqrt(kt_sq)
    n_modes = kx.shape[0]
    n_p = len(active_interfaces)
    n_layers = len(stack.dielectric_layers)

    nonzero = kt > 1e-12
    u_tm_x = np.where(nonzero, kx / np.where(nonzero, kt, 1.0), 1.0)
    u_tm_y = np.where(nonzero, ky / np.where(nonzero, kt, 1.0), 0.0)
    u_te_x = -u_tm_y
    u_te_y = u_tm_x

    kz0 = passive_kz(k0 * k0 + 0.0j, kt_sq)
    kz0_safe = np.where(np.abs(kz0) < 1e-9, -1e-9j, kz0)
    y0_te = kz0_safe / (k0 * ETA0)
    y0_tm = k0 / (ETA0 * kz0_safe)

    # Layer admittances and propagation factors (bottom 0 -> top N-1)
    y_te_all: list[np.ndarray] = []
    y_tm_all: list[np.ndarray] = []
    p_te_all: list[np.ndarray] = []
    p_tm_all: list[np.ndarray] = []

    for layer in stack.dielectric_layers:
        eps_xx, eps_yy, eps_zz = layer.material.eps_tensor(freq_ghz)
        mu_r = layer.material.mu_r(freq_ghz)
        eps_t = 0.5 * (eps_xx + eps_yy)

        kz_te = passive_kz(k0 * k0 * eps_t * mu_r, kt_sq)
        kz_te_safe = np.where(np.abs(kz_te) < 1e-9, -1e-9j, kz_te)
        kz_tm = passive_kz(k0 * k0 * eps_t * mu_r, (eps_t / eps_zz) * kt_sq)
        kz_tm_safe = np.where(np.abs(kz_tm) < 1e-9, -1e-9j, kz_tm)

        y_te_all.append(kz_te_safe / (k0 * ETA0 * mu_r))
        y_tm_all.append((k0 * eps_t) / (ETA0 * kz_tm_safe))
        p_te_all.append(np.exp(-1j * kz_te_safe * layer.thickness_m))
        p_tm_all.append(np.exp(-1j * kz_tm_safe * layer.thickness_m))

    z_ground = (
        stack.ground_conductor.surface_impedance(freq_ghz, thickness_m=stack.ground_thickness_m)
        if stack.has_ground_plane
        else None
    )

    def assemble_scalar_y(
        y_lay: list[np.ndarray], p_lay: list[np.ndarray], y0: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, complex]:
        y_mat = np.zeros((n_p, n_p, n_modes), dtype=np.complex128)

        # 1. Bottom exterior region (layers 0 .. q_0 - 1, ordered from aperture q_0 downward!)
        q0 = active_interfaces[0]
        bot_yl = list(reversed(y_lay[:q0]))
        bot_pl = list(reversed(p_lay[:q0]))
        y_dn, v_to_bot, h_sc_bot = _halfspace_input_admittance_and_transfer(
            bot_yl, bot_pl, y0, is_grounded_bottom=stack.has_ground_plane, z_ground=z_ground
        )
        y_mat[0, 0] += y_dn

        # 2. Top exterior region (layers q_{Np-1} .. N-1, ordered from aperture q_{Np-1} upward!)
        qtop = active_interfaces[-1]
        top_yl = y_lay[qtop:n_layers]
        top_pl = p_lay[qtop:n_layers]
        y_up, v_to_top, h_sc_top = _halfspace_input_admittance_and_transfer(
            top_yl, top_pl, y0, is_grounded_bottom=False, z_ground=None
        )
        y_mat[n_p - 1, n_p - 1] += y_up

        # 3. Internal cavities between consecutive screens q_r and q_{r+1}
        for r in range(n_p - 1):
            qa = active_interfaces[r]
            qb = active_interfaces[r + 1]
            yaa, yab, yba, ybb = _stack_region_admittance_2port(y_lay[qa:qb], p_lay[qa:qb])
            y_mat[r, r] += yaa
            y_mat[r, r + 1] += yab
            y_mat[r + 1, r] += yba
            y_mat[r + 1, r + 1] += ybb

        # 4. Bare closed-PEC reflection coefficient at mode 0 on the illuminated side
        if incidence_side == "top":
            if len(top_yl) == 0:
                r_cl = -1.0 + 0.0j
            else:
                # Reflection looking down from upper free space into shorted superstrate
                _, _, _, ybb_s = _stack_region_admittance_2port(top_yl, top_pl)
                r_cl = complex((y0[0] - ybb_s[0]) / (y0[0] + ybb_s[0]))
            h_sc_illum = h_sc_top[0]
        else:
            if len(bot_yl) == 0:
                r_cl = -1.0 + 0.0j
            else:
                _, _, _, ybb_s = _stack_region_admittance_2port(bot_yl, bot_pl)
                r_cl = complex((y0[0] - ybb_s[0]) / (y0[0] + ybb_s[0]))
            h_sc_illum = h_sc_bot[0]

        return y_mat, v_to_top, v_to_bot, h_sc_illum, r_cl

    y_te_mat, v_top_te, v_bot_te, hsc_te, rcl_te = assemble_scalar_y(y_te_all, p_te_all, y0_te)
    y_tm_mat, v_top_tm, v_bot_tm, hsc_tm, rcl_tm = assemble_scalar_y(y_tm_all, p_tm_all, y0_tm)

    # Convert scalar (Y_TE, Y_TM) to magnetic-current Cartesian dyadic Y_M:
    # By exact EM duality (M = E_t x z_hat): M_TM <-> E_TE (carries Y_TE), M_TE <-> -E_TM (carries Y_TM)!
    def to_cartesian_m(s_te: np.ndarray, s_tm: np.ndarray) -> np.ndarray:
        out = np.empty(s_te.shape + (2, 2), dtype=np.complex128)
        out[..., 0, 0] = s_te * (u_tm_x * u_tm_x) + s_tm * (u_te_x * u_te_x)
        out[..., 0, 1] = s_te * (u_tm_x * u_tm_y) + s_tm * (u_te_x * u_te_y)
        out[..., 1, 0] = out[..., 0, 1]
        out[..., 1, 1] = s_te * (u_tm_y * u_tm_y) + s_tm * (u_te_y * u_te_y)
        return out

    # Electric-field transfer dyadic (maps E_t at outer aperture -> E_t in exterior free space)
    def to_cartesian_e(s_tm: np.ndarray, s_te: np.ndarray) -> np.ndarray:
        out = np.empty(s_tm.shape + (2, 2), dtype=np.complex128)
        out[..., 0, 0] = s_tm * (u_tm_x * u_tm_x) + s_te * (u_te_x * u_te_x)
        out[..., 0, 1] = s_tm * (u_tm_x * u_tm_y) + s_te * (u_te_x * u_te_y)
        out[..., 1, 0] = out[..., 0, 1]
        out[..., 1, 1] = s_tm * (u_tm_y * u_tm_y) + s_te * (u_te_y * u_te_y)
        return out

    y_m_dyadic = to_cartesian_m(y_te_mat, y_tm_mat)
    t_to_top = to_cartesian_e(v_top_tm, v_top_te)
    t_to_bot = to_cartesian_e(v_bot_tm, v_bot_te)

    # Mode-0 unit vectors and closed-PEC bare reflection matrix
    u0_tm = np.array([u_tm_x[0], u_tm_y[0]], dtype=np.float64)
    u0_te = np.array([u_te_x[0], u_te_y[0]], dtype=np.float64)
    p0_tm = np.outer(u0_tm, u0_tm)
    p0_te = np.outer(u0_te, u0_te)
    r_closed = rcl_tm * p0_tm + rcl_te * p0_te

    # Short-circuit excitation vector acting on M (identical sign for top & bottom):
    # Pol 0 (TM): E_inc = cos(theta)*u0_tm => E_inc x z_hat = -cos(theta)*u0_te => RHS = -hsc_tm * cos(theta) * u0_te
    # Pol 1 (TE): E_inc = 1.0*u0_te        => E_inc x z_hat = +1.0*u0_tm        => RHS = +hsc_te * u0_tm
    # Store scaling factors (hsc_tm, hsc_te) as 2-vector for mode 0
    hsc_pair = np.array([hsc_tm, hsc_te], dtype=np.complex128)
    illum_slot = (n_p - 1) if incidence_side == "top" else 0
    return y_m_dyadic, hsc_pair, t_to_top, t_to_bot, r_closed, kz0, illum_slot


# =============================================================================
# Main Public Aperture MFIE-MoM Solver
# =============================================================================


def solve_aperture_mfie(
    stack: MetasurfaceStack,
    freqs_ghz: np.ndarray | list[float],
    *,
    theta_deg: float = 0.0,
    phi_deg: float = 0.0,
    n_harmonics: int | None = None,
    h_max: float | None = None,
    circular_truncation: bool = False,
    incidence_side: str = "top",
    store_currents: bool = False,
) -> SimulationResult:
    """Solve a multilayer perforated-screen / slotted metasurface via Aperture MFIE-MoM.

    Automatically complements every PatternedPlane geometry (Aperture = Cell \\ Metal) and expands
    equivalent magnetic currents M = E_t x z_hat strictly on the narrow slots.

    Parameters
    ----------
    stack : MetasurfaceStack
        Periodic stack whose PatternedPlane geometries define the METALLIC screen regions.
        (Empty apertures are computed automatically as cell_box.difference(plane.geometry).)
    freqs_ghz : array-like of float
        Frequency grid in GHz.
    theta_deg, phi_deg : float
        Polar and azimuthal incidence angles in degrees.
    n_harmonics : int | None
        Floquet truncation order M. If None, automatically selects M >= 8 with N_modes >= 3*N_edges.
    h_max : float | None
        Maximum conformal triangle edge length inside the APERTURE slots (in meters).
    circular_truncation : bool
        If True, retain Floquet modes inside m^2 + n^2 <= M^2 (~22% fewer modes).
    incidence_side : {"top", "bottom"}
        Illuminated side ("top" = -z; "bottom" = +z for ungrounded stacks).
    store_currents : bool
        If True, retain solved magnetic RWG current coefficients in result.j_coeffs.
    """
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
    if len(stack.planes) == 0:
        raise ValueError("solve_aperture_mfie requires at least one PatternedPlane screen.")

    px = stack.period_x_m
    py = stack.period_y_m
    area_cell = px * py
    cell_box = stack.unit_cell_box()

    theta = math.radians(theta_deg)
    phi = math.radians(phi_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    cos_p = math.cos(phi)
    sin_p = math.sin(phi)

    # 1. Complement every PatternedPlane -> Aperture geometry and mesh conformally
    # Sort planes by interface index (bottom -> top) and ensure unique interfaces
    plane_entries: list[tuple[int, int, PatternedPlane]] = []
    for p_idx, plane in enumerate(stack.planes):
        iface = stack.resolved_interface_idx(plane)
        plane_entries.append((iface, p_idx, plane))
    plane_entries.sort(key=lambda item: item[0])

    active_interfaces = [item[0] for item in plane_entries]
    if len(set(active_interfaces)) != len(active_interfaces):
        raise ValueError("solve_aperture_mfie requires at most one perforated screen per stack interface.")

    meshes: list[RWGMesh] = []
    for slot_idx, (iface, p_idx, plane) in enumerate(plane_entries):
        ap_geom = cell_box.difference(plane.geometry)
        ap_plane = PatternedPlane(
            geometry=ap_geom,
            conductor=PEC(),
            interface_idx=iface,
            label=f"{plane.label}_aperture",
        )
        msh = mesh_patterned_plane(
            ap_plane, px, py, h_max=h_max, plane_index=slot_idx, interface_idx=iface
        )
        meshes.append(msh)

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
        min_modes = max(289, 3 * max_plane_edges)
        if circular_truncation:
            m_auto = int(math.ceil(math.sqrt(min_modes / math.pi)))
        else:
            m_auto = int(math.ceil(0.5 * (math.sqrt(min_modes) - 1.0)))
        n_harmonics = max(8, min(30, m_auto))
        if m_auto > 30:
            warnings.warn(
                f"Auto Floquet order capped at M=30 (aperture mesh has {max_plane_edges} edges; "
                f"recommended M>={m_auto} for relative convergence).",
                UserWarning,
                stacklevel=2,
            )

    # 2. Build Floquet spatial-harmonic grid
    m_idx, n_idx = build_floquet_indices(n_harmonics, circular=circular_truncation)
    n_modes = m_idx.shape[0]
    if max_plane_edges > 250 and n_modes < 2 * max_plane_edges:
        warnings.warn(
            f"Spectral relative convergence warning: n_modes={n_modes} < 2*max_plane_edges "
            f"({2 * max_plane_edges}). Increase n_harmonics.",
            UserWarning,
            stacklevel=2,
        )
    gx = (2.0 * math.pi / px) * m_idx
    gy = (2.0 * math.pi / py) * n_idx

    is_normal = abs(theta_deg) < 1e-12
    cached_fx: list[np.ndarray] = []
    cached_fy: list[np.ndarray] = []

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
            else:
                cached_fx.append(np.zeros((0, n_modes), dtype=np.complex128))
                cached_fy.append(np.zeros((0, n_modes), dtype=np.complex128))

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
    m_store = (
        np.zeros((n_freqs, total_edges, 2), dtype=np.complex128)
        if store_currents
        else None
    )

    u0_tm = np.array([cos_p, sin_p], dtype=np.float64)
    u0_te = np.array([-sin_p, cos_p], dtype=np.float64)
    e_inc_mat = np.column_stack([cos_t * u0_tm, u0_te]).astype(np.complex128)

    n_p = len(meshes)

    # 3. Frequency sweep
    for fi in range(n_freqs):
        f_ghz = float(freqs[fi])
        k0 = ghz_to_k0(f_ghz)
        kx0 = k0 * sin_t * cos_p
        ky0 = k0 * sin_t * sin_p
        kx = kx0 + gx
        ky = ky0 + gy

        y_m_dyadic, hsc_pair, t_to_top, t_to_bot, r_closed, kz0, illum_slot = (
            _build_aperture_spectral_system(
                stack, f_ghz, kx, ky, active_interfaces, incidence_side
            )
        )

        # Bare closed-screen reflection (specular mode 0)
        e_ref_modes = np.zeros((n_modes, 2, 2), dtype=np.complex128)
        e_trans_modes = np.zeros((n_modes, 2, 2), dtype=np.complex128)
        e_ref_modes[0] = r_closed @ e_inc_mat

        if total_edges > 0:
            if is_normal:
                fx_list = cached_fx
                fy_list = cached_fy
            else:
                fx_list = []
                fy_list = []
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
                    else:
                        fx_list.append(np.zeros((0, n_modes), dtype=np.complex128))
                        fy_list.append(np.zeros((0, n_modes), dtype=np.complex128))

            # Assemble Galerkin admittance matrix Y_sys and RHS H_sys
            y_sys = np.zeros((total_edges, total_edges), dtype=np.complex128)
            h_sys = np.zeros((total_edges, 2), dtype=np.complex128)
            inv_area = 1.0 / area_cell

            # RHS excitation strictly on the illuminated outer screen (illum_slot)
            # Pol 0 (TM): -hsc_tm * cos(theta) * u0_te
            # Pol 1 (TE): +hsc_te * u0_tm
            h_exc = np.column_stack(
                [-hsc_pair[0] * cos_t * u0_te, hsc_pair[1] * u0_tm]
            ).astype(np.complex128)

            for p_idx, msh_p in enumerate(meshes):
                ne_p = msh_p.num_edges
                if ne_p == 0:
                    continue
                off_p = edge_offsets[p_idx]
                sl_p = slice(off_p, off_p + ne_p)

                fx_p = fx_list[p_idx]
                fy_p = fy_list[p_idx]
                fx_p_h = np.conj(fx_p)
                fy_p_h = np.conj(fy_p)

                if p_idx == illum_slot:
                    h_sys[sl_p, 0] = fx_p_h[:, 0] * h_exc[0, 0] + fy_p_h[:, 0] * h_exc[1, 0]
                    h_sys[sl_p, 1] = fx_p_h[:, 0] * h_exc[0, 1] + fy_p_h[:, 0] * h_exc[1, 1]

                for q_idx, msh_q in enumerate(meshes):
                    ne_q = msh_q.num_edges
                    if ne_q == 0:
                        continue
                    # Tridiagonal coupling in cavity stacks: skip non-adjacent screens
                    if abs(p_idx - q_idx) > 1:
                        continue
                    off_q = edge_offsets[q_idx]
                    sl_q = slice(off_q, off_q + ne_q)

                    y_d = y_m_dyadic[p_idx, q_idx]  # (Nm, 2, 2)
                    fx_q = fx_list[q_idx]
                    fy_q = fy_list[q_idx]

                    y_blk = (
                        (fx_p_h * y_d[:, 0, 0]) @ fx_q.T
                        + (fx_p_h * y_d[:, 0, 1]) @ fy_q.T
                        + (fy_p_h * y_d[:, 1, 0]) @ fx_q.T
                        + (fy_p_h * y_d[:, 1, 1]) @ fy_q.T
                    ) * inv_area
                    y_sys[sl_p, sl_q] += y_blk

            m_sol = np.linalg.solve(y_sys, h_sys)  # (total_edges, 2)
            if m_store is not None:
                m_store[fi] = m_sol

            # Reconstruct scattered E_t on top screen (n_p - 1) and bottom screen (0)
            def screen_et_tilde(slot: int) -> tuple[np.ndarray, np.ndarray]:
                ne_s = meshes[slot].num_edges
                if ne_s == 0:
                    z0 = np.zeros((n_modes, 2), dtype=np.complex128)
                    return z0, z0
                off_s = edge_offsets[slot]
                m_s = m_sol[off_s : off_s + ne_s]
                mx_tilde = fx_list[slot].T @ m_s  # (Nm, 2)
                my_tilde = fy_list[slot].T @ m_s  # (Nm, 2)
                # E_t = z_hat x M = (-M_y, +M_x)
                return -my_tilde, mx_tilde

            et_top_x, et_top_y = screen_et_tilde(n_p - 1)
            et_bot_x, et_bot_y = screen_et_tilde(0)

            e_out_top_x = inv_area * (t_to_top[:, 0, 0:1] * et_top_x + t_to_top[:, 0, 1:2] * et_top_y)
            e_out_top_y = inv_area * (t_to_top[:, 1, 0:1] * et_top_x + t_to_top[:, 1, 1:2] * et_top_y)

            if not stack.has_ground_plane:
                e_out_bot_x = inv_area * (t_to_bot[:, 0, 0:1] * et_bot_x + t_to_bot[:, 0, 1:2] * et_bot_y)
                e_out_bot_y = inv_area * (t_to_bot[:, 1, 0:1] * et_bot_x + t_to_bot[:, 1, 1:2] * et_bot_y)
            else:
                e_out_bot_x = np.zeros((n_modes, 2), dtype=np.complex128)
                e_out_bot_y = np.zeros((n_modes, 2), dtype=np.complex128)

            if incidence_side == "top":
                e_ref_modes[:, 0, :] += e_out_top_x
                e_ref_modes[:, 1, :] += e_out_top_y
                e_trans_modes[:, 0, :] += e_out_bot_x
                e_trans_modes[:, 1, :] += e_out_bot_y
            else:
                e_ref_modes[:, 0, :] += e_out_bot_x
                e_ref_modes[:, 1, :] += e_out_bot_y
                e_trans_modes[:, 0, :] += e_out_top_x
                e_trans_modes[:, 1, :] += e_out_top_y

        # 4. Project specular (mode 0) fields onto power-normalized (TM, TE) Jones matrix
        r_tm_0 = (u0_tm[0] * e_ref_modes[0, 0, :] + u0_tm[1] * e_ref_modes[0, 1, :]) / cos_t
        r_te_0 = u0_te[0] * e_ref_modes[0, 0, :] + u0_te[1] * e_ref_modes[0, 1, :]
        r_xx[fi], r_xy[fi] = r_tm_0[0], r_tm_0[1]
        r_yx[fi], r_yy[fi] = r_te_0[0], r_te_0[1]

        if not stack.has_ground_plane:
            t_tm_0 = (u0_tm[0] * e_trans_modes[0, 0, :] + u0_tm[1] * e_trans_modes[0, 1, :]) / cos_t
            t_te_0 = u0_te[0] * e_trans_modes[0, 0, :] + u0_te[1] * e_trans_modes[0, 1, :]
            t_xx[fi], t_xy[fi] = t_tm_0[0], t_tm_0[1]
            t_yx[fi], t_yy[fi] = t_te_0[0], t_te_0[1]

        # 5. Propagating higher-order Floquet grating-lobe normalized powers
        if n_modes > 1:
            kz_ho = kz0[1:]
            prop_mask = (kz_ho.real > 1e-9) & (np.abs(kz_ho.imag) < 1e-9)
            if np.any(prop_mask):
                p_idx_ho = np.nonzero(prop_mask)[0] + 1
                kx_p = kx[p_idx_ho]
                ky_p = ky[p_idx_ho]
                kt_p = np.hypot(kx_p, ky_p)
                kz_p = kz0[p_idx_ho].real
                cos_m = kz_p / k0

                nz = kt_p > 1e-12
                utm_x = np.where(nz, kx_p / np.where(nz, kt_p, 1.0), 1.0)
                utm_y = np.where(nz, ky_p / np.where(nz, kt_p, 1.0), 0.0)
                ute_x = -utm_y
                ute_y = utm_x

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

    # 6. Derived physical observables (100% consistent with solve_rwg_mom)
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

    t_rr = 0.5 * ((t_xx + t_yy) + 1j * (t_xy - t_yx))
    t_rl = 0.5 * ((t_xx - t_yy) - 1j * (t_xy + t_yx))
    t_lr = 0.5 * ((t_xx - t_yy) + 1j * (t_xy + t_yx))
    t_ll = 0.5 * ((t_xx + t_yy) - 1j * (t_xy - t_yx))

    r_rr = 0.5 * ((r_xx - r_yy) + 1j * (r_xy + r_yx))
    r_rl = 0.5 * ((r_xx + r_yy) - 1j * (r_xy - r_yx))
    r_lr = 0.5 * ((r_xx + r_yy) + 1j * (r_xy - r_yx))
    r_ll = 0.5 * ((r_xx - r_yy) - 1j * (r_xy + r_yx))

    ar_ref_x_db = _axial_ratio_db(r_xx, r_yx)
    ar_ref_y_db = _axial_ratio_db(r_xy, r_yy)

    at_lin_x = abs_tyx2 - abs_txy2
    at_circ = np.abs(t_rl) ** 2 - np.abs(t_lr) ** 2

    r_uu = 0.5 * (r_xx + r_yy + r_xy + r_yx)
    r_vv = 0.5 * (r_xx + r_yy - r_xy - r_yx)
    phase_diff_uv_deg = np.degrees(np.angle(r_uu / np.where(np.abs(r_vv) > 1e-24, r_vv, 1e-24)))

    max_passivity_violation = float(max(0.0, float(np.max(-a_true_x)), float(np.max(-a_true_y))))
    max_reciprocity_error = float(np.max(np.abs(r_xy - r_yx)))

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
        elapsed_s=time.perf_counter() - t_start,
        meshes=meshes,
        j_coeffs=m_store,
    )
