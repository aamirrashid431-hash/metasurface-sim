"""Dual Slot / Aperture Spectral-Domain MFIE-MoM solver for Babinet complementary metasurfaces.

Solves perforated conducting screens (slots, annular apertures, inductive grids, complementary SRRs)
by expanding equivalent tangential magnetic surface current `M_s = E_slot x z_hat` in conformal
RWG basis functions strictly over the *aperture* domain—requiring 5-20x fewer unknowns than
meshing the complementary metallic screen with EFIE.

Time-harmonic convention: exp(+j * omega * t), exact Babinet duality with `solve_rwg_mom`.
"""

from __future__ import annotations

import math
import time

import numpy as np

from metasurface_sim.backends.base import ConventionBridge
from metasurface_sim.constants import ETA0, ghz_to_k0
from metasurface_sim.geometry.cad import MetasurfaceStack, PatternedPlane
from metasurface_sim.geometry.mesher import RWGMesh, mesh_patterned_plane
from metasurface_sim.solvers.multilayer_green import passive_kz
from metasurface_sim.solvers.rwg_mom import (
    SimulationResult,
    build_floquet_indices,
    compute_rwg_fourier_matrices,
)


def _layer_stack_input_admittance_down(
    stack: MetasurfaceStack,
    freq_ghz: float,
    kt_sq: np.ndarray,
    slot_iface: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact downward-looking modal admittances (Y_tm_down, Y_te_down) and
    aperture-to-bottom voltage transfer ratios (T_tm_down, T_te_down) for all modes at `slot_iface`.
    """
    k0 = ghz_to_k0(freq_ghz)
    n_modes = kt_sq.shape[0]
    kz0 = passive_kz(k0 * k0, kt_sq)
    y0_tm = (k0 / ETA0) / kz0
    y0_te = kz0 / (k0 * ETA0)

    # Bottom termination (below layer 0)
    if stack.has_ground_plane:
        zs_g = stack.ground_conductor.surface_impedance(freq_ghz)
        if abs(zs_g) < 1e-14:
            # PEC short circuit: Y_bot = infinity -> track via reflection coefficient Gamma = -1
            gamma_tm = -np.ones(n_modes, dtype=np.complex128)
            gamma_te = -np.ones(n_modes, dtype=np.complex128)
        else:
            yg = 1.0 / zs_g
            gamma_tm = (y0_tm - yg) / (y0_tm + yg)
            gamma_te = (y0_te - yg) / (y0_te + yg)
    else:
        gamma_tm = np.zeros(n_modes, dtype=np.complex128)
        gamma_te = np.zeros(n_modes, dtype=np.complex128)

    # Cascade layers 0 .. slot_iface-1 upward using stable reflection coefficient + voltage transfer
    y_ref_tm = y0_tm.copy()
    y_ref_te = y0_te.copy()
    # Voltage transfer from current interface down to bottom free space (only meaningful if no ground)
    v_trans_tm = np.ones(n_modes, dtype=np.complex128)
    v_trans_te = np.ones(n_modes, dtype=np.complex128)

    for l_idx in range(slot_iface):
        layer = stack.dielectric_layers[l_idx]
        eps_r = layer.material.eps_r(freq_ghz)
        mu_r = layer.material.mu_r(freq_ghz)
        d = layer.thickness_m

        kz_l = passive_kz(k0 * k0 * eps_r * mu_r, kt_sq)
        y_l_tm = (k0 * eps_r / ETA0) / kz_l
        y_l_te = kz_l / (k0 * ETA0 * mu_r)

        # Match from layer l down to reference medium below
        r_tm = (y_l_tm - y_ref_tm) / (y_l_tm + y_ref_tm)
        r_te = (y_l_te - y_ref_te) / (y_l_te + y_ref_te)
        g_bot_tm = (r_tm + gamma_tm) / (1.0 + r_tm * gamma_tm)
        g_bot_te = (r_te + gamma_te) / (1.0 + r_te * gamma_te)

        p = np.exp(-1j * kz_l * d)
        p2 = p * p
        gamma_tm = g_bot_tm * p2
        gamma_te = g_bot_te * p2
        y_ref_tm = y_l_tm
        y_ref_te = y_l_te

        # Voltage ratio V_bot / V_top across layer l:
        # V(top) = V+ * (1 + g_bot * p^2), V(bot) = V+ * p * (1 + g_bot)
        v_trans_tm = v_trans_tm * (p * (1.0 + g_bot_tm) / (1.0 + gamma_tm))
        v_trans_te = v_trans_te * (p * (1.0 + g_bot_te) / (1.0 + gamma_te))

    # Convert (y_ref, gamma) to downward input admittance Y_down = y_ref * (1 - gamma) / (1 + gamma)
    # Guard exact short-circuit resonance (1 + gamma == 0)
    y_dn_tm = y_ref_tm * (1.0 - gamma_tm) / np.where(np.abs(1.0 + gamma_tm) > 1e-14, 1.0 + gamma_tm, 1e-14)
    y_dn_te = y_ref_te * (1.0 - gamma_te) / np.where(np.abs(1.0 + gamma_te) > 1e-14, 1.0 + gamma_te, 1e-14)
    return y_dn_tm, y_dn_te, v_trans_tm, v_trans_te


def _layer_stack_input_admittance_up(
    stack: MetasurfaceStack,
    freq_ghz: float,
    kt_sq: np.ndarray,
    slot_iface: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact upward-looking modal admittances (Y_tm_up, Y_te_up) and
    aperture-to-top voltage transfer ratios (T_tm_up, T_te_up) for all modes above `slot_iface`.
    """
    k0 = ghz_to_k0(freq_ghz)
    n_modes = kt_sq.shape[0]
    kz0 = passive_kz(k0 * k0, kt_sq)
    y0_tm = (k0 / ETA0) / kz0
    y0_te = kz0 / (k0 * ETA0)

    gamma_tm = np.zeros(n_modes, dtype=np.complex128)
    gamma_te = np.zeros(n_modes, dtype=np.complex128)
    y_ref_tm = y0_tm.copy()
    y_ref_te = y0_te.copy()
    v_trans_tm = np.ones(n_modes, dtype=np.complex128)
    v_trans_te = np.ones(n_modes, dtype=np.complex128)

    n_layers = len(stack.dielectric_layers)
    for l_idx in range(n_layers - 1, slot_iface - 1, -1):
        layer = stack.dielectric_layers[l_idx]
        eps_r = layer.material.eps_r(freq_ghz)
        mu_r = layer.material.mu_r(freq_ghz)
        d = layer.thickness_m

        kz_l = passive_kz(k0 * k0 * eps_r * mu_r, kt_sq)
        y_l_tm = (k0 * eps_r / ETA0) / kz_l
        y_l_te = kz_l / (k0 * ETA0 * mu_r)

        r_tm = (y_l_tm - y_ref_tm) / (y_l_tm + y_ref_tm)
        r_te = (y_l_te - y_ref_te) / (y_l_te + y_ref_te)
        g_top_tm = (r_tm + gamma_tm) / (1.0 + r_tm * gamma_tm)
        g_top_te = (r_te + gamma_te) / (1.0 + r_te * gamma_te)

        p = np.exp(-1j * kz_l * d)
        gamma_tm = g_top_tm * p * p
        gamma_te = g_top_te * p * p
        y_ref_tm = y_l_tm
        y_ref_te = y_l_te
        v_trans_tm = v_trans_tm * (p * (1.0 + g_top_tm) / (1.0 + gamma_tm))
        v_trans_te = v_trans_te * (p * (1.0 + g_top_te) / (1.0 + gamma_te))

    y_up_tm = y_ref_tm * (1.0 - gamma_tm) / np.where(np.abs(1.0 + gamma_tm) > 1e-14, 1.0 + gamma_tm, 1e-14)
    y_up_te = y_ref_te * (1.0 - gamma_te) / np.where(np.abs(1.0 + gamma_te) > 1e-14, 1.0 + gamma_te, 1e-14)
    return y_up_tm, y_up_te, v_trans_tm, v_trans_te


def solve_slot_mfie(
    stack: MetasurfaceStack,
    freqs_ghz: np.ndarray | list[float],
    *,
    theta_deg: float = 0.0,
    phi_deg: float = 0.0,
    n_harmonics: int | None = None,
    h_max: float | None = None,
) -> SimulationResult:
    """Solve a single-plane perforated PEC aperture/slot metasurface via Dual Slot MFIE-MoM.

    The plane's `geometry` represents the OPEN APERTURE(S) cut into an infinite PEC screen
    at `plane.interface_idx` (default: top interface). Supports arbitrary 2D Bravais lattices,
    dielectric superstrates/substrates, optional ground planes, and oblique incidence.
    """
    t0 = time.perf_counter()
    freqs = np.asarray(freqs_ghz, dtype=np.float64)
    nf = freqs.shape[0]
    if nf == 0:
        raise ValueError("freqs_ghz must contain at least one frequency.")
    if len(stack.planes) != 1:
        raise ValueError(
            f"solve_slot_mfie expects exactly 1 aperture PatternedPlane, got {len(stack.planes)}."
        )

    plane: PatternedPlane = stack.planes[0]
    slot_iface = stack.resolved_interface_idx(plane)
    lat = stack.resolved_lattice()
    area_cell = lat.area_m2
    px, py = stack.period_x_m, stack.period_y_m

    # Mesh ONLY the open slot aperture domain
    msh: RWGMesh = mesh_patterned_plane(
        plane, px, py, h_max=h_max, plane_index=0, interface_idx=slot_iface
    )
    ne = msh.num_edges
    nt = msh.num_triangles

    if n_harmonics is None:
        min_modes = max(289, 3 * max(ne, 1))
        m_auto = int(math.ceil(0.5 * (math.sqrt(min_modes) - 1.0)))
        n_harmonics = max(8, min(18, m_auto))

    m_idx, n_idx = build_floquet_indices(n_harmonics)
    n_modes = m_idx.shape[0]
    gx, gy = lat.floquet_wavevectors(m_idx, n_idx)

    th = math.radians(theta_deg)
    ph = math.radians(phi_deg)
    cos_t = math.cos(th)
    sin_t = math.sin(th)
    cos_p = math.cos(ph)
    sin_p = math.sin(ph)

    u0_tm = np.array([cos_p, sin_p], dtype=np.float64)
    u0_te = np.array([-sin_p, cos_p], dtype=np.float64)
    # Incident tangential E at top free space for unit total |E_inc| = 1
    e_inc_mat = np.column_stack([cos_t * u0_tm, u0_te]).astype(np.complex128)

    is_normal = abs(theta_deg) < 1e-12
    cached_gx_m: np.ndarray | None = None
    cached_gy_m: np.ndarray | None = None
    if is_normal and ne > 0:
        fx0, fy0 = compute_rwg_fourier_matrices(
            msh.vertices, msh.t_plus, msh.t_minus, msh.v_plus, msh.v_minus,
            msh.edge_v0, msh.edge_v1, msh.edge_lengths, msh.periodic_shift,
            msh.triangles, gx, gy, 0.0, 0.0, px, py,
        )
        # E_slot = z_hat x M_s = (-M_y, +M_x) => g_x = -f_y, g_y = +f_x
        cached_gx_m = -fy0
        cached_gy_m = fx0

    r_xx = np.zeros(nf, dtype=np.complex128)
    r_xy = np.zeros(nf, dtype=np.complex128)
    r_yx = np.zeros(nf, dtype=np.complex128)
    r_yy = np.zeros(nf, dtype=np.complex128)
    t_xx = np.zeros(nf, dtype=np.complex128)
    t_xy = np.zeros(nf, dtype=np.complex128)
    t_yx = np.zeros(nf, dtype=np.complex128)
    t_yy = np.zeros(nf, dtype=np.complex128)
    pg_rx = np.zeros(nf, dtype=np.float64)
    pg_ry = np.zeros(nf, dtype=np.float64)
    pg_tx = np.zeros(nf, dtype=np.float64)
    pg_ty = np.zeros(nf, dtype=np.float64)

    inv_area = 1.0 / area_cell

    for fi in range(nf):
        f_ghz = float(freqs[fi])
        k0 = ghz_to_k0(f_ghz)
        kx0 = k0 * sin_t * cos_p
        ky0 = k0 * sin_t * sin_p
        kx = kx0 + gx
        ky = ky0 + gy
        kt_sq = kx * kx + ky * ky
        kt = np.sqrt(kt_sq)
        kz0 = passive_kz(k0 * k0, kt_sq)

        # Modal TM/TE unit vectors for every Floquet mode
        nz = kt > 1e-12
        utm_x = np.where(nz, kx / np.where(nz, kt, 1.0), cos_p)
        utm_y = np.where(nz, ky / np.where(nz, kt, 1.0), sin_p)
        ute_x = -utm_y
        ute_y = utm_x

        y_dn_tm, y_dn_te, vt_dn_tm, vt_dn_te = _layer_stack_input_admittance_down(stack, f_ghz, kt_sq, slot_iface)
        y_up_tm, y_up_te, vt_up_tm, vt_up_te = _layer_stack_input_admittance_up(stack, f_ghz, kt_sq, slot_iface)

        y_sum_tm = y_up_tm + y_dn_tm
        y_sum_te = y_up_te + y_dn_te

        # Build 2x2 Cartesian admittance dyadic Y_tot(m) for all modes
        y_tot = np.zeros((n_modes, 2, 2), dtype=np.complex128)
        y_tot[:, 0, 0] = y_sum_tm * utm_x * utm_x + y_sum_te * ute_x * ute_x
        y_tot[:, 0, 1] = y_sum_tm * utm_x * utm_y + y_sum_te * ute_x * ute_y
        y_tot[:, 1, 0] = y_tot[:, 0, 1]
        y_tot[:, 1, 1] = y_sum_tm * utm_y * utm_y + y_sum_te * ute_y * ute_y

        # Short-circuit reflection at top free space (screen completely closed with PEC at slot_iface)
        # For top-interface screen (slot_iface == len(dielectric_layers)):
        #   R_sc = -I, J_sc = 2 * Y_0 * E_inc_t
        # For general superstrate above slot_iface, compute short-circuit reflection & J_sc via modal TL:
        y0_tm_0 = (k0 / ETA0) / kz0[0]
        y0_te_0 = kz0[0] / (k0 * ETA0)
        if slot_iface == len(stack.dielectric_layers):
            r_sc_tm = -1.0 + 0.0j
            r_sc_te = -1.0 + 0.0j
            j_sc_tm = 2.0 * y0_tm_0
            j_sc_te = 2.0 * y0_te_0
            s_top_tm = np.ones(n_modes, dtype=np.complex128)
            s_top_te = np.ones(n_modes, dtype=np.complex128)
        else:
            # General superstrate: short-circuit at slot_iface reflects with Gamma_sc = -1 upward
            # Compute R_sc looking down from top air into superstrate terminated by PEC at slot_iface
            sub_stack = MetasurfaceStack(
                name="_sup",
                period_x_m=px,
                period_y_m=py,
                dielectric_layers=stack.dielectric_layers[slot_iface:],
                planes=[],
                has_ground_plane=True,
            )
            y_in_tm, y_in_te, _, _ = _layer_stack_input_admittance_down(
                sub_stack, f_ghz, np.array([kt_sq[0]]), len(sub_stack.dielectric_layers)
            )
            r_sc_tm = (y0_tm_0 - y_in_tm[0]) / (y0_tm_0 + y_in_tm[0])
            r_sc_te = (y0_te_0 - y_in_te[0]) / (y0_te_0 + y_in_te[0])
            # Reciprocity: J_sc / E_inc = 2 * Y0 * vt_up(0)
            j_sc_tm = 2.0 * y0_tm_0 * vt_up_tm[0]
            j_sc_te = 2.0 * y0_te_0 * vt_up_te[0]
            s_top_tm = vt_up_tm
            s_top_te = vt_up_te

        # Short-circuit bare reflected field at top (mode 0)
        e_ref_modes = np.zeros((n_modes, 2, 2), dtype=np.complex128)
        e_trans_modes = np.zeros((n_modes, 2, 2), dtype=np.complex128)
        r_sc_cart = np.array(
            [
                [r_sc_tm * u0_tm[0] ** 2 + r_sc_te * u0_te[0] ** 2, (r_sc_tm - r_sc_te) * u0_tm[0] * u0_tm[1]],
                [(r_sc_tm - r_sc_te) * u0_tm[0] * u0_tm[1], r_sc_tm * u0_tm[1] ** 2 + r_sc_te * u0_te[1] ** 2],
            ],
            dtype=np.complex128,
        )
        e_ref_modes[0] = r_sc_cart @ e_inc_mat

        if ne > 0:
            if is_normal:
                gx_m = cached_gx_m
                gy_m = cached_gy_m
            else:
                fx_m, fy_m = compute_rwg_fourier_matrices(
                    msh.vertices, msh.t_plus, msh.t_minus, msh.v_plus, msh.v_minus,
                    msh.edge_v0, msh.edge_v1, msh.edge_lengths, msh.periodic_shift,
                    msh.triangles, kx, ky, kx0, ky0, px, py,
                )
                gx_m = -fy_m
                gy_m = fx_m

            gx_h = np.conj(gx_m)
            gy_h = np.conj(gy_m)

            # Galerkin admittance matrix Y_sys = (1/A) * sum_m G_h @ Y_tot(m) @ G^T
            y_sys = (
                (gx_h * y_tot[:, 0, 0]) @ gx_m.T
                + (gx_h * y_tot[:, 0, 1]) @ gy_m.T
                + (gy_h * y_tot[:, 1, 0]) @ gx_m.T
                + (gy_h * y_tot[:, 1, 1]) @ gy_m.T
            ) * inv_area

            # Short-circuit current excitation J_sc = [[j_sc_tm * cos_t * u0_tm], [j_sc_te * u0_te]]
            j_sc_mat = np.column_stack([j_sc_tm * cos_t * u0_tm, j_sc_te * u0_te]).astype(np.complex128)
            rhs = np.zeros((ne, 2), dtype=np.complex128)
            rhs[:, 0] = gx_h[:, 0] * j_sc_mat[0, 0] + gy_h[:, 0] * j_sc_mat[1, 0]
            rhs[:, 1] = gx_h[:, 0] * j_sc_mat[0, 1] + gy_h[:, 0] * j_sc_mat[1, 1]

            m_sol = np.linalg.solve(y_sys, rhs)  # (Ne, 2) magnetic current coefficients

            # Aperture tangential electric field spectrum: E_slot_tilde(m) = (1/A) * G^T @ m_sol
            ex_slot = (gx_m.T @ m_sol) * inv_area  # (Nm, 2)
            ey_slot = (gy_m.T @ m_sol) * inv_area  # (Nm, 2)

            # Project E_slot_tilde into TM/TE, propagate up to top & down to bottom
            etm_slot = utm_x[:, None] * ex_slot + utm_y[:, None] * ey_slot
            ete_slot = ute_x[:, None] * ex_slot + ute_y[:, None] * ey_slot

            # Top reflected field = E_sc + s_top * E_slot_tilde
            etm_top = s_top_tm[:, None] * etm_slot
            ete_top = s_top_te[:, None] * ete_slot
            e_ref_modes[:, 0, :] += utm_x[:, None] * etm_top + ute_x[:, None] * ete_top
            e_ref_modes[:, 1, :] += utm_y[:, None] * etm_top + ute_y[:, None] * ete_top

            if not stack.has_ground_plane:
                etm_bot = vt_dn_tm[:, None] * etm_slot
                ete_bot = vt_dn_te[:, None] * ete_slot
                e_trans_modes[:, 0, :] += utm_x[:, None] * etm_bot + ute_x[:, None] * ete_bot
                e_trans_modes[:, 1, :] += utm_y[:, None] * etm_bot + ute_y[:, None] * ete_bot

        # Power-normalized specular Jones matrices
        r_tm_0 = (u0_tm[0] * e_ref_modes[0, 0, :] + u0_tm[1] * e_ref_modes[0, 1, :]) / cos_t
        r_te_0 = u0_te[0] * e_ref_modes[0, 0, :] + u0_te[1] * e_ref_modes[0, 1, :]
        r_xx[fi], r_xy[fi] = r_tm_0[0], r_tm_0[1]
        r_yx[fi], r_yy[fi] = r_te_0[0], r_te_0[1]

        if not stack.has_ground_plane:
            t_tm_0 = (u0_tm[0] * e_trans_modes[0, 0, :] + u0_tm[1] * e_trans_modes[0, 1, :]) / cos_t
            t_te_0 = u0_te[0] * e_trans_modes[0, 0, :] + u0_te[1] * e_trans_modes[0, 1, :]
            t_xx[fi], t_xy[fi] = t_tm_0[0], t_tm_0[1]
            t_yx[fi], t_yy[fi] = t_te_0[0], t_te_0[1]

        # Propagating higher-order Floquet grating lobes
        if n_modes > 1:
            kz_ho = kz0[1:]
            prop_mask = (kz_ho.real > 1e-9) & (np.abs(kz_ho.imag) < 1e-9)
            if np.any(prop_mask):
                p_ho = np.nonzero(prop_mask)[0] + 1
                cos_m = kz0[p_ho].real / k0
                ux_p, uy_p = utm_x[p_ho], utm_y[p_ho]
                vx_p, vy_p = ute_x[p_ho], ute_y[p_ho]

                er_tm = ux_p[:, None] * e_ref_modes[p_ho, 0, :] + uy_p[:, None] * e_ref_modes[p_ho, 1, :]
                er_te = vx_p[:, None] * e_ref_modes[p_ho, 0, :] + vy_p[:, None] * e_ref_modes[p_ho, 1, :]
                p_ref = ((np.abs(er_tm) ** 2) / cos_m[:, None] + (np.abs(er_te) ** 2) * cos_m[:, None]) / cos_t
                pg_rx[fi] = float(np.sum(p_ref[:, 0]))
                pg_ry[fi] = float(np.sum(p_ref[:, 1]))

                if not stack.has_ground_plane:
                    et_tm = ux_p[:, None] * e_trans_modes[p_ho, 0, :] + uy_p[:, None] * e_trans_modes[p_ho, 1, :]
                    et_te = vx_p[:, None] * e_trans_modes[p_ho, 0, :] + vy_p[:, None] * e_trans_modes[p_ho, 1, :]
                    p_tr = ((np.abs(et_tm) ** 2) / cos_m[:, None] + (np.abs(et_te) ** 2) * cos_m[:, None]) / cos_t
                    pg_tx[fi] = float(np.sum(p_tr[:, 0]))
                    pg_ty[fi] = float(np.sum(p_tr[:, 1]))

    elapsed_s = time.perf_counter() - t0
    return ConventionBridge.build_simulation_result(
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
        p_grating_ref_x=pg_rx,
        p_grating_ref_y=pg_ry,
        p_grating_trans_x=pg_tx,
        p_grating_trans_y=pg_ty,
        num_edges=ne,
        num_triangles=nt,
        num_modes=n_modes,
        elapsed_s=elapsed_s,
        convention="exp_plus_jwt",
        meshes=[msh],
    )
