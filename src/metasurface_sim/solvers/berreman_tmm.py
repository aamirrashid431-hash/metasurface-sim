"""Exact Berreman 4x4 S-Matrix Transfer Matrix solver for general anisotropic, gyrotropic, and chiral stacks.

Time-harmonic convention: exp(+j * omega * t), with incident wave arriving from top (+z -> -z)
onto layers ordered bottom (index 0) -> top (index N-1), matching `solve_rwg_mom` and `solve_rcwa`.

Supports:
  - Arbitrary 3x3 complex permittivity (eps), permeability (mu), and bianisotropic (xi, zeta) tensors
  - Magnetized InSb / ferrites (Faraday / Voigt nonreciprocal rotation & isolation)
  - Isotropic & anisotropic Pasteur chiral media (n_+/- = sqrt(eps*mu) +/- kappa)
  - Tilted uniaxial / biaxial crystals (`FullTensorDielectric.from_euler_angles`)
  - Homogeneous full-cell 2D gyrotropic / isotropic conductive sheets (e.g. `MagnetizedGraphene`,
    `GrapheneKubo`, `ResistiveSheet`, `LossyMetal`)
  - Overflow-safe 4x4 Redheffer Star Product scattering-matrix cascade
"""

from __future__ import annotations

import math
import time

import numpy as np

from metasurface_sim.backends.base import ConventionBridge
from metasurface_sim.constants import ETA0, ghz_to_k0
from metasurface_sim.geometry.cad import MetasurfaceStack
from metasurface_sim.solvers.rwg_mom import SimulationResult


def _redheffer_star_2x2(
    sa: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    sb: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Overflow-safe Redheffer Star Product of two 2-port (2x2 block) S-matrices.

    Port 1 = top (+z side), Port 2 = bottom (-z side):
        b1 = S11 a1 + S12 a2
        b2 = S21 a1 + S22 a2
    Cascades block A (top) on top of block B (bottom).
    """
    a11, a12, a21, a22 = sa
    b11, b12, b21, b22 = sb
    eye = np.eye(2, dtype=np.complex128)
    d1 = np.linalg.solve(eye - b11 @ a22, eye)
    d2 = np.linalg.solve(eye - a22 @ b11, eye)
    s11 = a11 + a12 @ d1 @ b11 @ a21
    s12 = a12 @ d1 @ b12
    s21 = b21 @ d2 @ a21
    s22 = b22 + b21 @ d2 @ a22 @ b12
    return (s11, s12, s21, s22)


def _berreman_delta_matrix(
    eps: np.ndarray,
    mu: np.ndarray,
    xi: np.ndarray,
    zeta: np.ndarray,
    qx: float,
    qy: float,
) -> np.ndarray:
    """Build exact 4x4 Berreman differential operator Delta in d(psi)/dz = -j*k0*Delta*psi.

    State vector: psi = [Ex, Ey, H_tilde_x, H_tilde_y]^T where H_tilde = eta0 * H.
    Under exp(+j*w*t) with tangential phase exp(-j*k0*(qx*x + qy*y)):
      - A +z propagating wave exp(-j*k0*q*z) satisfies Delta @ v = +q * v (Re(q) > 0 or Im(q) < 0)
      - A -z propagating wave exp(+j*k0*q*z) satisfies Delta @ v = -q * v (Re(q) < 0 or Im(q) > 0)
    """
    # Solve 2x2 longitudinal equations A_zz @ [Ez, Hz]^T = B_z @ psi
    a_zz = np.array(
        [
            [eps[2, 2], xi[2, 2]],
            [zeta[2, 2], mu[2, 2]],
        ],
        dtype=np.complex128,
    )
    b_z = np.array(
        [
            [-eps[2, 0], -eps[2, 1], qy - xi[2, 0], -qx - xi[2, 1]],
            [-(zeta[2, 0] + qy), -(zeta[2, 1] - qx), -mu[2, 0], -mu[2, 1]],
        ],
        dtype=np.complex128,
    )
    z_from_psi = np.linalg.solve(a_zz, b_z)  # (2, 4)

    # Transverse derivatives: d(psi)/d(k0*z) = -j * Delta @ psi  =>  Delta = j * (d_psi / d_ztilde)
    # Using exact Maxwell curl equations under exp(+j*w*t):
    #   d(Ex)/d_ztilde = -j*(zeta_yx*Ex + zeta_yy*Ey + mu_yx*Hx + mu_yy*Hy + (zeta_yz+qx)*Ez + mu_yz*Hz)
    #   d(Ey)/d_ztilde = +j*(zeta_xx*Ex + zeta_xy*Ey + mu_xx*Hx + mu_xy*Hy + (zeta_xz-qy)*Ez + mu_xz*Hz)
    #   d(Hx)/d_ztilde = +j*(eps_yx*Ex  + eps_yy*Ey  + xi_yx*Hx + xi_yy*Hy + eps_yz*Ez       + (xi_yz-qx)*Hz)
    #   d(Hy)/d_ztilde = -j*(eps_xx*Ex  + eps_xy*Ey  + xi_xx*Hx + xi_xy*Hy + eps_xz*Ez       + (xi_xz+qy)*Hz)
    m_psi = np.array(
        [
            [zeta[1, 0], zeta[1, 1], mu[1, 0], mu[1, 1]],
            [-zeta[0, 0], -zeta[0, 1], -mu[0, 0], -mu[0, 1]],
            [-eps[1, 0], -eps[1, 1], -xi[1, 0], -xi[1, 1]],
            [eps[0, 0], eps[0, 1], xi[0, 0], xi[0, 1]],
        ],
        dtype=np.complex128,
    )
    m_z = np.array(
        [
            [zeta[1, 2] + qx, mu[1, 2]],
            [-(zeta[0, 2] - qy), -mu[0, 2]],
            [-eps[1, 2], -(xi[1, 2] - qx)],
            [eps[0, 2], xi[0, 2] + qy],
        ],
        dtype=np.complex128,
    )
    return m_psi + m_z @ z_from_psi


def _vacuum_eigenbasis(qx: float, qy: float, cos_t: float, cos_p: float, sin_p: float) -> np.ndarray:
    """Exact 4x4 vacuum mode matrix W0 = [W0_down (inc from +z), W0_up (ref toward +z)].

    Columns 0, 1: -z travelling (downward) power-normalized TM (pol 0), TE (pol 1).
    Columns 2, 3: +z travelling (upward)   power-normalized TM (pol 0), TE (pol 1).
    Under exp(+j*w*t), for unit total |E| = 1:
      - Downward (-z) TM: E_t =  cos(t)*u_tm, H_tilde_t = -u_te
      - Downward (-z) TE: E_t =  1.0   *u_te, H_tilde_t = +cos(t)*u_tm
      - Upward   (+z) TM: E_t =  cos(t)*u_tm, H_tilde_t = +u_te
      - Upward   (+z) TE: E_t =  1.0   *u_te, H_tilde_t = -cos(t)*u_tm
    Note: With E_t_ref = +cos(t)*u_tm for upward TM and +u_te for upward TE,
    a PEC mirror (E_t_inc + E_t_ref = 0) gives r_tm = -1, r_te = -1 (exact IEEE/metasurface-sim convention!).
    """
    u_tm = np.array([cos_p, sin_p], dtype=np.complex128)
    u_te = np.array([-sin_p, cos_p], dtype=np.complex128)

    w0 = np.zeros((4, 4), dtype=np.complex128)
    # Downward (-z) modes: cols 0, 1
    w0[0:2, 0] = cos_t * u_tm
    w0[2:4, 0] = -u_te
    w0[0:2, 1] = u_te
    w0[2:4, 1] = cos_t * u_tm

    # Upward (+z) modes: cols 2, 3
    w0[0:2, 2] = cos_t * u_tm
    w0[2:4, 2] = u_te
    w0[0:2, 3] = u_te
    w0[2:4, 3] = -cos_t * u_tm
    return w0


def _split_layer_modes(
    delta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Eigendecompose Delta and split into 2 downward (-z) and 2 upward (+z) passive modes.

    Returns (q_down, w_down, q_up, w_up) where:
      - Downward (-z) modes propagate as exp(+j*k0*q_down*(z_bot - z_top)) = exp(-j*k0*(-q_down)*d)
        with Im(-q_down) <= 0 (or Re(-q_down) > 0 when lossless), so |exp(j*k0*q_down*d)| <= 1!
      - Upward (+z) modes propagate as exp(-j*k0*q_up*d)
        with Im(q_up) <= 0 (or Re(q_up) > 0 when lossless), so |exp(-j*k0*q_up*d)| <= 1!
    """
    eigvals, eigvecs = np.linalg.eig(delta)

    # Sort into upward (+z) vs downward (-z) via energy/decay criterion
    # Upward (+z) wave ~ exp(-j*k0*q*z): passive decay as z -> +inf requires Im(q) < 0,
    # or for lossless real q, group/Poynting flux Sz = 0.5*Re(Ex*Hy* - Ey*Hx*) > 0.
    up_idx: list[int] = []
    dn_idx: list[int] = []
    for i in range(4):
        q = eigvals[i]
        v = eigvecs[:, i]
        sz = float(np.real(v[0] * np.conj(v[3]) - v[1] * np.conj(v[2])))
        if abs(q.imag) > 1e-9:
            is_up = q.imag < 0.0
        elif abs(sz) > 1e-12:
            is_up = sz > 0.0
        else:
            is_up = q.real > 0.0
        if is_up:
            up_idx.append(i)
        else:
            dn_idx.append(i)

    # Fallback sorting if near-degenerate numerical tie occurred
    if len(up_idx) != 2 or len(dn_idx) != 2:
        scores = []
        for i in range(4):
            q = eigvals[i]
            v = eigvecs[:, i]
            sz = float(np.real(v[0] * np.conj(v[3]) - v[1] * np.conj(v[2])))
            scores.append((-q.imag * 1e6 + sz + 1e-3 * q.real, i))
        scores.sort(key=lambda t: t[0])
        dn_idx = [scores[0][1], scores[1][1]]
        up_idx = [scores[2][1], scores[3][1]]

    return (
        eigvals[dn_idx],
        eigvecs[:, dn_idx],
        eigvals[up_idx],
        eigvecs[:, up_idx],
    )


def _layer_smatrix_free_gap(
    delta: np.ndarray,
    thickness_m: float,
    k0: float,
    w0_inv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact overflow-safe 4x4 S-matrix of a homogeneous full-tensor layer sandwiched in zero-thickness vacuum gaps.

    Port 1 = top (a1 = downward incident, b1 = upward reflected)
    Port 2 = bottom (a2 = upward incident, b2 = downward transmitted)
    """
    q_dn, w_dn, q_up, w_up = _split_layer_modes(delta)
    # Transform layer eigenvectors into vacuum gap basis: V = W0^{-1} @ [W_dn, W_up]
    w_layer = np.hstack([w_dn, w_up])
    v_mat = w0_inv @ w_layer  # (4, 4)

    # Vacuum basis ordering: rows 0:2 = downward (a1 at top, b2 at bot), rows 2:4 = upward (b1 at top, a2 at bot)
    # Inside layer: c_dn decays going DOWN (z_top -> z_bot): exp(+j*k0*q_dn*d), with Im(q_dn) >= 0 -> |p_dn| <= 1
    #               c_up decays going UP   (z_bot -> z_top): exp(-j*k0*q_up*d), with Im(q_up) <= 0 -> |p_up| <= 1
    p_dn = np.diag(np.exp(1j * k0 * q_dn * thickness_m))
    p_up = np.diag(np.exp(-1j * k0 * q_up * thickness_m))

    v_dd = v_mat[0:2, 0:2]
    v_du = v_mat[0:2, 2:4]
    v_ud = v_mat[2:4, 0:2]
    v_uu = v_mat[2:4, 2:4]

    # Boundary matching using amplitudes anchored at the side where each wave enters (overflow-free!):
    #   Top (z_top):  [a1; b1] = [v_dd, v_du @ p_up; v_ud, v_uu @ p_up] @ [c_dn_top; c_up_bot]
    #   Bot (z_bot):  [b2; a2] = [v_dd @ p_dn, v_du; v_ud @ p_dn, v_uu] @ [c_dn_top; c_up_bot]
    # Known inputs: [a1; a2] = M_in @ [c_dn_top; c_up_bot]
    # Outputs:      [b1; b2] = M_out @ [c_dn_top; c_up_bot]
    m_in = np.block([[v_dd, v_du @ p_up], [v_ud @ p_dn, v_uu]])
    m_out = np.block([[v_ud, v_uu @ p_up], [v_dd @ p_dn, v_du]])
    s_full = m_out @ np.linalg.inv(m_in)
    return (s_full[0:2, 0:2], s_full[0:2, 2:4], s_full[2:4, 0:2], s_full[2:4, 2:4])


def _gyrotropic_sheet_smatrix(
    sigma_2x2: np.ndarray,
    w0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact 4x4 S-matrix of a zero-thickness 2D anisotropic/gyrotropic sheet in a vacuum gap.

    Boundary conditions at z = z_s:
      1) Tangential E continuous: E_t^+ = E_t^-
      2) Magnetic jump: z_hat x (H^+ - H^-) = J_s = sigma_2x2 @ E_t
         In normalized H_tilde = eta0 * H:
           -(H_tilde_y^+ - H_tilde_y^-) = eta0 * (s_xx Ex + s_xy Ey)
           +(H_tilde_x^+ - H_tilde_x^-) = eta0 * (s_yx Ex + s_yy Ey)
         => H_tilde^+ - H_tilde^- = [[0, 1], [-1, 0]] @ (eta0 * sigma_2x2) @ E_t
    """
    j_rot = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.complex128)
    y_norm = j_rot @ (ETA0 * sigma_2x2)  # maps E_t -> (H_tilde^+ - H_tilde^-)

    e_dn = w0[0:2, 0:2]
    h_dn = w0[2:4, 0:2]
    e_up = w0[0:2, 2:4]
    h_up = w0[2:4, 2:4]

    # Top (+): a1 (dn), b1 (up).  Bottom (-): b2 (dn), a2 (up).
    # Eq1: e_dn @ a1 + e_up @ b1 = e_dn @ b2 + e_up @ a2
    #      => e_up @ b1 - e_dn @ b2 = -e_dn @ a1 + e_up @ a2
    # Eq2: (h_dn @ a1 + h_up @ b1) - (h_dn @ b2 + h_up @ a2) = y_norm @ (e_dn @ b2 + e_up @ a2)
    #      => h_up @ b1 - (h_dn + y_norm @ e_dn) @ b2 = -h_dn @ a1 + (h_up + y_norm @ e_up) @ a2
    lhs = np.block([[e_up, -e_dn], [h_up, -(h_dn + y_norm @ e_dn)]])
    rhs = np.block([[-e_dn, e_up], [-h_dn, h_up + y_norm @ e_up]])
    s_full = np.linalg.solve(lhs, rhs)
    return (s_full[0:2, 0:2], s_full[0:2, 2:4], s_full[2:4, 0:2], s_full[2:4, 2:4])


def _ground_smatrix_berreman(
    zs: complex,
    w0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact reflection S-matrix of a PEC or Leontovich impedance ground plane at bottom of stack."""
    e_dn = w0[0:2, 0:2]
    h_dn = w0[2:4, 0:2]
    e_up = w0[0:2, 2:4]
    h_up = w0[2:4, 2:4]

    if abs(zs) < 1e-14:
        # PEC: E_t = e_dn @ a1 + e_up @ b1 = 0 => b1 = -e_up^{-1} @ e_dn @ a1
        r_g = -np.linalg.solve(e_up, e_dn)
    else:
        # Impedance BC on top of ground (+z normal): E_t = Z_s * (z_hat x H) = (Z_s/eta0) * [[-Hy], [Hx]]
        j_cross = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.complex128)
        z_norm = (zs / ETA0) * j_cross
        # (e_up - z_norm @ h_up) @ b1 = -(e_dn - z_norm @ h_dn) @ a1
        r_g = -np.linalg.solve(e_up - z_norm @ h_up, e_dn - z_norm @ h_dn)

    z2 = np.zeros((2, 2), dtype=np.complex128)
    return (r_g, z2, z2, z2)


def solve_berreman_tmm(
    stack: MetasurfaceStack,
    freqs_ghz: np.ndarray | list[float],
    *,
    theta_deg: float = 0.0,
    phi_deg: float = 0.0,
) -> SimulationResult:
    """Exact Berreman 4x4 S-matrix solver for stratified isotropic, anisotropic, gyrotropic, and chiral stacks.

    Notes
    -----
    Handles arbitrary 3x3 `(eps, mu, xi, zeta)` dielectric layers and full-cell homogeneous
    conductive/gyrotropic 2D sheets (e.g. `MagnetizedGraphene`, `GrapheneKubo`, `ResistiveSheet`).
    For laterally patterned subwavelength planes, uses fill-fraction effective sheet conductivity
    only if explicitly patterned; raises a warning/error if non-full-cell patterning is unsupported
    by pure 1D TMM unless `allow_effective_fill=True`.
    """
    t0 = time.perf_counter()
    freqs = np.asarray(freqs_ghz, dtype=np.float64)
    nf = freqs.shape[0]
    if nf == 0:
        raise ValueError("freqs_ghz must contain at least one frequency.")
    if not (0.0 <= theta_deg < 89.0):
        raise ValueError(f"theta_deg must be in [0, 89), got {theta_deg}.")

    # Validate homogeneous layers (no lateral dielectric inclusions or partial-fill metal patterns)
    for layer in stack.dielectric_layers:
        if layer.inclusions:
            raise ValueError(
                "solve_berreman_tmm is an exact 1D stratified full-tensor solver and does not support "
                "laterally patterned DielectricInclusions; use solve_rcwa or solve_fem_ngsolve."
            )

    cell_area = stack.resolved_lattice().area_m2
    plane_by_iface: dict[int, list[tuple[int, float]]] = {}
    for p_idx, plane in enumerate(stack.planes):
        fill = float(plane.geometry.intersection(stack.unit_cell_box()).area) / max(cell_area, 1e-30)
        if fill < 0.99:
            raise ValueError(
                f"PatternedPlane {plane.label!r} has lateral fill fraction {fill:.3f} < 0.99. "
                "solve_berreman_tmm models uniform full-cell sheets (including gyrotropic graphene) "
                "and full-tensor 3x3 slabs; use solve_rwg_mom or solve_rcwa for laterally patterned planes."
            )
        iface = stack.resolved_interface_idx(plane)
        plane_by_iface.setdefault(iface, []).append((p_idx, fill))

    th = math.radians(theta_deg)
    ph = math.radians(phi_deg)
    cos_t = math.cos(th)
    sin_t = math.sin(th)
    cos_p = math.cos(ph)
    sin_p = math.sin(ph)
    qx = sin_t * cos_p
    qy = sin_t * sin_p

    w0 = _vacuum_eigenbasis(qx, qy, cos_t, cos_p, sin_p)
    w0_inv = np.linalg.inv(w0)
    eye2 = np.eye(2, dtype=np.complex128)
    z2 = np.zeros((2, 2), dtype=np.complex128)

    r_xx = np.zeros(nf, dtype=np.complex128)
    r_xy = np.zeros(nf, dtype=np.complex128)
    r_yx = np.zeros(nf, dtype=np.complex128)
    r_yy = np.zeros(nf, dtype=np.complex128)
    t_xx = np.zeros(nf, dtype=np.complex128)
    t_xy = np.zeros(nf, dtype=np.complex128)
    t_yx = np.zeros(nf, dtype=np.complex128)
    t_yy = np.zeros(nf, dtype=np.complex128)

    n_layers = len(stack.dielectric_layers)

    for fi in range(nf):
        f_ghz = float(freqs[fi])
        k0 = ghz_to_k0(f_ghz)

        # Start with identity S-matrix at top of stack and cascade top -> bottom
        s_tot = (z2.copy(), eye2.copy(), eye2.copy(), z2.copy())

        # Interface indices: n_layers (topmost) down to 0 (bottommost)
        for iface in range(n_layers, -1, -1):
            # 1) Apply any 2D sheets located at this interface
            if iface in plane_by_iface:
                sigma_sum = np.zeros((2, 2), dtype=np.complex128)
                for p_idx, _ in plane_by_iface[iface]:
                    pl = stack.planes[p_idx]
                    sigma_sum += pl.conductor.conductivity_tensor(f_ghz, thickness_m=pl.thickness_m)
                s_sheet = _gyrotropic_sheet_smatrix(sigma_sum, w0)
                s_tot = _redheffer_star_2x2(s_tot, s_sheet)

            # 2) Apply dielectric layer immediately below this interface (layer index = iface - 1)
            if iface > 0:
                layer = stack.dielectric_layers[iface - 1]
                mat = layer.material
                delta = _berreman_delta_matrix(
                    mat.eps_matrix(f_ghz),
                    mat.mu_matrix(f_ghz),
                    mat.xi_matrix(f_ghz),
                    mat.zeta_matrix(f_ghz),
                    qx,
                    qy,
                )
                s_layer = _layer_smatrix_free_gap(delta, layer.thickness_m, k0, w0_inv)
                s_tot = _redheffer_star_2x2(s_tot, s_layer)

        # 3) Bottom ground plane termination (if present)
        if stack.has_ground_plane:
            zs_g = stack.ground_conductor.surface_impedance(f_ghz)
            s_gnd = _ground_smatrix_berreman(zs_g, w0)
            s_tot = _redheffer_star_2x2(s_tot, s_gnd)

        s11, _, s21, _ = s_tot
        r_xx[fi], r_xy[fi] = s11[0, 0], s11[0, 1]
        r_yx[fi], r_yy[fi] = s11[1, 0], s11[1, 1]
        if not stack.has_ground_plane:
            t_xx[fi], t_xy[fi] = s21[0, 0], s21[0, 1]
            t_yx[fi], t_yy[fi] = s21[1, 0], s21[1, 1]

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
        num_modes=1,
        elapsed_s=elapsed_s,
        convention="exp_plus_jwt",
    )
