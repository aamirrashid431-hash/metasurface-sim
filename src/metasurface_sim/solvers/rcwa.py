"""Enhanced 2D / Anisotropic Rigorous Coupled-Wave Analysis (RCWA) Solver.

Convention: exp(+j * omega * t)  (100% consistent with RWG EFIE-MoM & NGSolve FEM)
  - Normalized magnetic field: H_tilde = -j * eta0 * H
  - Passive dielectrics: Im(eps_r) <= 0, Im(mu_r) <= 0
  - Overflow-safe Redheffer Star Product S-matrix cascade in free-space reference gap basis
  - Li's inverse Fourier factorization rule for patterned dielectric & volumetric layers
  - Exact zero-thickness sheet-admittance S-matrix for patterned conductive/graphene/resistive planes
  - Full diagonal-anisotropic permittivity tensor (eps_xx, eps_yy, eps_zz) support
  - Returns the identical SimulationResult object as solve_rwg_mom for 1-line cross-validation.
"""

from __future__ import annotations

import math
import time

import numpy as np
import shapely
from shapely.geometry.base import BaseGeometry

from metasurface_sim.constants import ETA0, ghz_to_k0
from metasurface_sim.geometry.cad import DielectricLayerSpec, MetasurfaceStack, PatternedPlane
from metasurface_sim.solvers.multilayer_green import passive_kz
from metasurface_sim.solvers.rwg_mom import SimulationResult, _axial_ratio_db, build_floquet_indices


# =============================================================================
# 2D Geometry Rasterization & Li's Inverse Fourier Factorization Toeplitz Builder
# =============================================================================


def _rasterize_geometry(
    geom: BaseGeometry,
    px: float,
    py: float,
    grid_n: int,
) -> np.ndarray:
    """Rasterize a Shapely geometry over [-Px/2, Px/2] x [-Py/2, Py/2] to a (grid_n, grid_n) float mask.

    Index [iy, ix] corresponds to y[iy], x[ix] (cell centers).
    """
    if geom.is_empty:
        return np.zeros((grid_n, grid_n), dtype=np.float64)

    xs = (np.arange(grid_n) + 0.5) * (px / grid_n) - 0.5 * px
    ys = (np.arange(grid_n) + 0.5) * (py / grid_n) - 0.5 * py
    xx, yy = np.meshgrid(xs, ys)  # shape (grid_n, grid_n)

    # Fast vectorized Shapely 2.x contains_xy
    prepared = shapely.prepare(geom)
    _ = prepared
    mask = shapely.contains_xy(geom, xx, yy)
    return mask.astype(np.float64)


def _toeplitz_2d_direct(
    field_yx: np.ndarray,
    m_idx: np.ndarray,
    n_idx: np.ndarray,
) -> np.ndarray:
    """Build 2D Toeplitz convolution matrix C[i, j] = F(m_i - m_j, n_i - n_j).

    field_yx has shape (Ny, Nx) sampled at cell centers (x_k = (k+0.5)*Px/Nx - Px/2).
    """
    ny, nx = field_yx.shape
    # Fourier coefficients c(dm, dn) = (1/(Nx*Ny)) * sum f(x, y) * exp(+j*(2pi*dm*x/Px + 2pi*dn*y/Py))
    # Note numpy fft2 computes sum f * exp(-j*2pi*(...)); use ifft2 for exp(+j*...)!
    # Shift phases because grid starts at -Px/2 + dx/2 instead of 0.
    f_hat = np.fft.ifft2(field_yx)  # f_hat[dn % ny, dm % nx] has exp(+j*2pi*(dn*iy/ny + dm*ix/nx))

    dm = m_idx[:, None] - m_idx[None, :]
    dn = n_idx[:, None] - n_idx[None, :]

    # Phase correction for x_ix = (ix + 0.5)/Nx - 0.5 => offset = 0.5/Nx - 0.5
    phase_x = np.exp(1j * 2.0 * math.pi * dm * (0.5 / nx - 0.5))
    phase_y = np.exp(1j * 2.0 * math.pi * dn * (0.5 / ny - 0.5))

    return f_hat[dn % ny, dm % nx] * phase_x * phase_y


def _toeplitz_2d_li_x(
    eps_yx: np.ndarray,
    m_idx: np.ndarray,
    n_idx: np.ndarray,
    n_harmonics: int,
) -> np.ndarray:
    """Build Li-factorized E_xx Toeplitz matrix: inverse rule along x, direct rule along y."""
    ny, nx = eps_yx.shape
    m_1d = np.arange(-n_harmonics, n_harmonics + 1, dtype=np.int32)
    nm_1d = m_1d.shape[0]
    dm_1d = m_1d[:, None] - m_1d[None, :]
    phase_x_1d = np.exp(1j * 2.0 * math.pi * dm_1d * (0.5 / nx - 0.5))

    # For each row y, compute 1D Toeplitz of 1/eps(x, y), invert it -> E_x_row(y) of shape (Ny, nm_1d, nm_1d)
    inv_eps_fft = np.fft.ifft(1.0 / eps_yx, axis=1)  # (Ny, Nx)
    ex_rows = np.empty((ny, nm_1d, nm_1d), dtype=np.complex128)
    for iy in range(ny):
        t_inv = inv_eps_fft[iy, dm_1d % nx] * phase_x_1d
        ex_rows[iy] = np.linalg.inv(t_inv)

    # Direct Fourier transform along y
    ex_hat = np.fft.ifft(ex_rows, axis=0)  # (Ny, nm_1d, nm_1d)

    dn = n_idx[:, None] - n_idx[None, :]
    phase_y = np.exp(1j * 2.0 * math.pi * dn * (0.5 / ny - 0.5))
    mi_pos = m_idx + n_harmonics
    return ex_hat[dn % ny, mi_pos[:, None], mi_pos[None, :]] * phase_y


def _toeplitz_2d_li_y(
    eps_yx: np.ndarray,
    m_idx: np.ndarray,
    n_idx: np.ndarray,
    n_harmonics: int,
) -> np.ndarray:
    """Build Li-factorized E_yy Toeplitz matrix: inverse rule along y, direct rule along x."""
    ny, nx = eps_yx.shape
    n_1d = np.arange(-n_harmonics, n_harmonics + 1, dtype=np.int32)
    nn_1d = n_1d.shape[0]
    dn_1d = n_1d[:, None] - n_1d[None, :]
    phase_y_1d = np.exp(1j * 2.0 * math.pi * dn_1d * (0.5 / ny - 0.5))

    inv_eps_fft = np.fft.ifft(1.0 / eps_yx, axis=0)  # (Ny, Nx)
    ey_cols = np.empty((nx, nn_1d, nn_1d), dtype=np.complex128)
    for ix in range(nx):
        t_inv = inv_eps_fft[dn_1d % ny, ix] * phase_y_1d
        ey_cols[ix] = np.linalg.inv(t_inv)

    ey_hat = np.fft.ifft(ey_cols, axis=0)  # (Nx, nn_1d, nn_1d)

    dm = m_idx[:, None] - m_idx[None, :]
    phase_x = np.exp(1j * 2.0 * math.pi * dm * (0.5 / nx - 0.5))
    ni_pos = n_idx + n_harmonics
    return ey_hat[dm % nx, ni_pos[:, None], ni_pos[None, :]] * phase_x


# =============================================================================
# Redheffer Star Product & Layer S-Matrix Builders (Free-Space Gap Reference)
# =============================================================================


def _redheffer_star(
    sa: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    sb: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compose Redheffer S-matrices sa (top) * sb (bottom)."""
    sa11, sa12, sa21, sa22 = sa
    sb11, sb12, sb21, sb22 = sb
    eye = np.eye(sa11.shape[0], dtype=np.complex128)

    # D1 = sa12 @ inv(I - sb11 @ sa22), D2 = sb21 @ inv(I - sa22 @ sb11)
    d1 = np.linalg.solve((eye - sb11 @ sa22).T, sa12.T).T
    d2 = np.linalg.solve((eye - sa22 @ sb11).T, sb21.T).T

    s11 = sa11 + d1 @ sb11 @ sa21
    s12 = d1 @ sb12
    s21 = d2 @ sa21
    s22 = sb22 + d2 @ sa22 @ sb12
    return s11, s12, s21, s22


def _free_space_gap_modes(
    kx_norm: np.ndarray,
    ky_norm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute free-space reference gap mode matrices (W0, V0, kz0_norm).

    W0 = I_{2*Nm}. V0 = Q0 @ Lambda0^{-1} where Lambda0 = j * kz0_norm.
    """
    nm = kx_norm.shape[0]
    kt2 = kx_norm * kx_norm + ky_norm * ky_norm
    kz0 = passive_kz(1.0 + 0.0j, kt2)
    kz0_safe = np.where(np.abs(kz0) < 1e-9, -1e-9j, kz0)

    lam0 = 1j * kz0_safe  # Re(lam0) >= 0, Im(lam0) >= 0
    inv_lam0 = 1.0 / lam0

    # Q0 = [[Kx*Ky, 1 - Kx^2], [Ky^2 - 1, -Kx*Ky]]
    v0 = np.zeros((2 * nm, 2 * nm), dtype=np.complex128)
    idx = np.arange(nm)
    v0[idx, idx] = (kx_norm * ky_norm) * inv_lam0
    v0[idx, nm + idx] = (1.0 - kx_norm * kx_norm) * inv_lam0
    v0[nm + idx, idx] = (ky_norm * ky_norm - 1.0) * inv_lam0
    v0[nm + idx, nm + idx] = -(kx_norm * ky_norm) * inv_lam0

    w0 = np.eye(2 * nm, dtype=np.complex128)
    return w0, v0, kz0


def _layer_smatrix_from_pq(
    p_mat: np.ndarray,
    q_mat: np.ndarray,
    k0_d: float,
    w0: np.ndarray,
    v0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve eigenproblem Omega^2 = P @ Q and build overflow-safe layer Redheffer S-matrix."""
    omega2 = p_mat @ q_mat
    eigvals, w_mat = np.linalg.eig(omega2)
    lam = np.sqrt(eigvals)
    # Enforce passive branch: Re(lam) >= 0; if Re(lam) == 0, Im(lam) >= 0 (matches +j*kz)
    flip = (lam.real < 0.0) | ((lam.real == 0.0) & (lam.imag < 0.0))
    lam = np.where(flip, -lam, lam)
    lam_safe = np.where(np.abs(lam) < 1e-12, 1e-12 + 0.0j, lam)

    # V = Q @ W @ diag(1 / lam)
    v_mat = (q_mat @ w_mat) / lam_safe[None, :]

    # A = W^{-1} W0 + V^{-1} V0, B = W^{-1} W0 - V^{-1} V0
    winv_w0 = np.linalg.solve(w_mat, w0)
    vinv_v0 = np.linalg.solve(v_mat, v0)
    a_mat = winv_w0 + vinv_v0
    b_mat = winv_w0 - vinv_v0

    # Propagator X = diag(exp(-lam * k0 * d)), guaranteed |X| <= 1!
    x_vec = np.exp(-lam * k0_d)
    x_b = x_vec[:, None] * b_mat
    ainv_xb = np.linalg.solve(a_mat, x_b)
    ainv_b = np.linalg.solve(a_mat, b_mat)

    # D = A - X @ B @ A^{-1} @ X @ B
    d_mat = a_mat - x_b @ ainv_xb
    # S11 = D^{-1} @ (X @ B @ A^{-1} @ X @ A - B)
    rhs_11 = x_b @ np.linalg.solve(a_mat, x_vec[:, None] * a_mat) - b_mat
    # S12 = D^{-1} @ X @ (A - B @ A^{-1} @ B)
    rhs_12 = x_vec[:, None] * (a_mat - b_mat @ ainv_b)

    s11 = np.linalg.solve(d_mat, rhs_11)
    s12 = np.linalg.solve(d_mat, rhs_12)
    return s11, s12, s12, s11


def _homogeneous_layer_smatrix(
    eps_xx: complex,
    eps_yy: complex,
    eps_zz: complex,
    mu_r: complex,
    k0_d: float,
    kx_norm: np.ndarray,
    ky_norm: np.ndarray,
    w0: np.ndarray,
    v0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast exact S-matrix for a homogeneous isotropic or diagonal-anisotropic dielectric layer.

    Solves independent 2x2 eigenproblems per Floquet mode (O(Nm) instead of O(Nm^3))!
    """
    nm = kx_norm.shape[0]
    s11 = np.zeros((2 * nm, 2 * nm), dtype=np.complex128)
    s12 = np.zeros((2 * nm, 2 * nm), dtype=np.complex128)

    inv_ez = 1.0 / eps_zz
    inv_mz = 1.0 / mu_r
    for i in range(nm):
        kx = kx_norm[i]
        ky = ky_norm[i]
        p2 = np.array(
            [
                [kx * ky * inv_ez, mu_r - kx * kx * inv_ez],
                [ky * ky * inv_ez - mu_r, -kx * ky * inv_ez],
            ],
            dtype=np.complex128,
        )
        q2 = np.array(
            [
                [kx * ky * inv_mz, eps_yy - kx * kx * inv_mz],
                [ky * ky * inv_mz - eps_xx, -kx * ky * inv_mz],
            ],
            dtype=np.complex128,
        )
        w0_2 = np.eye(2, dtype=np.complex128)
        v0_2 = np.array(
            [
                [v0[i, i], v0[i, nm + i]],
                [v0[nm + i, i], v0[nm + i, nm + i]],
            ],
            dtype=np.complex128,
        )
        r2, t2, _, _ = _layer_smatrix_from_pq(p2, q2, k0_d, w0_2, v0_2)
        idx2 = [i, nm + i]
        s11[np.ix_(idx2, idx2)] = r2
        s12[np.ix_(idx2, idx2)] = t2

    return s11, s12, s12, s11


def _sheet_smatrix(
    sigma_yx: np.ndarray,
    m_idx: np.ndarray,
    n_idx: np.ndarray,
    v0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact zero-thickness patterned conductive/graphene/resistive sheet Redheffer S-matrix.

    From jump condition H_t^+ - H_t^- = -z_hat x J_s in gap basis (W0=I, V0):
      (2*V0 - j*eta0*J_rot @ Sigma) @ e_t = 2*V0 @ (a1 + a2)
      S12 = S21 = (2*V0 - j*eta0*J_rot @ Sigma)^{-1} @ (2*V0)
      S11 = S22 = S12 - I
    """
    nm = m_idx.shape[0]
    sig_toep = _toeplitz_2d_direct(sigma_yx, m_idx, n_idx)  # (Nm, Nm)

    # -j * eta0 * J_rot @ diag(Sigma, Sigma) where J_rot = [[0, I], [-I, 0]]
    lhs = 2.0 * v0.copy()
    rhs = 2.0 * v0
    lhs[:nm, nm:] += -1j * ETA0 * sig_toep
    lhs[nm:, :nm] += +1j * ETA0 * sig_toep

    s12 = np.linalg.solve(lhs, rhs)
    s11 = s12 - np.eye(2 * nm, dtype=np.complex128)
    return s11, s12, s12, s11


def _ground_plane_smatrix(
    z_ground: complex,
    v0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact PEC or finite-impedance ground plane termination S-matrix (zero transmission)."""
    n2 = v0.shape[0]
    nm = n2 // 2
    zero = np.zeros((n2, n2), dtype=np.complex128)
    if abs(z_ground) < 1e-18:
        return -np.eye(n2, dtype=np.complex128), zero, zero, -np.eye(n2, dtype=np.complex128)

    # At z=0^+ looking down into ground impedance Z_g:
    # e_t = Z_g * (z_hat x H_t^+) => H_t^+ = -(1/Z_g) * z_hat x e_t => H_tilde^+ = j*(eta0/Z_g)*J_rot @ e_t
    # Also H_tilde^+ = V0 @ (a1 - b1), e_t = a1 + b1:
    # (V0 + j*(eta0/Z_g)*J_rot) @ b1 = (V0 - j*(eta0/Z_g)*J_rot) @ a1
    yg_norm = 1j * (ETA0 / z_ground)
    j_rot = np.zeros((n2, n2), dtype=np.complex128)
    idx = np.arange(nm)
    j_rot[idx, nm + idx] = 1.0
    j_rot[nm + idx, idx] = -1.0

    r_g = np.linalg.solve(v0 + yg_norm * j_rot, v0 - yg_norm * j_rot)
    return r_g, zero, zero, r_g


def _patterned_dielectric_layer_smatrix(
    layer: DielectricLayerSpec,
    freq_ghz: float,
    px: float,
    py: float,
    grid_n: int,
    m_idx: np.ndarray,
    n_idx: np.ndarray,
    n_harmonics: int,
    kx_norm: np.ndarray,
    ky_norm: np.ndarray,
    k0_d: float,
    w0: np.ndarray,
    v0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 2D RCWA S-matrix for a patterned dielectric layer using Li's inverse factorization."""
    nm = m_idx.shape[0]
    eps_bg_x, eps_bg_y, eps_bg_z = layer.material.eps_tensor(freq_ghz)
    eps_x_grid = np.full((grid_n, grid_n), eps_bg_x, dtype=np.complex128)
    eps_y_grid = np.full((grid_n, grid_n), eps_bg_y, dtype=np.complex128)
    eps_z_grid = np.full((grid_n, grid_n), eps_bg_z, dtype=np.complex128)

    for inc in layer.inclusions:
        mask = _rasterize_geometry(inc.geometry, px, py, grid_n)
        ex_i, ey_i, ez_i = inc.material.eps_tensor(freq_ghz)
        eps_x_grid = np.where(mask > 0.5, ex_i, eps_x_grid)
        eps_y_grid = np.where(mask > 0.5, ey_i, eps_y_grid)
        eps_z_grid = np.where(mask > 0.5, ez_i, eps_z_grid)

    # Li's inverse factorization rule for E_xx, E_yy and direct convolution for E_zz
    e_xx = _toeplitz_2d_li_x(eps_x_grid, m_idx, n_idx, n_harmonics)
    e_yy = _toeplitz_2d_li_y(eps_y_grid, m_idx, n_idx, n_harmonics)
    e_zz = _toeplitz_2d_direct(eps_z_grid, m_idx, n_idx)
    e_zz_inv = np.linalg.inv(e_zz)

    mu_r = layer.material.mu_r(freq_ghz)
    kx_d = np.diag(kx_norm)
    ky_d = np.diag(ky_norm)
    eye = np.eye(nm, dtype=np.complex128)

    p_mat = np.block(
        [
            [kx_d @ e_zz_inv @ ky_d, mu_r * eye - kx_d @ e_zz_inv @ kx_d],
            [ky_d @ e_zz_inv @ ky_d - mu_r * eye, -ky_d @ e_zz_inv @ kx_d],
        ]
    )
    inv_m = 1.0 / mu_r
    q_mat = np.block(
        [
            [inv_m * (kx_d @ ky_d), e_yy - inv_m * (kx_d @ kx_d)],
            [inv_m * (ky_d @ ky_d) - e_xx, -inv_m * (kx_d @ ky_d)],
        ]
    )
    return _layer_smatrix_from_pq(p_mat, q_mat, k0_d, w0, v0)


# =============================================================================
# Main Public RCWA Solver Function
# =============================================================================


def solve_rcwa(
    stack: MetasurfaceStack,
    freqs_ghz: np.ndarray | list[float],
    *,
    theta_deg: float = 0.0,
    phi_deg: float = 0.0,
    n_harmonics: int = 5,
    grid_n: int = 192,
    pec_sigma_s: float = 2e4,
) -> SimulationResult:
    """Solve a multilayer periodic metasurface using Enhanced 2D / Anisotropic RCWA.

    Parameters
    ----------
    stack : MetasurfaceStack
        Complete unit-cell geometry, isotropic/anisotropic/patterned dielectric layers,
        and patterned metallic/graphene/resistive planes.
    freqs_ghz : array-like of float
        Frequency sweep in GHz.
    theta_deg, phi_deg : float
        Incidence polar and azimuthal angles in degrees.
    n_harmonics : int
        Fourier truncation order M; uses (2*M + 1)^2 2D Floquet harmonics.
    grid_n : int
        2D rasterization grid resolution per axis (grid_n x grid_n) for Toeplitz matrices.
    pec_sigma_s : float
        Effective sheet conductivity (S) used to approximate ideal PEC sheets in the
        sheet-admittance RCWA formulation.
    """
    t_start = time.perf_counter()
    freqs = np.asarray(freqs_ghz, dtype=np.float64)
    n_freqs = freqs.shape[0]
    if n_freqs == 0:
        raise ValueError("freqs_ghz must contain at least one frequency.")
    if not (0.0 <= theta_deg < 89.0):
        raise ValueError(f"theta_deg must be in [0, 89), got {theta_deg}.")

    px = stack.period_x_m
    py = stack.period_y_m
    theta = math.radians(theta_deg)
    phi = math.radians(phi_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    cos_p = math.cos(phi)
    sin_p = math.sin(phi)

    m_idx, n_idx = build_floquet_indices(n_harmonics)
    nm = m_idx.shape[0]
    n2 = 2 * nm
    gx = (2.0 * math.pi / px) * m_idx
    gy = (2.0 * math.pi / py) * n_idx

    # Pre-rasterize all PatternedPlanes once across the frequency sweep
    planes_by_iface: dict[int, list[tuple[PatternedPlane, np.ndarray]]] = {}
    for plane in stack.planes:
        iface = stack.resolved_interface_idx(plane)
        mask = _rasterize_geometry(plane.geometry, px, py, grid_n)
        planes_by_iface.setdefault(iface, []).append((plane, mask))

    # Output arrays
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

    u0_tm = np.array([cos_p, sin_p], dtype=np.float64)
    u0_te = np.array([-sin_p, cos_p], dtype=np.float64)
    e_inc_mat = np.column_stack([cos_t * u0_tm, u0_te]).astype(np.complex128)  # (2, 2)

    n_layers = len(stack.dielectric_layers)

    # Warn once if RCWA is applied to high-contrast patterned metallic sheets (slow Gibbs convergence on thin metal/slots)
    f_mid = float(freqs[len(freqs) // 2])
    for entries in planes_by_iface.values():
        for plane, mask in entries:
            fill = float(np.mean(mask))
            if 0.01 < fill < 0.99:
                zs_mid = plane.conductor.surface_impedance(f_mid, thickness_m=plane.thickness_m)
                if abs(zs_mid) < 1e-12 or (ETA0 / max(abs(zs_mid), 1e-18)) > 500.0:
                    import warnings

                    rec = "solve_aperture_mfie" if fill > 0.6 else "solve_rwg_mom"
                    warnings.warn(
                        f"RCWA on high-contrast patterned metallic sheet '{plane.label}' "
                        f"(fill={fill:.1%}, |ETA0/Zs|>>1) converges slowly under truncated Fourier harmonics; "
                        f"prefer `{rec}` for accurate metallic patches/slots.",
                        UserWarning,
                        stacklevel=2,
                    )
                    break

    for fi in range(n_freqs):
        f_ghz = float(freqs[fi])
        k0 = ghz_to_k0(f_ghz)
        kx0 = k0 * sin_t * cos_p
        ky0 = k0 * sin_t * sin_p
        kx_norm = (kx0 + gx) / k0
        ky_norm = (ky0 + gy) / k0

        w0, v0, kz0_norm = _free_space_gap_modes(kx_norm, ky_norm)

        # Initialize identity global S-matrix (cascading from TOP interface N down to interface 0)
        eye = np.eye(n2, dtype=np.complex128)
        zero = np.zeros((n2, n2), dtype=np.complex128)
        s_glob = (zero.copy(), eye.copy(), eye.copy(), zero.copy())

        def _apply_interface_sheets(iface_idx: int) -> None:
            nonlocal s_glob
            entries = planes_by_iface.get(iface_idx)
            if not entries:
                return
            sigma_grid = np.zeros((grid_n, grid_n), dtype=np.complex128)
            for plane, mask in entries:
                zs = plane.conductor.surface_impedance(f_ghz, thickness_m=plane.thickness_m)
                sig_val = complex(pec_sigma_s, 0.0) if abs(zs) < 1e-12 else (1.0 / zs)
                sigma_grid += mask * sig_val
            s_sheet = _sheet_smatrix(sigma_grid, m_idx, n_idx, v0)
            s_glob = _redheffer_star(s_glob, s_sheet)

        # Top interface (interface N)
        _apply_interface_sheets(n_layers)

        # Cascade dielectric layers from top (N-1) down to bottom (0)
        for l_idx in range(n_layers - 1, -1, -1):
            layer = stack.dielectric_layers[l_idx]
            k0_d = k0 * layer.thickness_m
            if layer.inclusions:
                s_lay = _patterned_dielectric_layer_smatrix(
                    layer,
                    f_ghz,
                    px,
                    py,
                    grid_n,
                    m_idx,
                    n_idx,
                    n_harmonics,
                    kx_norm,
                    ky_norm,
                    k0_d,
                    w0,
                    v0,
                )
            else:
                ex, ey, ez = layer.material.eps_tensor(f_ghz)
                mu_r = layer.material.mu_r(f_ghz)
                s_lay = _homogeneous_layer_smatrix(
                    ex, ey, ez, mu_r, k0_d, kx_norm, ky_norm, w0, v0
                )
            s_glob = _redheffer_star(s_glob, s_lay)
            _apply_interface_sheets(l_idx)

        # Bottom termination: PEC/lossy ground plane or lower free space
        if stack.has_ground_plane:
            z_g = stack.ground_conductor.surface_impedance(
                f_ghz, thickness_m=stack.ground_thickness_m
            )
            s_g = _ground_plane_smatrix(z_g, v0)
            s_glob = _redheffer_star(s_glob, s_g)

        s11, _, s21, _ = s_glob

        # Excite specular mode 0 with both incident polarizations simultaneously: a_inc shape (2*Nm, 2)
        a_inc = np.zeros((n2, 2), dtype=np.complex128)
        a_inc[0, :] = e_inc_mat[0, :]
        a_inc[nm, :] = e_inc_mat[1, :]

        b_ref = s11 @ a_inc  # (2*Nm, 2): [:nm] = Ex, [nm:] = Ey
        b_tr = s21 @ a_inc if not stack.has_ground_plane else np.zeros_like(b_ref)

        # Specular (mode 0) power-normalized Jones matrix in (TM, TE) basis
        r_tm_0 = (u0_tm[0] * b_ref[0, :] + u0_tm[1] * b_ref[nm, :]) / cos_t
        r_te_0 = u0_te[0] * b_ref[0, :] + u0_te[1] * b_ref[nm, :]
        r_xx[fi], r_xy[fi] = r_tm_0[0], r_tm_0[1]
        r_yx[fi], r_yy[fi] = r_te_0[0], r_te_0[1]

        if not stack.has_ground_plane:
            t_tm_0 = (u0_tm[0] * b_tr[0, :] + u0_tm[1] * b_tr[nm, :]) / cos_t
            t_te_0 = u0_te[0] * b_tr[0, :] + u0_te[1] * b_tr[nm, :]
            t_xx[fi], t_xy[fi] = t_tm_0[0], t_tm_0[1]
            t_yx[fi], t_yy[fi] = t_te_0[0], t_te_0[1]

        # Propagating higher-order Floquet grating-lobe powers (m >= 1)
        if nm > 1:
            kz_ho = kz0_norm[1:]
            prop_mask = (kz_ho.real > 1e-9) & (np.abs(kz_ho.imag) < 1e-9)
            if np.any(prop_mask):
                p_ho = np.nonzero(prop_mask)[0] + 1
                kx_p = kx_norm[p_ho]
                ky_p = ky_norm[p_ho]
                kt_p = np.hypot(kx_p, ky_p)
                cos_m = kz0_norm[p_ho].real

                nz = kt_p > 1e-12
                utm_x = np.where(nz, kx_p / np.where(nz, kt_p, 1.0), 1.0)
                utm_y = np.where(nz, ky_p / np.where(nz, kt_p, 1.0), 0.0)
                ute_x = -utm_y
                ute_y = utm_x

                er_x = b_ref[p_ho, :]
                er_y = b_ref[nm + p_ho, :]
                er_tm = utm_x[:, None] * er_x + utm_y[:, None] * er_y
                er_te = ute_x[:, None] * er_x + ute_y[:, None] * er_y
                p_ref_ho = (
                    (np.abs(er_tm) ** 2) / cos_m[:, None]
                    + (np.abs(er_te) ** 2) * cos_m[:, None]
                ) / cos_t
                p_grating_ref_x[fi] = float(np.sum(p_ref_ho[:, 0]))
                p_grating_ref_y[fi] = float(np.sum(p_ref_ho[:, 1]))

                if not stack.has_ground_plane:
                    et_x = b_tr[p_ho, :]
                    et_y = b_tr[nm + p_ho, :]
                    et_tm = utm_x[:, None] * et_x + utm_y[:, None] * et_y
                    et_te = ute_x[:, None] * et_x + ute_y[:, None] * et_y
                    p_tr_ho = (
                        (np.abs(et_tm) ** 2) / cos_m[:, None]
                        + (np.abs(et_te) ** 2) * cos_m[:, None]
                    ) / cos_t
                    p_grating_trans_x[fi] = float(np.sum(p_tr_ho[:, 0]))
                    p_grating_trans_y[fi] = float(np.sum(p_tr_ho[:, 1]))

    # Derived observables (identical formulas to solve_rwg_mom)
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
    # Lorentz reflection reciprocity: R_xy == R_yx (note: forward T_xy != T_yx is physically allowed in chiral AT!)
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
        num_edges=0,
        num_triangles=0,
        num_modes=nm,
        elapsed_s=time.perf_counter() - t_start,
    )
