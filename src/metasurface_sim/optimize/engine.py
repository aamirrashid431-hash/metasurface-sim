"""Inverse Design Studio: Parametric Shape Optimization & Exact-Adjoint Freeform 2D Topology Optimization.

Provides two production optimization workflows:
  1. `optimize_parametric_shape`: Optimize geometric/material parameters of any CAD builder
     `builder(x) -> MetasurfaceStack` using ANY registered `SolverBackend` (`rwg_mom`, `rcwa`,
     `berreman_tmm`, `fmmax_rcwa`, etc.) with `L-BFGS-B` / `Powell` / `differential_evolution`.
  2. `optimize_freeform_topology`: Exact-adjoint freeform 2D density topology optimization on
     arbitrary multilayer dielectric stacks using the singularity-free Lippmann-Schwinger sheet
     integral equation `(I + D_sigma * G) J = D_sigma * E_bare` with O(1) reverse-mode adjoint
     gradients, periodic conic filtering, D4/mirror symmetry, beta-continuation binarization,
     automatic CAD polygon extraction, and erosion/nominal/dilation fabrication robustness audit.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import numpy as np
from scipy.optimize import differential_evolution, minimize
from shapely.geometry.base import BaseGeometry

from metasurface_sim.backends import BACKEND_REGISTRY
from metasurface_sim.backends.base import ComputeDevice
from metasurface_sim.constants import ghz_to_k0
from metasurface_sim.geometry.cad import MetasurfaceStack, PatternedPlane
from metasurface_sim.materials import ConductorMaterial, ResistiveSheet
from metasurface_sim.optimize.filters import (
    SymmetryMode,
    apply_periodic_filter,
    apply_periodic_filter_vjp,
    binarization_metric,
    conic_filter_kernel,
    density_to_shapely_geometry,
    enforce_symmetry,
    enforce_symmetry_vjp,
    erosion_dilation_triplet,
    heaviside_projection,
    heaviside_projection_grad,
)
from metasurface_sim.optimize.objectives import ObjectiveFn
from metasurface_sim.solvers.multilayer_green import compute_multilayer_greens
from metasurface_sim.solvers.rwg_mom import SimulationResult


# =============================================================================
# 1. Parametric Shape Optimization (Works with Any SolverBackend)
# =============================================================================


@dataclass
class ShapeOptimizationResult:
    """Result container for parametric metasurface shape/material optimization."""

    best_params: np.ndarray
    best_loss: float
    best_stack: MetasurfaceStack
    best_sim: SimulationResult
    loss_history: list[float]
    n_evals: int
    elapsed_s: float
    method: str
    solver: str


def optimize_parametric_shape(
    stack_builder: Callable[[np.ndarray], MetasurfaceStack],
    bounds: list[tuple[float, float]],
    freqs_ghz: np.ndarray | list[float],
    objective: ObjectiveFn,
    *,
    x0: np.ndarray | list[float] | None = None,
    solver: str = "rwg_mom",
    method: Literal["l-bfgs-b", "powell", "differential_evolution"] = "powell",
    theta_deg: float = 0.0,
    phi_deg: float = 0.0,
    maxiter: int = 25,
    device: ComputeDevice = "auto",
    solver_kwargs: dict[str, Any] | None = None,
) -> ShapeOptimizationResult:
    """Optimize continuous geometric/material parameters using any registered SolverBackend."""
    t0 = time.perf_counter()
    backend = BACKEND_REGISTRY.get(solver)
    kw = dict(solver_kwargs or {})
    freqs = np.asarray(freqs_ghz, dtype=np.float64)

    history: list[float] = []
    best_loss = float("inf")
    best_x: np.ndarray | None = None
    best_stack: MetasurfaceStack | None = None
    best_sim: SimulationResult | None = None

    def _eval(x_vec: np.ndarray) -> float:
        nonlocal best_loss, best_x, best_stack, best_sim
        xc = np.clip(np.asarray(x_vec, dtype=np.float64), [b[0] for b in bounds], [b[1] for b in bounds])
        stk = stack_builder(xc)
        res = backend.solve(stk, freqs, theta_deg=theta_deg, phi_deg=phi_deg, device=device, **kw)
        val = float(objective(res))
        history.append(val)
        if val < best_loss:
            best_loss = val
            best_x = xc.copy()
            best_stack = stk
            best_sim = res
        return val

    if x0 is None:
        x_init = np.array([0.5 * (lo + hi) for lo, hi in bounds], dtype=np.float64)
    else:
        x_init = np.asarray(x0, dtype=np.float64)

    m_key = method.lower()
    if m_key == "differential_evolution":
        differential_evolution(_eval, bounds=bounds, maxiter=maxiter, popsize=6, polish=False, seed=42)
    elif m_key == "l-bfgs-b":
        minimize(_eval, x_init, method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter, "eps": 1e-3})
    else:
        minimize(_eval, x_init, method="Powell", bounds=bounds, options={"maxiter": maxiter})

    assert best_x is not None and best_stack is not None and best_sim is not None
    return ShapeOptimizationResult(
        best_params=best_x,
        best_loss=best_loss,
        best_stack=best_stack,
        best_sim=best_sim,
        loss_history=history,
        n_evals=len(history),
        elapsed_s=time.perf_counter() - t0,
        method=method,
        solver=solver,
    )


# =============================================================================
# 2. Exact-Adjoint Freeform 2D Sheet Topology Optimization (CPU + GPU Ready)
# =============================================================================


@dataclass
class _SpectralSheetKernel:
    """Precomputed frequency-dependent multilayer Green's operator on an (nx, ny) unit-cell grid."""

    nx: int
    ny: int
    freqs_ghz: np.ndarray
    g_mats: list[np.ndarray]  # Each (2*N, 2*N) spatial Green's matrix mapping J -> E_scat
    e_bare_x: list[np.ndarray]  # Each (2*N,) bare tangential E for x-pol incidence
    r_bare_x: list[complex]
    t_bare_x: list[complex]
    z_top_0: list[complex]  # Specular mode radiation factor to top
    z_bot_0: list[complex]  # Specular mode radiation factor to bottom
    sigma_max: list[complex]
    has_ground: bool


def _build_spectral_sheet_kernel(
    base_stack: MetasurfaceStack,
    freqs_ghz: np.ndarray,
    nx: int,
    ny: int,
    conductor: ConductorMaterial,
    thickness_m: float,
    interface_idx: int,
) -> _SpectralSheetKernel:
    """Precompute exact multilayer Green's matrix G on an (nx, ny) periodic pixel grid."""
    px, py = base_stack.period_x_m, base_stack.period_y_m
    n_pix = nx * ny

    # Build 2D DFT unitary matrix U (N_pix x N_pix) mapping spatial grid -> FFT modes
    ix = np.arange(nx)
    iy = np.arange(ny)
    mx = np.fft.fftfreq(nx) * nx
    my = np.fft.fftfreq(ny) * ny
    gx_1d = (2.0 * math.pi / px) * mx
    gy_1d = (2.0 * math.pi / py) * my
    gx_2d, gy_2d = np.meshgrid(gx_1d, gy_1d, indexing="ij")
    gx_flat = gx_2d.ravel()
    gy_flat = gy_2d.ravel()

    # Exact discrete Fourier basis matrix F[m, p] = exp(+j*(kx_m*x_p + ky_m*y_p)) / sqrt(N)
    # Using unitary 2D DFT matrices: F_1d_x @ ... -> explicit Kronecker product (N <= 400 is instant!)
    fx_1d = np.exp(+1j * 2.0 * math.pi * np.outer(mx, ix) / nx) / math.sqrt(nx)
    fy_1d = np.exp(+1j * 2.0 * math.pi * np.outer(my, iy) / ny) / math.sqrt(ny)
    u_dft = np.kron(fx_1d, fy_1d)  # Unitary: U @ U^H = I
    u_idft = u_dft.conj().T

    g_mats: list[np.ndarray] = []
    e_bare_x: list[np.ndarray] = []
    r_bare_x: list[complex] = []
    t_bare_x: list[complex] = []
    z_top_0: list[complex] = []
    z_bot_0: list[complex] = []
    sigma_max: list[complex] = []

    for f_ghz in freqs_ghz:
        spec = compute_multilayer_greens(base_stack, float(f_ghz), gx_flat, gy_flat, [interface_idx])
        z_d = spec.z_dyadic[0, 0]  # (N_pix, 2, 2)
        # Spatial Green's blocks: G_ab = U^H @ diag(z_d[:, a, b]) @ U
        g_xx = (u_idft * z_d[:, 0, 0][None, :]) @ u_dft
        g_xy = (u_idft * z_d[:, 0, 1][None, :]) @ u_dft
        g_yx = (u_idft * z_d[:, 1, 0][None, :]) @ u_dft
        g_yy = (u_idft * z_d[:, 1, 1][None, :]) @ u_dft
        g_full = np.block([[g_xx, g_xy], [g_yx, g_yy]])
        g_mats.append(g_full)

        # Normal x-polarized incident bare field at interface_idx
        eb = spec.e_bare_interfaces[0] @ np.array([1.0 + 0.0j, 0.0 + 0.0j])
        e_vec = np.zeros(2 * n_pix, dtype=np.complex128)
        e_vec[:n_pix] = eb[0]
        e_vec[n_pix:] = eb[1]
        e_bare_x.append(e_vec)

        r_bare_x.append(complex(spec.r_bare[0, 0]))
        t_bare_x.append(complex(spec.t_bare[0, 0]))
        # Mode 0 (index 0) radiation impedance to top and bottom free space:
        # E_ref_0 = E_bare_ref - z_to_top[0] * mean(J) = r_bare - (z_to_top[0] / N_pix) * sum(J)
        z_top_0.append(complex(spec.z_to_top[0][0, 0, 0]))
        z_bot_0.append(0.0j if base_stack.has_ground_plane else complex(spec.z_to_bot[0][0, 0, 0]))
        sigma_max.append(conductor.surface_conductivity(float(f_ghz), thickness_m=thickness_m))

    return _SpectralSheetKernel(
        nx=nx,
        ny=ny,
        freqs_ghz=freqs_ghz,
        g_mats=g_mats,
        e_bare_x=e_bare_x,
        r_bare_x=r_bare_x,
        t_bare_x=t_bare_x,
        z_top_0=z_top_0,
        z_bot_0=z_bot_0,
        sigma_max=sigma_max,
        has_ground=base_stack.has_ground_plane,
    )


def evaluate_adjoint_sheet_loss_and_grad(
    rho_bar: np.ndarray,
    kernel: _SpectralSheetKernel,
    *,
    objective_mode: Literal["absorption", "reflection_phase"] = "absorption",
    target_reflection: complex | np.ndarray = 0.0 + 0.0j,
    sigma_min: float = 0.0,
) -> tuple[float, np.ndarray, dict[str, np.ndarray]]:
    """Evaluate exact spectral-sheet forward response AND exact O(1) reverse-mode adjoint gradient dL/d(rho_bar).

    Governing Lippmann-Schwinger equation (singularity-free even when sigma=0):
        (I + D_sigma * G) J = D_sigma * E_bare,    E = E_bare - G * J
    Adjoint equation:
        (I + D_sigma * G)^T * lam = (dL / dJ)^T
        dL / d(rho_bar_k) = +2 * Re[ (sigma_max - sigma_min) * (lam_x_k * E_x_k + lam_y_k * E_y_k) ]
    """
    n_pix = kernel.nx * kernel.ny
    rho_flat = rho_bar.ravel()
    nf = kernel.freqs_ghz.shape[0]

    r_arr = np.zeros(nf, dtype=np.complex128)
    t_arr = np.zeros(nf, dtype=np.complex128)
    a_arr = np.zeros(nf, dtype=np.float64)
    grad_flat = np.zeros(n_pix, dtype=np.float64)
    loss_total = 0.0

    eye2n = np.eye(2 * n_pix, dtype=np.complex128)
    inv_n = 1.0 / float(n_pix)
    w_f = 1.0 / float(nf)

    for fi in range(nf):
        s_max = kernel.sigma_max[fi]
        ds = s_max - sigma_min
        sigma_pix = sigma_min + ds * rho_flat
        sigma_2n = np.concatenate([sigma_pix, sigma_pix])

        g_mat = kernel.g_mats[fi]
        e_bare = kernel.e_bare_x[fi]

        # Forward solve: M @ J = D_sigma @ E_bare
        m_mat = eye2n + sigma_2n[:, None] * g_mat
        rhs = sigma_2n * e_bare
        j_sol = np.linalg.solve(m_mat, rhs)
        e_tot = e_bare - g_mat @ j_sol

        # Specular reflection & transmission (mode 0)
        jx_sum = np.sum(j_sol[:n_pix])
        r0 = kernel.r_bare_x[fi] - (kernel.z_top_0[fi] * inv_n) * jx_sum
        t0 = 0.0j if kernel.has_ground else (kernel.t_bare_x[fi] - (kernel.z_bot_0[fi] * inv_n) * jx_sum)
        r_arr[fi] = r0
        t_arr[fi] = t0
        a0 = 1.0 - float(abs(r0) ** 2 + abs(t0) ** 2)
        a_arr[fi] = a0

        # Exact Wirtinger derivative dL_fi / dJ (vector of length 2*n_pix)
        # Note: for real L(r0, t0), dL = 2*Re[(dL/dr0)*dr0 + (dL/dt0)*dt0]
        dl_dj = np.zeros(2 * n_pix, dtype=np.complex128)
        if objective_mode == "absorption":
            # Minimize L_fi = |r0|^2 + |t0|^2 = 1 - A_specular
            loss_total += w_f * (abs(r0) ** 2 + abs(t0) ** 2)
            # d(|r0|^2)/dr0 = conj(r0), dr0/dJx_k = -z_top_0 / N
            dl_dj[:n_pix] = w_f * (
                np.conj(r0) * (-kernel.z_top_0[fi] * inv_n)
                + (0.0j if kernel.has_ground else np.conj(t0) * (-kernel.z_bot_0[fi] * inv_n))
            )
        else:
            tgt = target_reflection[fi] if isinstance(target_reflection, np.ndarray) else complex(target_reflection)
            diff = r0 - tgt
            loss_total += w_f * float(abs(diff) ** 2)
            dl_dj[:n_pix] = w_f * np.conj(diff) * (-kernel.z_top_0[fi] * inv_n)

        # Single adjoint transpose solve: M^T @ lam = dl_dj
        lam = np.linalg.solve(m_mat.T, dl_dj)
        # Exact pixel gradient: dL/drho_k = +2*Re[ds * (lam_x*E_x + lam_y*E_y)]
        grad_flat += 2.0 * np.real(
            ds * (lam[:n_pix] * e_tot[:n_pix] + lam[n_pix:] * e_tot[n_pix:])
        )

    return float(loss_total), grad_flat.reshape(kernel.nx, kernel.ny), {
        "r_xx": r_arr,
        "t_xx": t_arr,
        "a_spec": a_arr,
    }


@dataclass
class FabricationRobustnessReport:
    """Performance audit across eroded (-etch), nominal, and dilated (+etch) manufacturing tolerances."""

    delta_eta: float
    loss_eroded: float
    loss_nominal: float
    loss_dilated: float
    mean_absorption_eroded: float
    mean_absorption_nominal: float
    mean_absorption_dilated: float


@dataclass
class TopologyOptimizationResult:
    """Complete result of exact-adjoint freeform 2D metasurface topology optimization."""

    rho_raw: np.ndarray
    rho_filtered: np.ndarray
    rho_binary: np.ndarray
    binarization: float
    geometry: BaseGeometry
    optimized_stack: MetasurfaceStack
    freqs_ghz: np.ndarray
    r_xx: np.ndarray
    t_xx: np.ndarray
    a_spec: np.ndarray
    loss_history: list[float]
    robustness: FabricationRobustnessReport
    elapsed_s: float


def optimize_freeform_topology(
    base_stack: MetasurfaceStack,
    freqs_ghz: np.ndarray | list[float],
    *,
    conductor: ConductorMaterial | None = None,
    thickness_m: float = 1e-6,
    interface_idx: int | None = None,
    grid_n: int = 14,
    filter_radius_px: float = 2.0,
    symmetry: SymmetryMode = "c4",
    objective_mode: Literal["absorption", "reflection_phase"] = "absorption",
    target_reflection: complex | np.ndarray = 0.0 + 0.0j,
    beta_schedule: tuple[float, ...] = (2.0, 4.0, 8.0, 16.0),
    maxiter_per_beta: int = 20,
    init_rho: np.ndarray | None = None,
    delta_eta_robust: float = 0.12,
) -> TopologyOptimizationResult:
    """Run exact-adjoint freeform 2D topology optimization with beta-continuation & CAD export.

    Automatically enforces minimum feature size (`filter_radius_px`), point-group symmetry
    (`c4`, `mirror_xy`, etc.), binary projection, CAD contour extraction (`density_to_shapely_geometry`),
    and an eroded/nominal/dilated fabrication-tolerance robustness audit.
    """
    t0 = time.perf_counter()
    freqs = np.asarray(freqs_ghz, dtype=np.float64)
    cond = conductor if conductor is not None else ResistiveSheet(name="OptSheet", r_sheet_ohm_sq=100.0)
    iface = len(base_stack.dielectric_layers) if interface_idx is None else interface_idx

    kernel_em = _build_spectral_sheet_kernel(
        base_stack, freqs, grid_n, grid_n, cond, thickness_m, iface
    )
    f_kernel = conic_filter_kernel(grid_n, grid_n, filter_radius_px)

    if init_rho is None:
        # Smooth centered ring-like seed breaking uniform-density saddle point cleanly
        xs = np.linspace(-1.0, 1.0, grid_n)
        xx, yy = np.meshgrid(xs, xs, indexing="ij")
        r = np.hypot(xx, yy)
        rho = np.clip(0.5 + 0.3 * np.cos(math.pi * r), 0.05, 0.95)
    else:
        rho = np.asarray(init_rho, dtype=np.float64).copy()

    rho = enforce_symmetry(rho, symmetry)
    loss_history: list[float] = []

    for beta in beta_schedule:

        def _val_and_grad(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
            r_mat = x_flat.reshape(grid_n, grid_n)
            r_sym = enforce_symmetry(r_mat, symmetry)
            r_filt = apply_periodic_filter(r_sym, f_kernel)
            r_bar = heaviside_projection(r_filt, beta=beta, eta=0.5)

            loss, grad_bar, _ = evaluate_adjoint_sheet_loss_and_grad(
                r_bar,
                kernel_em,
                objective_mode=objective_mode,
                target_reflection=target_reflection,
            )
            loss_history.append(loss)

            # Exact reverse-mode chain rule through Heaviside -> Filter -> Symmetry
            grad_filt = grad_bar * heaviside_projection_grad(r_filt, beta=beta, eta=0.5)
            grad_sym = apply_periodic_filter_vjp(grad_filt, f_kernel)
            grad_raw = enforce_symmetry_vjp(grad_sym, symmetry)
            return loss, grad_raw.ravel()

        res_opt = minimize(
            _val_and_grad,
            rho.ravel(),
            method="L-BFGS-B",
            jac=True,
            bounds=[(0.0, 1.0)] * (grid_n * grid_n),
            options={"maxiter": maxiter_per_beta},
        )
        rho = res_opt.x.reshape(grid_n, grid_n)

    # Final filtered, projected, and hard-binarized fields
    beta_final = beta_schedule[-1]
    rho_sym = enforce_symmetry(rho, symmetry)
    rho_filt = apply_periodic_filter(rho_sym, f_kernel)
    rho_proj = heaviside_projection(rho_filt, beta=beta_final, eta=0.5)
    rho_bin = (rho_proj >= 0.5).astype(np.float64)

    _, _, final_obs = evaluate_adjoint_sheet_loss_and_grad(
        rho_bin,
        kernel_em,
        objective_mode=objective_mode,
        target_reflection=target_reflection,
    )

    # Fabrication robustness audit: eroded (-etch), nominal, dilated (+etch)
    eroded, nominal, dilated = erosion_dilation_triplet(rho_filt, beta=beta_final, delta_eta=delta_eta_robust)
    l_er, _, o_er = evaluate_adjoint_sheet_loss_and_grad(
        (eroded >= 0.5).astype(float), kernel_em, objective_mode=objective_mode, target_reflection=target_reflection
    )
    l_nom, _, o_nom = evaluate_adjoint_sheet_loss_and_grad(
        (nominal >= 0.5).astype(float), kernel_em, objective_mode=objective_mode, target_reflection=target_reflection
    )
    l_dil, _, o_dil = evaluate_adjoint_sheet_loss_and_grad(
        (dilated >= 0.5).astype(float), kernel_em, objective_mode=objective_mode, target_reflection=target_reflection
    )
    robustness = FabricationRobustnessReport(
        delta_eta=delta_eta_robust,
        loss_eroded=l_er,
        loss_nominal=l_nom,
        loss_dilated=l_dil,
        mean_absorption_eroded=float(np.mean(o_er["a_spec"])),
        mean_absorption_nominal=float(np.mean(o_nom["a_spec"])),
        mean_absorption_dilated=float(np.mean(o_dil["a_spec"])),
    )

    # Extract conformal CAD polygon & build ready-to-simulate MetasurfaceStack
    geom = density_to_shapely_geometry(rho_filt, base_stack.period_x_m, base_stack.period_y_m, threshold=0.5)
    opt_stack = MetasurfaceStack(
        name=f"{base_stack.name}_topo_opt",
        period_x_m=base_stack.period_x_m,
        period_y_m=base_stack.period_y_m,
        dielectric_layers=list(base_stack.dielectric_layers),
        planes=[
            PatternedPlane(
                geometry=geom,
                conductor=cond,
                thickness_m=thickness_m,
                interface_idx=iface,
                label="topo_optimized_plane",
            )
        ],
        has_ground_plane=base_stack.has_ground_plane,
        ground_conductor=base_stack.ground_conductor,
        lattice=base_stack.lattice,
        description="Freeform adjoint topology-optimized metasurface unit cell",
    )

    return TopologyOptimizationResult(
        rho_raw=rho_sym,
        rho_filtered=rho_filt,
        rho_binary=rho_bin,
        binarization=binarization_metric(rho_proj),
        geometry=geom,
        optimized_stack=opt_stack,
        freqs_ghz=freqs,
        r_xx=final_obs["r_xx"],
        t_xx=final_obs["t_xx"],
        a_spec=final_obs["a_spec"],
        loss_history=loss_history,
        robustness=robustness,
        elapsed_s=time.perf_counter() - t0,
    )
