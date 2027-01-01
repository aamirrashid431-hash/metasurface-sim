"""Physical post-processing & analysis suite for metasurface-sim.

Implements (strictly under exp(+j * omega * t)):
  - Nicholson-Ross-Weir (NRW) / Smith effective parameter retrieval (n, z, eps_eff, mu_eff)
    for transmissive slabs + normalized input impedance z_in for grounded absorbers
  - Rozanov causal thickness bound & efficiency (for both co-pol and true total reflection)
  - Exact power-loss breakdown (conductive/graphene sheet loss, lumped SMD resistor loss,
    and dielectric/ground loss) directly from solved RWG surface currents
  - 2D surface current density J_s(x, y) & near-field E_t(x, y) reconstruction
  - Multi-branch series-RLC equivalent circuit extraction via nonlinear least squares
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.optimize import least_squares

from metasurface_sim.constants import C0, ETA0, Y0, ghz_to_k0, ghz_to_omega
from metasurface_sim.geometry.cad import MetasurfaceStack
from metasurface_sim.solvers.multilayer_green import compute_multilayer_greens
from metasurface_sim.solvers.rwg_mom import (
    SimulationResult,
    build_floquet_indices,
    build_lumped_port_vectors,
    build_rwg_gram_matrix,
    compute_rwg_fourier_matrices,
)


# =============================================================================
# 1. NRW / Smith Effective Medium Parameter Retrieval
# =============================================================================


@dataclass
class EffectiveParameters:
    """Retrieved effective electromagnetic parameters (exp(+j*omega*t), passive Im(n) <= 0)."""

    freqs_ghz: np.ndarray
    thickness_m: float
    is_grounded: bool
    z_in: np.ndarray                     # Normalized input impedance (1+R)/(1-R)
    z_eff: np.ndarray                    # Retrieved effective wave impedance z_eff / eta0
    n_eff: np.ndarray                    # Retrieved complex refractive index (Im <= 0)
    eps_eff: np.ndarray                  # Retrieved effective permittivity n / z
    mu_eff: np.ndarray                   # Retrieved effective permeability n * z


def retrieve_effective_parameters(
    result: SimulationResult,
    thickness_m: float,
    *,
    pol: Literal["x", "y"] = "x",
    branch_offset: int = 0,
) -> EffectiveParameters:
    """Retrieve effective (z_eff, n_eff, eps_eff, mu_eff) via NRW/Smith S-parameter inversion.

    For ungrounded transmissive slabs (max |T| > 1e-6), uses full Smith (2005) inversion
    with passive branch selection (Re(z) >= 0, Im(n) <= 0) and continuous phase unwrapping.
    For grounded reflective metasurfaces (T == 0), returns exact normalized input impedance
    z_in = (1 + R) / (1 - R) and sets n_eff/eps_eff/mu_eff to NaN (since 1-port R alone
    cannot uniquely separate eps_eff and mu_eff).
    """
    if thickness_m <= 0.0:
        raise ValueError("thickness_m must be strictly positive for parameter retrieval.")

    freqs = result.freqs_ghz
    r = result.r_xx if pol == "x" else result.r_yy
    t = result.t_xx if pol == "x" else result.t_yy
    k0 = np.array([ghz_to_k0(float(f)) for f in freqs], dtype=np.float64)

    # Normalized input impedance for both grounded and ungrounded cases
    denom_z = np.where(np.abs(1.0 - r) > 1e-12, 1.0 - r, 1e-12 + 0.0j)
    z_in = (1.0 + r) / denom_z

    is_grounded = float(np.max(np.abs(t))) < 1e-6
    if is_grounded:
        nans = np.full(freqs.shape, np.nan + 1j * np.nan, dtype=np.complex128)
        return EffectiveParameters(
            freqs_ghz=freqs,
            thickness_m=thickness_m,
            is_grounded=True,
            z_in=z_in,
            z_eff=z_in.copy(),
            n_eff=nans,
            eps_eff=nans.copy(),
            mu_eff=nans.copy(),
        )

    # Full Smith (2005) NRW inversion under exp(+j*w*t): T_prop = exp(-j * n * k0 * d)
    num = (1.0 + r) ** 2 - t * t
    den = (1.0 - r) ** 2 - t * t
    den_safe = np.where(np.abs(den) > 1e-15, den, 1e-15 + 0.0j)
    z_raw = np.sqrt(num / den_safe)

    z_eff = np.empty_like(z_raw)
    x_prop = np.empty_like(z_raw)
    for i in range(freqs.shape[0]):
        zi = z_raw[i]
        # Candidate sign 1: Re(z) >= 0
        if zi.real < -1e-7:
            zi = -zi
        elif abs(zi.real) <= 1e-7:
            # Purely reactive impedance: choose sign so |exp(-j*n*k0*d)| <= 1
            r01_p = (zi - 1.0) / (zi + 1.0) if abs(zi + 1.0) > 1e-12 else 1.0
            xp = t[i] / (1.0 - r[i] * r01_p) if abs(1.0 - r[i] * r01_p) > 1e-12 else 2.0
            if abs(xp) > 1.0 + 1e-6:
                zi = -zi
        z_eff[i] = zi
        r01 = (zi - 1.0) / (zi + 1.0) if abs(zi + 1.0) > 1e-12 else 0.0
        denom_x = 1.0 - r[i] * r01
        x_prop[i] = t[i] / denom_x if abs(denom_x) > 1e-15 else 1e-15 + 0.0j

    # exp(-j * (n' + j n'') * k0 * d) = exp(+n'' * k0 * d) * exp(-j * n' * k0 * d)
    # => n'' = ln(|X|) / (k0 * d) <= 0,  n' = unwrap(-angle(X)) / (k0 * d)
    mag_x = np.maximum(np.abs(x_prop), 1e-30)
    n_imag = np.log(mag_x) / (k0 * thickness_m)
    # Enforce tiny numerical guard for lossless media (|X| = 1 + 1e-15)
    n_imag = np.minimum(0.0, n_imag)

    # Unwrap phase phi = -angle(X) >= 0 for positive-index slabs at first frequency
    raw_phi = -np.angle(x_prop)
    # Shift initial point into [0, 2*pi) + 2*pi*branch_offset
    if raw_phi[0] < 0.0:
        raw_phi = raw_phi + 2.0 * math.pi
    unwrapped_phi = np.unwrap(raw_phi) + 2.0 * math.pi * branch_offset
    n_real = unwrapped_phi / (k0 * thickness_m)

    n_eff = n_real + 1j * n_imag
    eps_eff = n_eff / np.where(np.abs(z_eff) > 1e-15, z_eff, 1e-15 + 0.0j)
    mu_eff = n_eff * z_eff

    return EffectiveParameters(
        freqs_ghz=freqs,
        thickness_m=thickness_m,
        is_grounded=False,
        z_in=z_in,
        z_eff=z_eff,
        n_eff=n_eff,
        eps_eff=eps_eff,
        mu_eff=mu_eff,
    )


# =============================================================================
# 2. Rozanov Causal Thickness Bound
# =============================================================================


@dataclass
class RozanovReport:
    """Rozanov (IEEE TAP 2000) causal minimum thickness bound for grounded absorbers."""

    actual_thickness_m: float
    d_min_true_m: float          # Bound computed from true total reflection sqrt(|R_co|^2 + |R_cr|^2)
    d_min_co_m: float            # Bound computed from co-pol reflection |R_co| only
    efficiency_true: float       # d_min_true / d_actual (must be <= 1.0 for passive non-magnetic absorber)
    efficiency_co: float         # d_min_co / d_actual (can spuriously exceed 1.0 if cross-pol omitted!)
    violates_rozanov_true: bool
    violates_rozanov_co: bool
    mu_static: float
    f_min_ghz: float
    f_max_ghz: float

    def to_dict(self) -> dict[str, float | bool]:
        return {
            "actual_thickness_mm": round(self.actual_thickness_m * 1e3, 4),
            "d_min_true_mm": round(self.d_min_true_m * 1e3, 4),
            "d_min_co_mm": round(self.d_min_co_m * 1e3, 4),
            "efficiency_true": round(self.efficiency_true, 4),
            "efficiency_co": round(self.efficiency_co, 4),
            "violates_rozanov_true": self.violates_rozanov_true,
            "violates_rozanov_co": self.violates_rozanov_co,
            "mu_static": self.mu_static,
            "f_min_ghz": self.f_min_ghz,
            "f_max_ghz": self.f_max_ghz,
        }


def compute_rozanov_bound(
    result: SimulationResult,
    actual_thickness_m: float,
    *,
    pol: Literal["x", "y"] = "x",
    mu_static: float = 1.0,
) -> RozanovReport:
    """Evaluate the Rozanov integral bound d_min = (1 / (2*pi^2*mu_s)) * int |ln|R(lam)|| dlam."""
    if actual_thickness_m <= 0.0:
        raise ValueError("actual_thickness_m must be strictly positive.")
    if result.freqs_ghz.shape[0] < 2:
        raise ValueError("Need at least 2 frequency points to integrate Rozanov bound.")

    freqs_hz = result.freqs_ghz * 1e9
    r_co = result.r_xx if pol == "x" else result.r_yy
    r_cr = result.r_yx if pol == "x" else result.r_xy
    p_gr = result.p_grating_ref_x if pol == "x" else result.p_grating_ref_y

    mag_co = np.clip(np.abs(r_co), 1e-6, 1.0)
    # Total reflected power includes specular co-pol, specular cross-pol, and higher-order Floquet grating lobes
    mag_tot = np.clip(np.sqrt(np.abs(r_co) ** 2 + np.abs(r_cr) ** 2 + np.maximum(0.0, p_gr)), 1e-6, 1.0)

    # Integrate in wavelength: lam = c0 / f (reverse order so lam increases monotonically)
    lam = C0 / freqs_hz
    order = np.argsort(lam)
    lam_s = lam[order]
    integrand_true = -np.log(mag_tot[order])
    integrand_co = -np.log(mag_co[order])

    pref = 1.0 / (2.0 * math.pi * math.pi * mu_static)
    d_min_true = float(pref * np.trapezoid(integrand_true, lam_s))
    d_min_co = float(pref * np.trapezoid(integrand_co, lam_s))

    eff_true = d_min_true / actual_thickness_m
    eff_co = d_min_co / actual_thickness_m

    return RozanovReport(
        actual_thickness_m=actual_thickness_m,
        d_min_true_m=d_min_true,
        d_min_co_m=d_min_co,
        efficiency_true=eff_true,
        efficiency_co=eff_co,
        violates_rozanov_true=(eff_true > 1.005),
        violates_rozanov_co=(eff_co > 1.005),
        mu_static=mu_static,
        f_min_ghz=float(np.min(result.freqs_ghz)),
        f_max_ghz=float(np.max(result.freqs_ghz)),
    )


# =============================================================================
# 3. Exact Power-Loss Breakdown (Sheets vs. Lumped Loads vs. Dielectric/Ground)
# =============================================================================


@dataclass
class PowerLossBreakdown:
    """Decomposed fractional power absorption channels (all normalized to incident power = 1)."""

    freqs_ghz: np.ndarray
    pol: Literal["x", "y"]
    a_total: np.ndarray
    sheet_losses: dict[str, np.ndarray]        # Per PatternedPlane ohmic/graphene/resistive loss
    lumped_losses: dict[str, np.ndarray]       # Per LumpedPortSpec dissipated power
    a_sheets_sum: np.ndarray
    a_lumped_sum: np.ndarray
    a_dielectric_and_ground: np.ndarray        # Residual loss in dielectric layers & ground plane


def compute_power_loss_breakdown(
    stack: MetasurfaceStack,
    result: SimulationResult,
    *,
    pol: Literal["x", "y"] = "x",
) -> PowerLossBreakdown:
    """Compute exact per-component power dissipation from an RWG-MoM result (requires store_currents=True)."""
    if result.j_coeffs is None or not result.meshes:
        raise ValueError(
            "Power-loss breakdown requires solve_rwg_mom(..., store_currents=True) so RWG currents are retained."
        )

    pol_idx = 0 if pol == "x" else 1
    freqs = result.freqs_ghz
    nf = freqs.shape[0]
    a_total = (result.a_true_x if pol == "x" else result.a_true_y).copy()

    px = stack.period_x_m
    py = stack.period_y_m
    area_cell = px * py
    theta = math.radians(result.theta_deg)
    phi = math.radians(result.phi_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    cos_p = math.cos(phi)
    sin_p = math.sin(phi)
    is_normal = abs(result.theta_deg) < 1e-12

    sheet_losses: dict[str, np.ndarray] = {}
    lumped_losses: dict[str, np.ndarray] = {}
    a_sheets_sum = np.zeros(nf, dtype=np.float64)
    a_lumped_sum = np.zeros(nf, dtype=np.float64)

    # Compute edge offsets matching solve_rwg_mom
    offsets: list[int] = []
    acc = 0
    for msh in result.meshes:
        offsets.append(acc)
        acc += msh.num_edges

    # Cache normal-incidence Gram matrices & lumped vectors
    gram_cache = [
        build_rwg_gram_matrix(msh, 0.0, 0.0, px, py) if (is_normal and msh.num_edges > 0) else None
        for msh in result.meshes
    ]
    lumped_vecs_all = [build_lumped_port_vectors(msh) for msh in result.meshes]

    for p_idx, (plane, msh) in enumerate(zip(stack.planes, result.meshes)):
        p_label = f"{plane.label}_{p_idx}" if plane.label in sheet_losses else plane.label
        sheet_losses[p_label] = np.zeros(nf, dtype=np.float64)
        for binding_idx, binding in enumerate(msh.lumped_bindings):
            l_label = f"{binding.port.label}"
            if l_label in lumped_losses:
                l_label = f"{binding.port.label}_{p_idx}_{binding_idx}"
            lumped_losses[l_label] = np.zeros(nf, dtype=np.float64)

    norm_fac = ETA0 / (area_cell * cos_t)

    for fi in range(nf):
        f_ghz = float(freqs[fi])
        k0 = ghz_to_k0(f_ghz)
        kx0 = k0 * sin_t * cos_p
        ky0 = k0 * sin_t * sin_p

        sheet_keys = list(sheet_losses.keys())
        lumped_cursor = 0
        lumped_keys = list(lumped_losses.keys())

        for p_idx, (plane, msh) in enumerate(zip(stack.planes, result.meshes)):
            ne = msh.num_edges
            if ne == 0:
                continue
            off = offsets[p_idx]
            i_vec = result.j_coeffs[fi, off : off + ne, pol_idx]

            # Sheet ohmic / resistive / graphene loss: (eta0 / (A*cos_t)) * Re(Z_s) * (I^H M I)
            zs = plane.conductor.surface_impedance(f_ghz, thickness_m=plane.thickness_m)
            if zs.real > 0.0:
                m_mat = (
                    gram_cache[p_idx]
                    if is_normal
                    else build_rwg_gram_matrix(msh, kx0, ky0, px, py)
                )
                assert m_mat is not None
                quad_val = float(np.real(np.vdot(i_vec, m_mat @ i_vec)))
                p_sheet = max(0.0, norm_fac * zs.real * quad_val)
                sheet_losses[sheet_keys[p_idx]][fi] = p_sheet
                a_sheets_sum[fi] += p_sheet

            # Lumped port losses: (eta0 / (A*cos_t)) * Re(Z_load) * |c . I|^2
            for c_vec, load in lumped_vecs_all[p_idx]:
                z_load = load.impedance(f_ghz)
                i_port = complex(np.dot(c_vec, i_vec))
                p_lump = max(0.0, norm_fac * max(0.0, z_load.real) * (abs(i_port) ** 2))
                if lumped_cursor < len(lumped_keys):
                    lumped_losses[lumped_keys[lumped_cursor]][fi] = p_lump
                    lumped_cursor += 1
                a_lumped_sum[fi] += p_lump

    a_diel_gnd = a_total - a_sheets_sum - a_lumped_sum
    return PowerLossBreakdown(
        freqs_ghz=freqs,
        pol=pol,
        a_total=a_total,
        sheet_losses=sheet_losses,
        lumped_losses=lumped_losses,
        a_sheets_sum=a_sheets_sum,
        a_lumped_sum=a_lumped_sum,
        a_dielectric_and_ground=a_diel_gnd,
    )


# =============================================================================
# 4. 2D Surface Current J_s(x, y) & Tangential Field E_t(x, y) Reconstruction
# =============================================================================


@dataclass
class SurfaceCurrentMap:
    """Reconstructed 2D complex surface current density J_s on a PatternedPlane."""

    freq_ghz: float
    plane_index: int
    pol: Literal["x", "y"]
    centroids: np.ndarray        # (Nt, 2) triangle centroid (x, y) in meters
    jx_tri: np.ndarray           # (Nt,) complex128 J_x at centroids (A/m)
    jy_tri: np.ndarray           # (Nt,) complex128 J_y at centroids (A/m)
    j_mag_tri: np.ndarray        # (Nt,) float64 |J_s| = sqrt(|Jx|^2 + |Jy|^2)


def reconstruct_surface_currents(
    stack: MetasurfaceStack,
    result: SimulationResult,
    freq_idx: int,
    *,
    plane_index: int = 0,
    pol: Literal["x", "y"] = "x",
) -> SurfaceCurrentMap:
    """Reconstruct exact RWG surface current vector J_s at every triangle centroid."""
    if result.j_coeffs is None or not result.meshes:
        raise ValueError("Requires solve_rwg_mom(..., store_currents=True).")
    if not (0 <= plane_index < len(result.meshes)):
        raise IndexError(f"plane_index {plane_index} out of range for {len(result.meshes)} planes.")

    msh = result.meshes[plane_index]
    pol_idx = 0 if pol == "x" else 1
    off = sum(m.num_edges for m in result.meshes[:plane_index])
    i_vec = result.j_coeffs[freq_idx, off : off + msh.num_edges, pol_idx]

    nt = msh.num_triangles
    p0 = msh.vertices[msh.triangles[:, 0]]
    p1 = msh.vertices[msh.triangles[:, 1]]
    p2 = msh.vertices[msh.triangles[:, 2]]
    centroids = (p0 + p1 + p2) / 3.0

    f_ghz = float(result.freqs_ghz[freq_idx])
    k0 = ghz_to_k0(f_ghz)
    kx0 = k0 * math.sin(math.radians(result.theta_deg)) * math.cos(math.radians(result.phi_deg))
    ky0 = k0 * math.sin(math.radians(result.theta_deg)) * math.sin(math.radians(result.phi_deg))

    jx = np.zeros(nt, dtype=np.complex128)
    jy = np.zeros(nt, dtype=np.complex128)

    for e in range(msh.num_edges):
        ie = i_vec[e]
        le = msh.edge_lengths[e]

        tp = int(msh.t_plus[e])
        vp = msh.vertices[msh.v_plus[e]]
        dp = centroids[tp] - vp
        fac_p = ie * (le / (2.0 * msh.tri_areas[tp]))
        jx[tp] += fac_p * dp[0]
        jy[tp] += fac_p * dp[1]

        tm = int(msh.t_minus[e])
        vm = msh.vertices[msh.v_minus[e]]
        dm = centroids[tm] - vm
        sx, sy = int(msh.periodic_shift[e, 0]), int(msh.periodic_shift[e, 1])
        phase_m = np.exp(1j * (sx * kx0 * stack.period_x_m + sy * ky0 * stack.period_y_m))
        fac_m = -ie * phase_m * (le / (2.0 * msh.tri_areas[tm]))
        jx[tm] += fac_m * dm[0]
        jy[tm] += fac_m * dm[1]

    j_mag = np.sqrt(np.abs(jx) ** 2 + np.abs(jy) ** 2)
    return SurfaceCurrentMap(
        freq_ghz=f_ghz,
        plane_index=plane_index,
        pol=pol,
        centroids=centroids,
        jx_tri=jx,
        jy_tri=jy,
        j_mag_tri=j_mag,
    )


@dataclass
class NearFieldMap:
    """Reconstructed 2D tangential electric field E_t(x, y) on an interface plane."""

    freq_ghz: float
    interface_idx: int
    pol: Literal["x", "y"]
    xs_m: np.ndarray             # (Nx,) x coordinates
    ys_m: np.ndarray             # (Ny,) y coordinates
    ex: np.ndarray               # (Ny, Nx) complex128
    ey: np.ndarray               # (Ny, Nx) complex128
    e_mag: np.ndarray            # (Ny, Nx) float64


def reconstruct_tangential_e_field(
    stack: MetasurfaceStack,
    result: SimulationResult,
    freq_idx: int,
    *,
    interface_idx: int | None = None,
    pol: Literal["x", "y"] = "x",
    grid_n: int = 48,
) -> NearFieldMap:
    """Reconstruct 2D tangential total electric field E_t(x, y) at a stack interface via Floquet synthesis."""
    if result.j_coeffs is None or not result.meshes:
        raise ValueError("Requires solve_rwg_mom(..., store_currents=True).")

    target_iface = len(stack.dielectric_layers) if interface_idx is None else interface_idx
    pol_idx = 0 if pol == "x" else 1
    f_ghz = float(result.freqs_ghz[freq_idx])
    k0 = ghz_to_k0(f_ghz)
    px, py = stack.period_x_m, stack.period_y_m
    area_cell = px * py

    theta = math.radians(result.theta_deg)
    phi = math.radians(result.phi_deg)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    cos_p, sin_p = math.cos(phi), math.sin(phi)
    kx0 = k0 * sin_t * cos_p
    ky0 = k0 * sin_t * sin_p

    # Infer harmonic order M from result.num_modes = (2M+1)^2
    n_harm = int(round((math.sqrt(result.num_modes) - 1.0) / 2.0))
    m_idx, n_idx = build_floquet_indices(n_harm)
    kx = kx0 + (2.0 * math.pi / px) * m_idx
    ky = ky0 + (2.0 * math.pi / py) * n_idx

    plane_ifaces = [m.interface_idx for m in result.meshes]
    active_ifaces = sorted(set(plane_ifaces + [target_iface]))
    slot_map = {iface: s for s, iface in enumerate(active_ifaces)}
    spec = compute_multilayer_greens(stack, f_ghz, kx, ky, active_ifaces)

    u0_tm = np.array([cos_p, sin_p], dtype=np.float64)
    u0_te = np.array([-sin_p, cos_p], dtype=np.float64)
    e_inc_vec = (cos_t * u0_tm if pol_idx == 0 else u0_te).astype(np.complex128)

    # Spectral E_t at target_iface: bare specular mode 0 + scattered modes from all planes
    t_slot = slot_map[target_iface]
    e_spec = np.zeros((m_idx.shape[0], 2), dtype=np.complex128)
    e_spec[0] = spec.e_bare_interfaces[t_slot] @ e_inc_vec

    off = 0
    for msh in result.meshes:
        ne = msh.num_edges
        if ne > 0:
            i_q = result.j_coeffs[freq_idx, off : off + ne, pol_idx]
            fx_q, fy_q = compute_rwg_fourier_matrices(
                msh.vertices, msh.t_plus, msh.t_minus, msh.v_plus, msh.v_minus,
                msh.edge_v0, msh.edge_v1, msh.edge_lengths, msh.periodic_shift,
                msh.triangles, kx, ky, kx0, ky0, px, py,
            )
            jx_t = fx_q.T @ i_q
            jy_t = fy_q.T @ i_q
            z_pq = spec.z_dyadic[t_slot, slot_map[msh.interface_idx]]
            e_spec[:, 0] -= (z_pq[:, 0, 0] * jx_t + z_pq[:, 0, 1] * jy_t) / area_cell
            e_spec[:, 1] -= (z_pq[:, 1, 0] * jx_t + z_pq[:, 1, 1] * jy_t) / area_cell
            off += ne

    xs = np.linspace(-0.5 * px, 0.5 * px, grid_n)
    ys = np.linspace(-0.5 * py, 0.5 * py, grid_n)
    xx, yy = np.meshgrid(xs, ys)

    ex = np.zeros((grid_n, grid_n), dtype=np.complex128)
    ey = np.zeros((grid_n, grid_n), dtype=np.complex128)
    for m in range(m_idx.shape[0]):
        phase = np.exp(-1j * (kx[m] * xx + ky[m] * yy))
        ex += e_spec[m, 0] * phase
        ey += e_spec[m, 1] * phase

    return NearFieldMap(
        freq_ghz=f_ghz,
        interface_idx=target_iface,
        pol=pol,
        xs_m=xs,
        ys_m=ys,
        ex=ex,
        ey=ey,
        e_mag=np.sqrt(np.abs(ex) ** 2 + np.abs(ey) ** 2),
    )


# =============================================================================
# 5. Equivalent RLC Circuit Extraction (Transmission-Line Model Fit)
# =============================================================================


@dataclass
class RLCBranch:
    r_ohm: float
    l_nh: float
    c_pf: float
    f_res_ghz: float


@dataclass
class RLCEquivalentCircuit:
    """Fitted parallel series-RLC sheet admittance model over a grounded/ungrounded substrate."""

    branches: list[RLCBranch]
    freqs_ghz: np.ndarray
    r_sim: np.ndarray
    r_fit: np.ndarray
    complex_rmse: float
    mag_rmse: float

    def to_dict(self) -> dict[str, object]:
        return {
            "branches": [
                {
                    "r_ohm": round(b.r_ohm, 3),
                    "l_nh": round(b.l_nh, 4),
                    "c_pf": round(b.c_pf, 5),
                    "f_res_ghz": round(b.f_res_ghz, 4),
                }
                for b in self.branches
            ],
            "complex_rmse": round(self.complex_rmse, 5),
            "mag_rmse": round(self.mag_rmse, 5),
        }


def _substrate_input_admittance(stack: MetasurfaceStack, freqs_ghz: np.ndarray) -> np.ndarray:
    """Compute exact bare-substrate downward-looking admittance Y_sub(f) at the top interface (normal incidence)."""
    y_sub = np.zeros(freqs_ghz.shape[0], dtype=np.complex128)
    top_iface = len(stack.dielectric_layers)
    kx0 = np.array([0.0])
    ky0 = np.array([0.0])
    for i, f in enumerate(freqs_ghz):
        spec = compute_multilayer_greens(stack, float(f), kx0, ky0, [top_iface])
        r_bare = spec.r_bare[0, 0]
        # R_bare = (Y0 - Y_sub) / (Y0 + Y_sub) => Y_sub = Y0 * (1 - R_bare) / (1 + R_bare)
        y_sub[i] = Y0 * (1.0 - r_bare) / (1.0 + r_bare) if abs(1.0 + r_bare) > 1e-12 else 1e12 + 0.0j
    return y_sub


def fit_rlc_equivalent_circuit(
    stack: MetasurfaceStack,
    result: SimulationResult,
    *,
    n_branches: int = 1,
    pol: Literal["x", "y"] = "x",
) -> RLCEquivalentCircuit:
    """Fit an n_branches parallel series-RLC sheet admittance circuit to complex co-pol reflection R(f)."""
    if n_branches < 1:
        raise ValueError("n_branches must be >= 1.")

    freqs = result.freqs_ghz
    omegas = np.array([ghz_to_omega(float(f)) for f in freqs], dtype=np.float64)
    r_target = result.r_xx if pol == "x" else result.r_yy
    y_sub = _substrate_input_admittance(stack, freqs)

    # Smart initial resonance seeds from local minima of |R|
    mag_r = np.abs(r_target)
    dip_idx = int(np.argmin(mag_r))
    f_center = float(freqs[dip_idx])
    f_span = float(freqs[-1] - freqs[0]) if freqs.shape[0] > 1 else 2.0

    # Parameterization per branch: [log10(R_ohm), log10(L_nh), log10(C_pf)]
    x0: list[float] = []
    lb: list[float] = []
    ub: list[float] = []
    for b in range(n_branches):
        f_seed = f_center + (b - 0.5 * (n_branches - 1)) * (0.25 * f_span)
        f_seed = max(float(freqs[0]) * 0.5, min(float(freqs[-1]) * 1.5, f_seed))
        w_seed = ghz_to_omega(f_seed)
        l_nh_seed = 2.0
        c_pf_seed = 1e12 / (w_seed * w_seed * l_nh_seed * 1e-9)
        x0.extend([math.log10(50.0), math.log10(l_nh_seed), math.log10(max(c_pf_seed, 1e-4))])
        lb.extend([-2.0, -3.0, -5.0])
        ub.extend([5.0, 3.0, 3.0])

    def _model_r(params: np.ndarray) -> np.ndarray:
        y_sheet = np.zeros_like(omegas, dtype=np.complex128)
        for b in range(n_branches):
            r_ohm = 10.0 ** params[3 * b]
            l_h = (10.0 ** params[3 * b + 1]) * 1e-9
            c_f = (10.0 ** params[3 * b + 2]) * 1e-12
            z_b = r_ohm + 1j * (omegas * l_h - 1.0 / (omegas * c_f))
            y_sheet += 1.0 / z_b
        y_in = y_sub + y_sheet
        return (Y0 - y_in) / (Y0 + y_in)

    def _residuals(params: np.ndarray) -> np.ndarray:
        diff = _model_r(params) - r_target
        return np.concatenate([diff.real, diff.imag])

    opt = least_squares(_residuals, np.asarray(x0, dtype=np.float64), bounds=(lb, ub), max_nfev=1500)
    r_fit = _model_r(opt.x)

    branches: list[RLCBranch] = []
    for b in range(n_branches):
        r_ohm = float(10.0 ** opt.x[3 * b])
        l_nh = float(10.0 ** opt.x[3 * b + 1])
        c_pf = float(10.0 ** opt.x[3 * b + 2])
        f_res = 1.0 / (2.0 * math.pi * math.sqrt(l_nh * 1e-9 * c_pf * 1e-12)) * 1e-9
        branches.append(RLCBranch(r_ohm=r_ohm, l_nh=l_nh, c_pf=c_pf, f_res_ghz=f_res))

    branches.sort(key=lambda br: br.f_res_ghz)
    complex_rmse = float(np.sqrt(np.mean(np.abs(r_fit - r_target) ** 2)))
    mag_rmse = float(np.sqrt(np.mean((np.abs(r_fit) - np.abs(r_target)) ** 2)))

    return RLCEquivalentCircuit(
        branches=branches,
        freqs_ghz=freqs,
        r_sim=r_target,
        r_fit=r_fit,
        complex_rmse=complex_rmse,
        mag_rmse=mag_rmse,
    )


# =============================================================================
# 6. Exact Cartesian Multipole Decomposition (ED, MD, Toroidal TD, EQ, MQ)
# =============================================================================


@dataclass
class MultipoleDecomposition:
    """Exact Cartesian multipole moments and scattered-power spectrum from solved surface currents.

    Moments (SI, under exp(+j*w*t)):
      - p_ed: Electric dipole moment (Nf, 3) [C*m]
      - m_md: Magnetic dipole moment (Nf, 3) [A*m^2]
      - t_td: Toroidal dipole moment (Nf, 3) [C*m^2] (so p_tot = p_ed + j*k0*t_td)
      - q_eq: Traceless electric quadrupole tensor (Nf, 3, 3) [C*m^2]
      - q_mq: Magnetic quadrupole tensor (Nf, 3, 3) [A*m^3]

    Scattered cross-sections C_sca (m^2, normalized by incident irradiance I_0 = 1 / (2*ETA0)):
      - c_ed, c_md, c_td, c_ed_td (interference incl. anapole), c_eq, c_mq, c_total
    """

    freqs_ghz: np.ndarray
    pol: Literal["x", "y"]
    p_ed: np.ndarray
    m_md: np.ndarray
    t_td: np.ndarray
    q_eq: np.ndarray
    q_mq: np.ndarray
    c_ed: np.ndarray
    c_md: np.ndarray
    c_td: np.ndarray
    c_ed_td: np.ndarray
    c_eq: np.ndarray
    c_mq: np.ndarray
    c_total: np.ndarray

    def dominant_channel(self, freq_idx: int) -> str:
        channels = {
            "ED": float(self.c_ed[freq_idx]),
            "MD": float(self.c_md[freq_idx]),
            "TD": float(self.c_td[freq_idx]),
            "EQ": float(self.c_eq[freq_idx]),
            "MQ": float(self.c_mq[freq_idx]),
        }
        return max(channels, key=lambda k: channels[k])


def compute_multipole_decomposition(
    stack: MetasurfaceStack,
    result: SimulationResult,
    *,
    pol: Literal["x", "y"] = "x",
    origin_z_m: float | None = None,
) -> MultipoleDecomposition:
    """Compute exact Cartesian multipole moments (ED, MD, TD, EQ, MQ) across all frequencies.

    Requires `result.j_coeffs is not None` (run `solve_rwg_mom(..., store_currents=True)`).
    Uses exact 3-point degree-2 Gaussian quadrature on every conformal RWG triangle.
    """
    from metasurface_sim.constants import MU0, ghz_to_k0

    if result.j_coeffs is None:
        raise ValueError(
            "compute_multipole_decomposition requires stored currents: run solve_rwg_mom(..., store_currents=True)."
        )

    pol_idx = 0 if pol == "x" else 1
    freqs = result.freqs_ghz
    nf = freqs.shape[0]

    # Interface z-coordinates relative to stack midpoint (or user-specified origin)
    z_ifaces = [0.0]
    for layer in stack.dielectric_layers:
        z_ifaces.append(z_ifaces[-1] + layer.thickness_m)
    z0 = 0.5 * z_ifaces[-1] if origin_z_m is None else origin_z_m

    p_ed = np.zeros((nf, 3), dtype=np.complex128)
    m_md = np.zeros((nf, 3), dtype=np.complex128)
    t_td = np.zeros((nf, 3), dtype=np.complex128)
    q_eq = np.zeros((nf, 3, 3), dtype=np.complex128)
    q_mq = np.zeros((nf, 3, 3), dtype=np.complex128)

    # 3-point barycentric Gaussian quadrature weights & coordinates (exact for degree <= 2 polynomials)
    bary = np.array([[2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0], [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0], [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0]])
    w_q = 1.0 / 3.0

    # Precompute quadrature geometry and per-edge RWG basis values at each (tri, qp)
    edge_offset = 0
    plane_quad_data = []
    for msh in result.meshes:
        ne = msh.num_edges
        if ne == 0:
            continue
        z_plane = z_ifaces[msh.interface_idx] - z0
        nt = msh.num_triangles
        verts = msh.vertices  # (Nv, 2)
        tris = msh.triangles  # (Nt, 3)
        v_tri = verts[tris]  # (Nt, 3, 2)

        # Quadrature points r_q: (Nt, 3, 3) with (x, y, z)
        r_xy = np.einsum("qk,tkd->tqd", bary, v_tri)  # (Nt, 3, 2)
        r_q = np.zeros((nt, 3, 3), dtype=np.float64)
        r_q[:, :, :2] = r_xy
        r_q[:, :, 2] = z_plane

        # Triangle areas (Nt,)
        e1 = v_tri[:, 1, :] - v_tri[:, 0, :]
        e2 = v_tri[:, 2, :] - v_tri[:, 0, :]
        areas = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])

        # Sparse accumulation of J(t, q, 2) from edge currents I[edge_offset : edge_offset + ne]
        # On t_plus:  f_n(r) = +(l_n / (2*A+)) * (r - r_v+)
        # On t_minus: f_n(r) = -(l_n / (2*A-)) * (r - r_v-)
        plane_quad_data.append((msh, edge_offset, r_q, areas))
        edge_offset += ne

    eye3 = np.eye(3, dtype=np.float64)

    for fi in range(nf):
        w = ghz_to_omega(float(freqs[fi]))
        j_int = np.zeros(3, dtype=np.complex128)
        m_int = np.zeros(3, dtype=np.complex128)
        t_int = np.zeros(3, dtype=np.complex128)
        qe_int = np.zeros((3, 3), dtype=np.complex128)
        qm_int = np.zeros((3, 3), dtype=np.complex128)

        for msh, off, r_q, areas in plane_quad_data:
            ne = msh.num_edges
            nt = msh.num_triangles
            i_vec = result.j_coeffs[fi, off : off + ne, pol_idx]
            j_tq = np.zeros((nt, 3, 3), dtype=np.complex128)

            verts = msh.vertices
            for e in range(ne):
                amp = i_vec[e]
                if abs(amp) == 0.0:
                    continue
                l_e = msh.edge_lengths[e]
                tp = int(msh.t_plus[e])
                vp = verts[int(msh.v_plus[e])]
                coeff_p = amp * (l_e / (2.0 * max(areas[tp], 1e-30)))
                j_tq[tp, :, 0] += coeff_p * (r_q[tp, :, 0] - vp[0])
                j_tq[tp, :, 1] += coeff_p * (r_q[tp, :, 1] - vp[1])

                tm = int(msh.t_minus[e])
                vm = verts[int(msh.v_minus[e])]
                coeff_m = -amp * (l_e / (2.0 * max(areas[tm], 1e-30)))
                j_tq[tm, :, 0] += coeff_m * (r_q[tm, :, 0] - vm[0])
                j_tq[tm, :, 1] += coeff_m * (r_q[tm, :, 1] - vm[1])

            dA = (areas[:, None] * w_q)  # (Nt, 1) -> broadcast with (Nt, 3)
            # Flat arrays of (N_pts, 3)
            r_flat = r_q.reshape(-1, 3)
            j_flat = j_tq.reshape(-1, 3)
            da_flat = np.repeat(areas * w_q, 3)  # (Nt*3,)

            # 1) Integral of J
            j_int += np.sum(j_flat * da_flat[:, None], axis=0)
            # 2) r x J
            rxj = np.cross(r_flat, j_flat)
            m_int += 0.5 * np.sum(rxj * da_flat[:, None], axis=0)
            # 3) Toroidal: (r.J)*r - 2*r^2*J
            r_dot_j = np.sum(r_flat * j_flat, axis=1)
            r_sq = np.sum(r_flat * r_flat, axis=1)
            t_integrand = r_dot_j[:, None] * r_flat - 2.0 * r_sq[:, None] * j_flat
            t_int += (1.0 / (10.0 * C0)) * np.sum(t_integrand * da_flat[:, None], axis=0)
            # 4) Electric quadrupole: 3*(r_a*J_b + r_b*J_a) - 2*(r.J)*delta_ab
            rj_outer = np.einsum("na,nb,n->ab", r_flat, j_flat, da_flat)
            r_dot_j_int = float(0.0) + np.sum(r_dot_j * da_flat)
            qe_int += 3.0 * (rj_outer + rj_outer.T) - 2.0 * r_dot_j_int * eye3
            # 5) Magnetic quadrupole: (1/3)*((r x J)_a * r_b + (r x J)_b * r_a)
            rxj_r = np.einsum("na,nb,n->ab", rxj, r_flat, da_flat)
            qm_int += (1.0 / 3.0) * (rxj_r + rxj_r.T)

        p_ed[fi] = j_int / (1j * w)
        m_md[fi] = m_int
        t_td[fi] = t_int
        q_eq[fi] = qe_int / (1j * w)
        q_mq[fi] = qm_int

    # Far-field scattered cross-sections C_sca = P_sca / I_0 with I_0 = 1 / (2*ETA0)
    omegas = np.array([ghz_to_omega(float(f)) for f in freqs], dtype=np.float64)
    k0s = np.array([ghz_to_k0(float(f)) for f in freqs], dtype=np.float64)
    i0 = 1.0 / (2.0 * ETA0)

    pref_ed = (omegas**4 * MU0) / (12.0 * math.pi * C0 * i0)
    pref_md = (omegas**4 * MU0) / (12.0 * math.pi * (C0**3) * i0)
    pref_td = (omegas**6 * MU0) / (12.0 * math.pi * (C0**3) * i0)
    pref_eq = (omegas**6 * MU0) / (1440.0 * math.pi * (C0**3) * i0)
    pref_mq = (omegas**6 * MU0) / (160.0 * math.pi * (C0**5) * i0)

    c_ed = pref_ed * np.sum(np.abs(p_ed) ** 2, axis=1)
    c_md = pref_md * np.sum(np.abs(m_md) ** 2, axis=1)
    c_td = pref_td * np.sum(np.abs(t_td) ** 2, axis=1)
    c_ed_td = pref_ed * np.sum(np.abs(p_ed + 1j * k0s[:, None] * t_td) ** 2, axis=1)
    c_eq = pref_eq * np.sum(np.abs(q_eq) ** 2, axis=(1, 2))
    c_mq = pref_mq * np.sum(np.abs(q_mq) ** 2, axis=(1, 2))
    c_total = c_ed_td + c_md + c_eq + c_mq

    return MultipoleDecomposition(
        freqs_ghz=freqs,
        pol=pol,
        p_ed=p_ed,
        m_md=m_md,
        t_td=t_td,
        q_eq=q_eq,
        q_mq=q_mq,
        c_ed=c_ed,
        c_md=c_md,
        c_td=c_td,
        c_ed_td=c_ed_td,
        c_eq=c_eq,
        c_mq=c_mq,
        c_total=c_total,
    )

