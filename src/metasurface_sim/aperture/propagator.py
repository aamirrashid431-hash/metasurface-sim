"""Full 3D Finite-Aperture Metasurface Propagators: Metalenses, Reflectarrays, RIS & Coding Surfaces.

Bridges unit-cell electromagnetic responses to macroscale finite N_x x N_y apertures under
canonical `exp(+j * omega * t)` convention:
  1. Canonical phase-profile generators (hyperbolic metalens, generalized Snell beam steering,
     OAM vortex beams, and 1-bit/2-bit coding checkerboard RCS reduction).
  2. Exact 2D Vector Angular Spectrum Method (ASM) near-to-focal-plane propagator (focal spot
     intensity, FWHM vs. diffraction limit, focusing efficiency, and axial z-scan).
  3. Exact 2D Array-Factor / Stratton-Chu far-field radiation pattern propagator (3D directivity
     in dBi, peak steering angle vs. Generalized Snell's Law, HPBW, Peak Sidelobe Level [SLL],
     and monostatic RCS reduction relative to an equal-area PEC plate).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from metasurface_sim.constants import C0, ghz_to_k0


# =============================================================================
# 1. Aperture Coordinate Grid & Canonical Phase-Profile Generators
# =============================================================================


def aperture_grid(
    nx: int, ny: int, period_x_m: float, period_y_m: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return centered 2D meta-atom coordinates (xx, yy) of shape (nx, ny) in meters."""
    xs = (np.arange(nx) - 0.5 * (nx - 1)) * period_x_m
    ys = (np.arange(ny) - 0.5 * (ny - 1)) * period_y_m
    return np.meshgrid(xs, ys, indexing="ij")


def hyperbolic_metalens_phase(
    xx: np.ndarray,
    yy: np.ndarray,
    focal_length_m: float,
    freq_ghz: float,
) -> np.ndarray:
    """Exact diffraction-limited hyperbolic metalens phase profile under `exp(+j*w*t)`:
        phi(x, y) = +k0 * (sqrt(x^2 + y^2 + f^2) - f)
    Compensates the free-space propagation delay exp(-j*k0*R) so all waves arrive in phase at z=f.
    """
    k0 = ghz_to_k0(freq_ghz)
    return k0 * (np.sqrt(xx * xx + yy * yy + focal_length_m * focal_length_m) - focal_length_m)


def beam_steering_phase(
    xx: np.ndarray,
    yy: np.ndarray,
    theta_target_deg: float,
    phi_target_deg: float,
    freq_ghz: float,
    *,
    theta_inc_deg: float = 0.0,
    phi_inc_deg: float = 0.0,
) -> np.ndarray:
    """Generalized Snell's Law linear phase gradient for anomalous reflection / beam steering.

    Steers an incident plane wave from (theta_inc, phi_inc) to (theta_target, phi_target) under exp(+j*w*t):
        phi(x, y) = +k0 * [(u_x - u_ix)*x + (u_y - u_iy)*y]
    """
    k0 = ghz_to_k0(freq_ghz)
    th_t, ph_t = math.radians(theta_target_deg), math.radians(phi_target_deg)
    th_i, ph_i = math.radians(theta_inc_deg), math.radians(phi_inc_deg)
    dux = math.sin(th_t) * math.cos(ph_t) - math.sin(th_i) * math.cos(ph_i)
    duy = math.sin(th_t) * math.sin(ph_t) - math.sin(th_i) * math.sin(ph_i)
    return k0 * (dux * xx + duy * yy)


def oam_vortex_phase(xx: np.ndarray, yy: np.ndarray, topological_charge_l: int) -> np.ndarray:
    """Orbital Angular Momentum (OAM) helical vortex phase profile phi(x, y) = l * atan2(y, x)."""
    return float(topological_charge_l) * np.arctan2(yy, xx)


def coding_checkerboard_phase(nx: int, ny: int, *, block_size: int = 2) -> np.ndarray:
    """1-bit (0 / pi) checkerboard coding phase matrix for specular RCS reduction."""
    bx = np.arange(nx) // max(1, block_size)
    by = np.arange(ny) // max(1, block_size)
    grid = (bx[:, None] + by[None, :]) % 2
    return np.where(grid == 0, 0.0, math.pi)


# =============================================================================
# 2. Exact Vector Angular Spectrum Method (ASM) Propagator (Metalens / Hologram)
# =============================================================================


@dataclass
class FocalPlaneReport:
    """Angular Spectrum Method focal-plane / near-field propagation report."""

    z_m: float
    freq_ghz: float
    xs_m: np.ndarray
    ys_m: np.ndarray
    field_z: np.ndarray  # Complex field E(x, y, z)
    intensity_z: np.ndarray  # |E(x, y, z)|^2
    peak_intensity: float
    fwhm_x_m: float
    diffraction_limit_m: float
    focusing_efficiency: float
    numerical_aperture: float


def propagate_angular_spectrum(
    aperture_field: np.ndarray,
    period_x_m: float,
    period_y_m: float,
    z_m: float,
    freq_ghz: float,
    *,
    pad_factor: int = 4,
    focal_length_m: float | None = None,
) -> FocalPlaneReport:
    """Propagate a finite (Nx, Ny) complex aperture field to plane z = z_m via exact zero-padded ASM.

    Uses exact Helmholtz transfer function H(kx, ky; z) = exp(-j * kz * z) under `exp(+j*w*t)`
    with passive evanescent decay Im(kz) <= 0.
    """
    e0 = np.asarray(aperture_field, dtype=np.complex128)
    nx, ny = e0.shape
    k0 = ghz_to_k0(freq_ghz)
    lam0 = C0 / (freq_ghz * 1e9)

    px_n = max(nx * pad_factor, nx + 32)
    py_n = max(ny * pad_factor, ny + 32)

    # Center-embed aperture field into zero-padded domain
    padded = np.zeros((px_n, py_n), dtype=np.complex128)
    sx = (px_n - nx) // 2
    sy = (py_n - ny) // 2
    padded[sx : sx + nx, sy : sy + ny] = e0

    kx = 2.0 * math.pi * np.fft.fftfreq(px_n, d=period_x_m)
    ky = 2.0 * math.pi * np.fft.fftfreq(py_n, d=period_y_m)
    kxx, kyy = np.meshgrid(kx, ky, indexing="ij")
    kz_sq = (k0 * k0) - (kxx * kxx + kyy * kyy)
    # Passive branch under exp(+j*w*t): kz = +sqrt(k0^2 - kt^2) if prop, -j*sqrt(kt^2 - k0^2) if evan
    kz = np.where(kz_sq >= 0.0, np.sqrt(np.maximum(kz_sq, 0.0)), -1j * np.sqrt(np.maximum(-kz_sq, 0.0)))
    h_asm = np.exp(-1j * kz * z_m)

    ez_pad = np.fft.ifft2(np.fft.fft2(padded) * h_asm)
    # Crop back to the physical aperture window (nx, ny)
    ez = ez_pad[sx : sx + nx, sy : sy + ny]
    intensity = np.abs(ez) ** 2

    xs = (np.arange(nx) - 0.5 * (nx - 1)) * period_x_m
    ys = (np.arange(ny) - 0.5 * (ny - 1)) * period_y_m
    peak_idx = np.unravel_index(int(np.argmax(intensity)), intensity.shape)
    peak_val = float(intensity[peak_idx])

    # Estimate FWHM along x cut through peak
    cut_x = intensity[:, peak_idx[1]]
    above = np.where(cut_x >= 0.5 * peak_val)[0]
    if len(above) >= 2:
        fwhm_x = float((above[-1] - above[0] + 1) * period_x_m)
    else:
        fwhm_x = float(period_x_m)

    # Aperture NA & Rayleigh/Abbe diffraction limit lambda / (2 * NA)
    half_ap = 0.5 * min(nx * period_x_m, ny * period_y_m)
    f_eff = z_m if focal_length_m is None else focal_length_m
    na = half_ap / math.hypot(half_ap, max(f_eff, 1e-12))
    diff_lim = lam0 / max(2.0 * na, 1e-6)

    # Focusing efficiency: power inside 3*FWHM radius circle / total input aperture power
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    r_from_peak = np.hypot(xx - xs[peak_idx[0]], yy - ys[peak_idx[1]])
    r_enc = max(1.5 * fwhm_x, 1.5 * diff_lim)
    p_tot = float(np.sum(np.abs(e0) ** 2))
    p_focus = float(np.sum(intensity[r_from_peak <= r_enc]))
    eff = p_focus / max(p_tot, 1e-30)

    return FocalPlaneReport(
        z_m=z_m,
        freq_ghz=freq_ghz,
        xs_m=xs,
        ys_m=ys,
        field_z=ez,
        intensity_z=intensity,
        peak_intensity=peak_val,
        fwhm_x_m=fwhm_x,
        diffraction_limit_m=diff_lim,
        focusing_efficiency=float(np.clip(eff, 0.0, 1.0)),
        numerical_aperture=na,
    )


# =============================================================================
# 3. Exact 2D Array-Factor / Stratton-Chu Far-Field Pattern Propagator (RIS / Reflectarray)
# =============================================================================


@dataclass
class FarFieldPatternReport:
    """Far-field radiation pattern, directivity, steering accuracy, SLL & RCS reduction report."""

    freq_ghz: float
    thetas_deg: np.ndarray  # Elevation cut angles in [-89, +89] deg (along phi_cut_deg)
    phi_cut_deg: float
    directivity_dbi: np.ndarray  # Directivity D(theta) in dBi along phi_cut_deg
    normalized_db: np.ndarray  # Normalized radiation pattern (0 dB at peak)
    peak_theta_deg: float
    peak_directivity_dbi: float
    hpbw_deg: float
    sidelobe_level_db: float
    monostatic_rcs_reduction_db: float  # Relative to equal-area uniform PEC plate (r = -1)


def compute_farfield_pattern(
    aperture_field: np.ndarray,
    period_x_m: float,
    period_y_m: float,
    freq_ghz: float,
    *,
    phi_cut_deg: float = 0.0,
    n_theta: int = 361,
    include_obliquity: bool = True,
) -> FarFieldPatternReport:
    """Compute exact far-field radiation pattern, directivity (dBi), HPBW, SLL & RCS reduction.

    Evaluates the physical-optics / Stratton-Chu aperture radiation integral:
        F(theta, phi) = cos(theta) * sum_{m,n} E_0(x_m, y_n) * exp(-j*k0*(x_m*sin(th)*cos(ph) + y_n*sin(th)*sin(ph)))
    """
    e0 = np.asarray(aperture_field, dtype=np.complex128)
    nx, ny = e0.shape
    xx, yy = aperture_grid(nx, ny, period_x_m, period_y_m)
    k0 = ghz_to_k0(freq_ghz)
    lam0 = C0 / (freq_ghz * 1e9)

    thetas_deg = np.linspace(-89.0, 89.0, n_theta)
    th_rad = np.radians(thetas_deg)
    ph_rad = math.radians(phi_cut_deg)

    ux = np.sin(th_rad) * math.cos(ph_rad)
    uy = np.sin(th_rad) * math.sin(ph_rad)

    x_flat = xx.ravel()
    y_flat = yy.ravel()
    e_flat = e0.ravel()

    # Exact radiation integral along phi_cut_deg
    phase_mat = np.exp(-1j * k0 * (np.outer(ux, x_flat) + np.outer(uy, y_flat)))
    af = phase_mat @ e_flat
    if include_obliquity:
        af = af * np.cos(th_rad)

    power_cut = np.abs(af) ** 2
    peak_i = int(np.argmax(power_cut))
    peak_theta = float(thetas_deg[peak_i])
    peak_p = max(float(power_cut[peak_i]), 1e-30)
    norm_db = 10.0 * np.log10(np.maximum(power_cut / peak_p, 1e-12))

    # Compute true 3D radiated power integral P_rad over upper hemisphere for exact Directivity (dBi)
    n_th_3d, n_ph_3d = 61, 72
    th_3d = np.linspace(0.0, 0.5 * math.pi, n_th_3d)
    ph_3d = np.linspace(0.0, 2.0 * math.pi, n_ph_3d, endpoint=False)
    dth = th_3d[1] - th_3d[0]
    dph = 2.0 * math.pi / n_ph_3d
    t_g, p_g = np.meshgrid(th_3d, ph_3d, indexing="ij")
    ux_3 = (np.sin(t_g) * np.cos(p_g)).ravel()
    uy_3 = (np.sin(t_g) * np.sin(p_g)).ravel()
    cos_3 = np.cos(t_g).ravel()
    sin_3 = np.sin(t_g).ravel()

    af_3 = np.exp(-1j * k0 * (np.outer(ux_3, x_flat) + np.outer(uy_3, y_flat))) @ e_flat
    if include_obliquity:
        af_3 = af_3 * cos_3
    p_rad = float(np.sum((np.abs(af_3) ** 2) * sin_3) * dth * dph)
    dir_lin = (4.0 * math.pi * power_cut) / max(p_rad, 1e-30)
    dir_dbi = 10.0 * np.log10(np.maximum(dir_lin, 1e-12))
    peak_dir_dbi = float(dir_dbi[peak_i])

    # HPBW around peak (-3 dB width)
    left = peak_i
    while left > 0 and norm_db[left] >= -3.0:
        left -= 1
    right = peak_i
    while right < n_theta - 1 and norm_db[right] >= -3.0:
        right += 1
    hpbw = float(thetas_deg[right] - thetas_deg[left])

    # Peak Sidelobe Level (SLL, dB): max local peak outside main lobe (beyond first nulls around peak)
    l_null = peak_i
    while l_null > 1 and power_cut[l_null - 1] <= power_cut[l_null]:
        l_null -= 1
    r_null = peak_i
    while r_null < n_theta - 2 and power_cut[r_null + 1] <= power_cut[r_null]:
        r_null += 1
    side_mask = np.ones(n_theta, dtype=bool)
    side_mask[max(0, l_null) : min(n_theta, r_null + 1)] = False
    sll_db = float(np.max(norm_db[side_mask])) if np.any(side_mask) else -60.0

    # Monostatic specular RCS reduction vs uniform equal-area PEC plate (|sum(e0)|^2 / N^2)
    e_broadside = abs(np.sum(e_flat))
    e_pec = float(nx * ny)
    rcs_red_db = float(-20.0 * math.log10(max(e_broadside / max(e_pec, 1.0), 1e-6)))

    return FarFieldPatternReport(
        freq_ghz=freq_ghz,
        thetas_deg=thetas_deg,
        phi_cut_deg=phi_cut_deg,
        directivity_dbi=dir_dbi,
        normalized_db=norm_db,
        peak_theta_deg=peak_theta,
        peak_directivity_dbi=peak_dir_dbi,
        hpbw_deg=hpbw,
        sidelobe_level_db=sll_db,
        monostatic_rcs_reduction_db=rcs_red_db,
    )
