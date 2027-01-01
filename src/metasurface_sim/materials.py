"""Dispersive, anisotropic, tunable, and lumped-circuit electromagnetic material library.

Time-harmonic convention: exp(+j * omega * t)
  - Passive dielectrics satisfy Im(eps_r) <= 0  (eps_r = eps_r' * (1 - j * tan_d))
  - Passive conductors satisfy Re(sigma) >= 0 and Re(Z_s) >= 0
"""

from __future__ import annotations

import cmath
import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel, Field

from metasurface_sim.constants import EPS0, HBAR, K_B, M_E, MU0, Q_E, ghz_to_omega


# =============================================================================
# Dielectric & Bulk Media Models
# =============================================================================


class DielectricMaterial(BaseModel, ABC):
    """Base interface for homogeneous isotropic or diagonal-anisotropic dielectric layers."""

    name: str

    @abstractmethod
    def eps_r(self, freq_ghz: float) -> complex:
        """Return complex scalar (or in-plane) relative permittivity under exp(+j*w*t)."""

    def eps_tensor(self, freq_ghz: float) -> tuple[complex, complex, complex]:
        """Return diagonal relative permittivity tensor (eps_xx, eps_yy, eps_zz)."""
        e = self.eps_r(freq_ghz)
        return (e, e, e)

    def mu_r(self, freq_ghz: float) -> complex:
        """Return complex relative permeability under exp(+j*w*t)."""
        return 1.0 + 0.0j

    def eps_matrix(self, freq_ghz: float) -> np.ndarray:
        """Return full 3x3 complex relative permittivity tensor under exp(+j*w*t)."""
        ex, ey, ez = self.eps_tensor(freq_ghz)
        return np.diag([ex, ey, ez]).astype(np.complex128)

    def mu_matrix(self, freq_ghz: float) -> np.ndarray:
        """Return full 3x3 complex relative permeability tensor under exp(+j*w*t)."""
        m = self.mu_r(freq_ghz)
        return np.diag([m, m, m]).astype(np.complex128)

    def xi_matrix(self, freq_ghz: float) -> np.ndarray:
        """Return 3x3 normalized magnetoelectric tensor xi in D = eps0*(eps*E + xi*(eta0*H))."""
        return np.zeros((3, 3), dtype=np.complex128)

    def zeta_matrix(self, freq_ghz: float) -> np.ndarray:
        """Return 3x3 normalized magnetoelectric tensor zeta in B = mu0*(mu*H + zeta*(E/eta0))."""
        return np.zeros((3, 3), dtype=np.complex128)

    @property
    def is_full_tensor(self) -> bool:
        return False


class ConstantDielectric(DielectricMaterial):
    """Frequency-independent dielectric with constant er and loss tangent tan_d."""

    er: float = Field(4.3, gt=0.0)
    tan_d: float = Field(0.025, ge=0.0)
    mu: float = Field(1.0, gt=0.0)
    tan_d_m: float = Field(0.0, ge=0.0)

    def eps_r(self, freq_ghz: float) -> complex:
        return complex(self.er, -self.er * self.tan_d)

    def mu_r(self, freq_ghz: float) -> complex:
        return complex(self.mu, -self.mu * self.tan_d_m)


class DjordjevicSarkarDielectric(DielectricMaterial):
    """Causal wideband Djordjevic-Sarkar dielectric model (standard for FR-4 & Rogers in CST/HFSS).

    eps_r(w) = eps_inf + (delta_eps / ln(w2 / w1)) * ln((w2 + j*w) / (w1 + j*w))
    Satisfies Kramers-Kronig causality across [f_low_hz, f_high_hz] and matches
    (er_ref, tan_d_ref) exactly at f_ref_ghz.
    """

    er_ref: float = Field(4.3, gt=1.0)
    tan_d_ref: float = Field(0.025, ge=0.0)
    f_ref_ghz: float = Field(10.0, gt=0.0)
    f_low_hz: float = Field(1e4, gt=0.0)
    f_high_hz: float = Field(1e12, gt=0.0)

    def _params(self) -> tuple[float, float, float, float]:
        w1 = 2.0 * math.pi * self.f_low_hz
        w2 = 2.0 * math.pi * self.f_high_hz
        w_ref = ghz_to_omega(self.f_ref_ghz)
        ln_ratio = math.log(w2 / w1)
        log_term_ref = cmath.log((w2 + 1j * w_ref) / (w1 + 1j * w_ref)) / ln_ratio
        # Match Im(eps_r(w_ref)) = -er_ref * tan_d_ref
        if self.tan_d_ref == 0.0 or abs(log_term_ref.imag) < 1e-15:
            delta_eps = 0.0
            eps_inf = self.er_ref
        else:
            delta_eps = (-self.er_ref * self.tan_d_ref) / log_term_ref.imag
            eps_inf = self.er_ref - delta_eps * log_term_ref.real
        return eps_inf, delta_eps, w1, w2

    def eps_r(self, freq_ghz: float) -> complex:
        eps_inf, delta_eps, w1, w2 = self._params()
        w = ghz_to_omega(freq_ghz)
        val = eps_inf + (delta_eps / math.log(w2 / w1)) * cmath.log((w2 + 1j * w) / (w1 + 1j * w))
        # Guard passive sign
        return complex(val.real, min(0.0, val.imag))


class AnisotropicDielectric(DielectricMaterial):
    """Uniaxial / biaxial diagonal anisotropic dielectric (eps_x, eps_y, eps_z)."""

    er_x: float = Field(..., gt=0.0)
    er_y: float = Field(..., gt=0.0)
    er_z: float = Field(..., gt=0.0)
    tan_d_x: float = Field(0.0, ge=0.0)
    tan_d_y: float = Field(0.0, ge=0.0)
    tan_d_z: float = Field(0.0, ge=0.0)

    def eps_r(self, freq_ghz: float) -> complex:
        ex, ey, _ = self.eps_tensor(freq_ghz)
        return 0.5 * (ex + ey)

    def eps_tensor(self, freq_ghz: float) -> tuple[complex, complex, complex]:
        return (
            complex(self.er_x, -self.er_x * self.tan_d_x),
            complex(self.er_y, -self.er_y * self.tan_d_y),
            complex(self.er_z, -self.er_z * self.tan_d_z),
        )


class TabulatedDielectric(DielectricMaterial):
    """Frequency-tabulated dielectric interpolated from (freq_ghz, er, tan_d) arrays or CSV."""

    freqs_ghz: list[float]
    er_values: list[float]
    tan_d_values: list[float]

    def eps_r(self, freq_ghz: float) -> complex:
        f_arr = np.asarray(self.freqs_ghz, dtype=float)
        er_i = float(np.interp(freq_ghz, f_arr, np.asarray(self.er_values, dtype=float)))
        td_i = float(np.interp(freq_ghz, f_arr, np.asarray(self.tan_d_values, dtype=float)))
        return complex(er_i, -er_i * max(0.0, td_i))

    @classmethod
    def from_csv(cls, name: str, path: Path) -> "TabulatedDielectric":
        data = np.loadtxt(path, delimiter=",", comments="#", ndmin=2)
        if data.shape[1] < 3:
            raise ValueError("Tabulated dielectric CSV must have 3 columns: freq_ghz, er, tan_d")
        return cls(
            name=name,
            freqs_ghz=data[:, 0].tolist(),
            er_values=data[:, 1].tolist(),
            tan_d_values=data[:, 2].tolist(),
        )


def _euler_rotation_zyz(alpha_deg: float, beta_deg: float, gamma_deg: float) -> np.ndarray:
    """Intrinsic Z-Y-Z Euler rotation matrix R (3x3 real orthogonal)."""
    a, b, g = math.radians(alpha_deg), math.radians(beta_deg), math.radians(gamma_deg)
    ca, sa = math.cos(a), math.sin(a)
    cb, sb = math.cos(b), math.sin(b)
    cg, sg = math.cos(g), math.sin(g)
    rz1 = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]])
    rz2 = np.array([[cg, -sg, 0.0], [sg, cg, 0.0], [0.0, 0.0, 1.0]])
    return rz1 @ ry @ rz2


class FullTensorDielectric(DielectricMaterial):
    """General 3x3 full-tensor anisotropic, gyrotropic, or bianisotropic medium under exp(+j*w*t).

    Stores real and imaginary parts of 3x3 eps_r, mu_r, and optional Pasteur chirality kappa
    (or explicit xi, zeta 3x3 tensors) as JSON-serializable nested lists.
    """

    name: str = "FullTensorDielectric"
    eps_real: list[list[float]] = Field(default_factory=lambda: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    eps_imag: list[list[float]] = Field(default_factory=lambda: [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    mu_real: list[list[float]] = Field(default_factory=lambda: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    mu_imag: list[list[float]] = Field(default_factory=lambda: [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    xi_real: list[list[float]] = Field(default_factory=lambda: [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    xi_imag: list[list[float]] = Field(default_factory=lambda: [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    zeta_real: list[list[float]] = Field(default_factory=lambda: [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    zeta_imag: list[list[float]] = Field(default_factory=lambda: [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

    @property
    def is_full_tensor(self) -> bool:
        return True

    def eps_matrix(self, freq_ghz: float) -> np.ndarray:
        return np.asarray(self.eps_real, dtype=np.float64) + 1j * np.asarray(self.eps_imag, dtype=np.float64)

    def mu_matrix(self, freq_ghz: float) -> np.ndarray:
        return np.asarray(self.mu_real, dtype=np.float64) + 1j * np.asarray(self.mu_imag, dtype=np.float64)

    def xi_matrix(self, freq_ghz: float) -> np.ndarray:
        return np.asarray(self.xi_real, dtype=np.float64) + 1j * np.asarray(self.xi_imag, dtype=np.float64)

    def zeta_matrix(self, freq_ghz: float) -> np.ndarray:
        return np.asarray(self.zeta_real, dtype=np.float64) + 1j * np.asarray(self.zeta_imag, dtype=np.float64)

    def eps_r(self, freq_ghz: float) -> complex:
        m = self.eps_matrix(freq_ghz)
        return complex(0.5 * (m[0, 0] + m[1, 1]))

    def eps_tensor(self, freq_ghz: float) -> tuple[complex, complex, complex]:
        m = self.eps_matrix(freq_ghz)
        return (complex(m[0, 0]), complex(m[1, 1]), complex(m[2, 2]))

    @classmethod
    def from_euler_angles(
        cls,
        name: str,
        er_x: float,
        er_y: float,
        er_z: float,
        *,
        alpha_deg: float = 0.0,
        beta_deg: float = 0.0,
        gamma_deg: float = 0.0,
        tan_d_x: float = 0.0,
        tan_d_y: float = 0.0,
        tan_d_z: float = 0.0,
    ) -> "FullTensorDielectric":
        """Construct a tilted uniaxial/biaxial crystal rotated by Z-Y-Z Euler angles."""
        diag = np.diag([
            complex(er_x, -er_x * tan_d_x),
            complex(er_y, -er_y * tan_d_y),
            complex(er_z, -er_z * tan_d_z),
        ])
        rot = _euler_rotation_zyz(alpha_deg, beta_deg, gamma_deg)
        eps_rot = rot @ diag @ rot.T
        return cls(name=name, eps_real=eps_rot.real.tolist(), eps_imag=eps_rot.imag.tolist())


class ChiralDielectric(DielectricMaterial):
    """Reciprocal isotropic Pasteur chiral slab under exp(+j*w*t):
    D = eps0*(eps_r*E - j*kappa*(eta0*H)),  B = mu0*(mu_r*H + j*kappa*(E/eta0))
    Eigen-refractive indices: n_+/- = sqrt(eps_r * mu_r) +/- kappa.
    """

    name: str = "ChiralMedium"
    er: float = Field(2.5, gt=0.0)
    tan_d: float = Field(0.0, ge=0.0)
    mu: float = Field(1.0, gt=0.0)
    tan_d_m: float = Field(0.0, ge=0.0)
    kappa: float = Field(0.1, description="Pasteur chirality parameter (real part)")
    kappa_imag: float = Field(0.0, description="Imaginary chirality (circular dichroism loss)")

    @property
    def is_full_tensor(self) -> bool:
        return True

    def eps_r(self, freq_ghz: float) -> complex:
        return complex(self.er, -self.er * self.tan_d)

    def mu_r(self, freq_ghz: float) -> complex:
        return complex(self.mu, -self.mu * self.tan_d_m)

    def xi_matrix(self, freq_ghz: float) -> np.ndarray:
        k_c = complex(self.kappa, -self.kappa_imag)
        return (-1j * k_c) * np.eye(3, dtype=np.complex128)

    def zeta_matrix(self, freq_ghz: float) -> np.ndarray:
        k_c = complex(self.kappa, -self.kappa_imag)
        return (+1j * k_c) * np.eye(3, dtype=np.complex128)


class MagnetizedInSb(DielectricMaterial):
    """Magneto-optical THz Indium Antimonide under static DC bias B0*z_hat (Faraday configuration).

    Gyrotropic permittivity tensor under exp(+j*w*t):
        [[eps_1, -j*eps_2, 0],
         [+j*eps_2, eps_1, 0],
         [0,        0,  eps_3]]
    where omega_c = e*B0 / m*. Produces nonreciprocal Faraday rotation and THz isolation.
    """

    name: str = "MagnetizedInSb"
    b0_tesla: float = Field(0.5, description="Static magnetic bias B0 along +z in Tesla")
    temperature_k: float = Field(300.0, gt=50.0, lt=700.0)
    eps_inf: float = 15.6
    gamma_rad_s: float = math.pi * 1e11
    m_eff_ratio: float = 0.015
    bandgap_ev: float = 0.26

    @property
    def is_full_tensor(self) -> bool:
        return True

    def carrier_density_m3(self) -> float:
        t = self.temperature_k
        return 5.76e20 * (t**1.5) * math.exp(-(self.bandgap_ev * Q_E) / (2.0 * K_B * t))

    def eps_matrix(self, freq_ghz: float) -> np.ndarray:
        w = ghz_to_omega(freq_ghz)
        n = self.carrier_density_m3()
        m_star = self.m_eff_ratio * M_E
        wp2 = (n * Q_E * Q_E) / (EPS0 * m_star)
        wc = (Q_E * self.b0_tesla) / m_star
        w_eff = complex(w, -self.gamma_rad_s)
        denom = w * (w_eff * w_eff - wc * wc)
        eps_1 = self.eps_inf - (wp2 * w_eff) / denom
        eps_2 = -(wp2 * wc) / denom
        eps_3 = self.eps_inf - wp2 / (w * w_eff)
        return np.array(
            [
                [eps_1, -1j * eps_2, 0.0j],
                [+1j * eps_2, eps_1, 0.0j],
                [0.0j, 0.0j, eps_3],
            ],
            dtype=np.complex128,
        )

    def eps_r(self, freq_ghz: float) -> complex:
        return complex(self.eps_matrix(freq_ghz)[0, 0])


# =============================================================================
# Conductive, Plasmonic & Tunable Surface/Bulk Models
# =============================================================================


class ConductorMaterial(BaseModel, ABC):
    """Base interface for metallic, resistive, graphene, VO2, and semiconductor patterned layers."""

    name: str

    @abstractmethod
    def surface_impedance(self, freq_ghz: float, thickness_m: float = 35e-6) -> complex:
        """Return complex sheet/surface impedance Z_s (Ohm/sq) under exp(+j*w*t)."""

    def surface_conductivity(self, freq_ghz: float, thickness_m: float = 35e-6) -> complex:
        zs = self.surface_impedance(freq_ghz, thickness_m=thickness_m)
        return complex(1e18, 0.0) if abs(zs) < 1e-18 else 1.0 / zs

    def conductivity_tensor(self, freq_ghz: float, thickness_m: float = 35e-6) -> np.ndarray:
        """Return 2x2 tangential surface conductivity tensor [[s_xx, s_xy], [s_yx, s_yy]] (S)."""
        s = self.surface_conductivity(freq_ghz, thickness_m=thickness_m)
        return np.array([[s, 0.0j], [0.0j, s]], dtype=np.complex128)

    @property
    def is_gyrotropic(self) -> bool:
        return False

    def bulk_eps_r(self, freq_ghz: float, thickness_m: float = 35e-6) -> complex:
        """Equivalent bulk complex relative permittivity for volumetric RCWA/FEM solvers."""
        w = ghz_to_omega(freq_ghz)
        sigma_s = self.surface_conductivity(freq_ghz, thickness_m=thickness_m)
        sigma_bulk = sigma_s / max(thickness_m, 1e-10)
        return 1.0 - 1j * sigma_bulk / (w * EPS0)


class PEC(ConductorMaterial):
    name: str = "PEC"

    def surface_impedance(self, freq_ghz: float, thickness_m: float = 35e-6) -> complex:
        return 0.0 + 0.0j


class ResistiveSheet(ConductorMaterial):
    """Constant or reactive ohmic sheet (e.g. Salisbury screen, ITO, resistive ink)."""

    name: str = "ResistiveSheet"
    r_sheet_ohm_sq: float = Field(376.730313668, ge=0.0)
    x_sheet_ohm_sq: float = 0.0

    def surface_impedance(self, freq_ghz: float, thickness_m: float = 35e-6) -> complex:
        return complex(self.r_sheet_ohm_sq, self.x_sheet_ohm_sq)


class LossyMetal(ConductorMaterial):
    """Finite-conductivity metal using exact finite-thickness diffusion transition:

    Z_s(w, t) = ((1 + j) / (sigma * delta)) * coth((1 + j) * t / delta)
    Smoothly bridges thin film (1 / (sigma * t)) and thick Leontovich ((1+j)*sqrt(w*mu0/(2*sigma))).
    """

    name: str = "LossyMetal"
    conductivity_s_m: float = Field(5.8e7, gt=0.0)

    def surface_impedance(self, freq_ghz: float, thickness_m: float = 35e-6) -> complex:
        w = ghz_to_omega(freq_ghz)
        delta = math.sqrt(2.0 / (w * MU0 * self.conductivity_s_m))
        z_inf = complex(1.0, 1.0) / (self.conductivity_s_m * delta)
        arg = complex(1.0, 1.0) * (thickness_m / delta)
        if arg.real > 25.0:
            return z_inf
        if arg.real < 1e-4:
            return complex(1.0 / (self.conductivity_s_m * max(thickness_m, 1e-12)), 0.0)
        coth = cmath.cosh(arg) / cmath.sinh(arg)
        return z_inf * coth

    def bulk_eps_r(self, freq_ghz: float, thickness_m: float = 35e-6) -> complex:
        w = ghz_to_omega(freq_ghz)
        return complex(1.0, -self.conductivity_s_m / (w * EPS0))


class DrudeMetal(ConductorMaterial):
    """Drude dispersive metal model for THz / IR / optical bands (e.g. Au, Ag, Cu):

    eps_r(w) = eps_inf - omega_p^2 / (w^2 - j * w * gamma)
    """

    name: str = "DrudeMetal"
    eps_inf: float = 1.0
    omega_p_rad_s: float = Field(1.37e16, gt=0.0)  # Default: Gold (~1.37e16 rad/s)
    gamma_rad_s: float = Field(4.05e13, gt=0.0)    # Default: Gold (~4.05e13 rad/s)

    def bulk_eps_r(self, freq_ghz: float, thickness_m: float = 200e-9) -> complex:
        w = ghz_to_omega(freq_ghz)
        return self.eps_inf - (self.omega_p_rad_s**2) / (w * w - 1j * w * self.gamma_rad_s)

    def bulk_conductivity(self, freq_ghz: float) -> complex:
        w = ghz_to_omega(freq_ghz)
        # sigma(w) = eps0 * omega_p^2 / (gamma + j*w) under exp(+j*w*t)
        return (EPS0 * self.omega_p_rad_s**2) / (self.gamma_rad_s + 1j * w)

    def surface_impedance(self, freq_ghz: float, thickness_m: float = 200e-9) -> complex:
        w = ghz_to_omega(freq_ghz)
        sigma = self.bulk_conductivity(freq_ghz)
        # Complex propagation constant inside metal: gamma_m = sqrt(j * w * mu0 * sigma)
        gamma_m = cmath.sqrt(1j * w * MU0 * sigma)
        if gamma_m.real < 0:
            gamma_m = -gamma_m
        z_inf = gamma_m / sigma
        arg = gamma_m * thickness_m
        if arg.real > 25.0:
            return z_inf
        if abs(arg) < 1e-4:
            return 1.0 / (sigma * max(thickness_m, 1e-12))
        return z_inf * (cmath.cosh(arg) / cmath.sinh(arg))


class GrapheneKubo(ConductorMaterial):
    """Monolayer graphene surface conductivity via the Kubo formula (Hanson 2008, exp(+j*w*t)).

    Includes both intraband (dominant in microwave/THz) and interband (high-THz/IR) contributions.
    """

    name: str = "Graphene"
    mu_c_ev: float = Field(0.5, ge=0.0, description="Chemical potential / Fermi level in eV")
    tau_ps: float = Field(0.5, gt=0.0, description="Electron relaxation time in picoseconds")
    temperature_k: float = Field(300.0, gt=0.0)
    include_interband: bool = True

    def surface_conductivity(self, freq_ghz: float, thickness_m: float = 1e-9) -> complex:
        w = ghz_to_omega(freq_ghz)
        tau = self.tau_ps * 1e-12
        mu_c_j = self.mu_c_ev * Q_E
        kbt = K_B * self.temperature_k
        gamma_s = 1.0 / tau  # Scattering rate 1/tau = 2*Gamma

        # Intraband conductivity (under exp(+j*w*t): Re > 0, Im < 0 => inductive)
        ratio = mu_c_j / kbt
        log_term = math.log(math.exp(-ratio) + 1.0) if ratio < 700 else 0.0
        sigma_intra = (Q_E**2 * kbt / (math.pi * HBAR**2 * (1j * w + gamma_s))) * (ratio + 2.0 * log_term)

        if not self.include_interband:
            return sigma_intra

        # Interband conductivity (closed-form high-mu_c / thermal broadened approximation, Hanson 2008)
        hw = HBAR * w
        two_mu = 2.0 * abs(mu_c_j)
        pref = (Q_E**2) / (4.0 * HBAR)
        re_inter = 0.5 + (1.0 / math.pi) * math.atan((hw - two_mu) / (2.0 * kbt))
        num = (hw + two_mu) ** 2
        den = (hw - two_mu) ** 2 + (2.0 * kbt) ** 2
        # Under exp(+j*w*t), below 2*mu_c interband is capacitive (Im(sigma) > 0)
        im_inter = (1.0 / (2.0 * math.pi)) * math.log(max(num, 1e-60) / max(den, 1e-60))
        sigma_inter = pref * complex(re_inter, im_inter)
        return sigma_intra + sigma_inter

    def surface_impedance(self, freq_ghz: float, thickness_m: float = 1e-9) -> complex:
        return 1.0 / self.surface_conductivity(freq_ghz, thickness_m=thickness_m)


class MagnetizedGraphene(ConductorMaterial):
    """Magnetically biased monolayer graphene with gyrotropic Hall conductivity tensor under exp(+j*w*t).

    Under perpendicular static bias B0*z_hat, cyclotron frequency omega_c = e*B0*v_F^2 / mu_c:
        sigma_xx = sigma_0 * (gamma_s + j*w) / ((gamma_s + j*w)^2 + omega_c^2)
        sigma_xy = sigma_0 * omega_c         / ((gamma_s + j*w)^2 + omega_c^2)
    Tensor: [[sigma_xx, sigma_xy], [-sigma_xy, sigma_xx]].
    """

    name: str = "MagnetizedGraphene"
    mu_c_ev: float = Field(0.5, gt=0.0, description="Chemical potential / Fermi level in eV")
    tau_ps: float = Field(0.5, gt=0.0, description="Electron relaxation time in picoseconds")
    b0_tesla: float = Field(1.0, description="Perpendicular static magnetic bias B0 in Tesla")
    temperature_k: float = Field(300.0, gt=0.0)
    v_fermi_m_s: float = Field(1.0e6, gt=0.0)

    @property
    def is_gyrotropic(self) -> bool:
        return abs(self.b0_tesla) > 1e-15

    def conductivity_tensor(self, freq_ghz: float, thickness_m: float = 1e-9) -> np.ndarray:
        w = ghz_to_omega(freq_ghz)
        gamma_s = 1.0 / (self.tau_ps * 1e-12)
        mu_c_j = self.mu_c_ev * Q_E
        kbt = K_B * self.temperature_k
        ratio = mu_c_j / kbt
        log_term = math.log(math.exp(-ratio) + 1.0) if ratio < 700 else 0.0
        sigma_0 = (Q_E**2 * kbt / (math.pi * HBAR**2)) * (ratio + 2.0 * log_term)
        wc = (Q_E * self.b0_tesla * (self.v_fermi_m_s**2)) / mu_c_j
        s_jw = complex(gamma_s, w)
        denom = s_jw * s_jw + wc * wc
        s_xx = sigma_0 * s_jw / denom
        s_xy = sigma_0 * wc / denom
        return np.array([[s_xx, s_xy], [-s_xy, s_xx]], dtype=np.complex128)

    def surface_conductivity(self, freq_ghz: float, thickness_m: float = 1e-9) -> complex:
        return complex(self.conductivity_tensor(freq_ghz, thickness_m=thickness_m)[0, 0])

    def surface_impedance(self, freq_ghz: float, thickness_m: float = 1e-9) -> complex:
        return 1.0 / self.surface_conductivity(freq_ghz, thickness_m=thickness_m)


class VO2Model(ConductorMaterial):
    """Vanadium Dioxide (VO2) THz phase-change Drude model (insulator ~10 S/m to metal ~2e5 S/m)."""

    name: str = "VO2"
    conductivity_s_m: float = Field(2.0e5, gt=0.0)
    eps_inf: float = 12.0
    gamma_rad_s: float = 5.75e13
    sigma_ref_s_m: float = 3.0e5
    omega_p_ref_rad_s: float = 1.4e15

    def bulk_eps_r(self, freq_ghz: float, thickness_m: float = 200e-9) -> complex:
        w = ghz_to_omega(freq_ghz)
        wp2 = (self.conductivity_s_m / self.sigma_ref_s_m) * (self.omega_p_ref_rad_s**2)
        return self.eps_inf - wp2 / (w * w - 1j * w * self.gamma_rad_s)

    def surface_impedance(self, freq_ghz: float, thickness_m: float = 200e-9) -> complex:
        w = ghz_to_omega(freq_ghz)
        eps = self.bulk_eps_r(freq_ghz, thickness_m=thickness_m)
        # Effective sheet conductivity including displacement contrast: j*w*eps0*(eps - 1)
        sigma_eff = 1j * w * EPS0 * (eps - 1.0)
        return 1.0 / (sigma_eff * max(thickness_m, 1e-10))


class InSbModel(ConductorMaterial):
    """Thermally tunable Indium Antimonide (InSb) THz semiconductor Drude model."""

    name: str = "InSb"
    temperature_k: float = Field(300.0, gt=50.0, lt=700.0)
    eps_inf: float = 15.6
    gamma_rad_s: float = math.pi * 1e11
    m_eff_ratio: float = 0.015
    bandgap_ev: float = 0.26

    def carrier_density_m3(self) -> float:
        t = self.temperature_k
        return 5.76e20 * (t**1.5) * math.exp(-(self.bandgap_ev * Q_E) / (2.0 * K_B * t))

    def bulk_eps_r(self, freq_ghz: float, thickness_m: float = 5e-6) -> complex:
        w = ghz_to_omega(freq_ghz)
        n = self.carrier_density_m3()
        wp2 = (n * Q_E * Q_E) / (EPS0 * self.m_eff_ratio * M_E)
        return self.eps_inf - wp2 / (w * w - 1j * w * self.gamma_rad_s)

    def surface_impedance(self, freq_ghz: float, thickness_m: float = 5e-6) -> complex:
        w = ghz_to_omega(freq_ghz)
        eps = self.bulk_eps_r(freq_ghz, thickness_m=thickness_m)
        sigma_eff = 1j * w * EPS0 * (eps - 1.0)
        return 1.0 / (sigma_eff * max(thickness_m, 1e-10))


# =============================================================================
# Lumped Circuit Elements (SMD Resistors, RLC, PIN Diodes, Varactors)
# =============================================================================


class LumpedLoad(BaseModel):
    """Linearized small-signal lumped element attached across a delta-gap RWG edge."""

    name: str = "LumpedRLC"
    topology: Literal["series", "parallel"] = "series"
    r_ohm: float = Field(100.0, ge=0.0)
    l_nh: float = Field(0.0, ge=0.0)
    c_pf: Optional[float] = Field(None, gt=0.0)  # None => no series capacitor (short) / no parallel cap (open)

    def impedance(self, freq_ghz: float) -> complex:
        w = ghz_to_omega(freq_ghz)
        z_r = complex(self.r_ohm, 0.0)
        z_l = complex(0.0, w * self.l_nh * 1e-9) if self.l_nh > 0 else 0.0j
        if self.topology == "series":
            z_c = complex(0.0, -1.0 / (w * self.c_pf * 1e-12)) if self.c_pf is not None else 0.0j
            return z_r + z_l + z_c

        # Parallel R || L || C
        y_tot = (1.0 / z_r if self.r_ohm > 0 else 1e12) + 0.0j
        if self.l_nh > 0:
            y_tot += 1.0 / z_l
        if self.c_pf is not None:
            y_tot += 1j * w * self.c_pf * 1e-12
        return 1.0 / y_tot

    @classmethod
    def pin_diode_on(cls, r_on_ohm: float = 2.0, l_pkg_nh: float = 0.4) -> "LumpedLoad":
        return cls(name="PIN_ON", topology="series", r_ohm=r_on_ohm, l_nh=l_pkg_nh, c_pf=None)

    @classmethod
    def pin_diode_off(cls, r_off_ohm: float = 5.0, l_pkg_nh: float = 0.4, c_off_pf: float = 0.05) -> "LumpedLoad":
        return cls(name="PIN_OFF", topology="series", r_ohm=r_off_ohm, l_nh=l_pkg_nh, c_pf=c_off_pf)

    @classmethod
    def varactor(cls, c_pf: float, r_s_ohm: float = 1.5, l_pkg_nh: float = 0.4) -> "LumpedLoad":
        return cls(name=f"Varactor_{c_pf:.3g}pF", topology="series", r_ohm=r_s_ohm, l_nh=l_pkg_nh, c_pf=c_pf)


# =============================================================================
# Built-In Standard Material Presets
# =============================================================================


def get_standard_dielectric(name: str) -> DielectricMaterial:
    key = name.strip().lower().replace("-", "").replace(" ", "")
    library: dict[str, DielectricMaterial] = {
        "air": ConstantDielectric(name="Air", er=1.0, tan_d=0.0),
        "vacuum": ConstantDielectric(name="Vacuum", er=1.0, tan_d=0.0),
        "fr4": ConstantDielectric(name="FR-4", er=4.3, tan_d=0.025),
        "fr4causal": DjordjevicSarkarDielectric(name="FR-4 (Djordjevic-Sarkar)", er_ref=4.3, tan_d_ref=0.025, f_ref_ghz=10.0),
        "fr4lossless": ConstantDielectric(name="FR-4 (Lossless)", er=4.3, tan_d=0.0),
        "rogers5880": ConstantDielectric(name="Rogers RT5880", er=2.2, tan_d=0.0009),
        "ro4350b": ConstantDielectric(name="Rogers RO4350B", er=3.66, tan_d=0.0037),
        "f4b": ConstantDielectric(name="F4B", er=2.65, tan_d=0.002),
        "polyimide": ConstantDielectric(name="Polyimide", er=3.5, tan_d=0.027),
        "sio2": ConstantDielectric(name="SiO2", er=3.9, tan_d=0.002),
        "topas": ConstantDielectric(name="Topas", er=2.35, tan_d=0.001),
    }
    if key not in library:
        raise ValueError(f"Unknown dielectric {name!r}. Available: {', '.join(sorted(library))}")
    return library[key]


def get_standard_conductor(name: str) -> ConductorMaterial:
    key = name.strip().lower().replace("-", "").replace(" ", "")
    library: dict[str, ConductorMaterial] = {
        "pec": PEC(),
        "copper": LossyMetal(name="Copper", conductivity_s_m=5.8e7),
        "gold": LossyMetal(name="Gold", conductivity_s_m=4.56e7),
        "silver": LossyMetal(name="Silver", conductivity_s_m=6.3e7),
        "aluminum": LossyMetal(name="Aluminum", conductivity_s_m=3.56e7),
        "golddrude": DrudeMetal(name="Gold (Drude)", eps_inf=1.0, omega_p_rad_s=1.37e16, gamma_rad_s=4.05e13),
        "copperdrude": DrudeMetal(name="Copper (Drude)", eps_inf=1.0, omega_p_rad_s=1.12e16, gamma_rad_s=1.38e13),
        "salisbury": ResistiveSheet(name="Salisbury 376.73 Ohm/sq", r_sheet_ohm_sq=376.730313668),
        "graphene": GrapheneKubo(mu_c_ev=0.5, tau_ps=0.5, temperature_k=300.0),
        "vo2metal": VO2Model(name="VO2 (Metallic)", conductivity_s_m=2.0e5),
        "vo2insulator": VO2Model(name="VO2 (Insulating)", conductivity_s_m=20.0),
        "insb": InSbModel(name="InSb (300K)", temperature_k=300.0),
    }
    if key not in library:
        raise ValueError(f"Unknown conductor {name!r}. Available: {', '.join(sorted(library))}")
    return library[key]
