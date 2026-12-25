"""Fundamental SI physical constants and unit conversions (exp(+j*omega*t) convention)."""

from __future__ import annotations

import math

C0 = 299_792_458.0                  # Speed of light in vacuum (m/s)
MU0 = 4.0 * math.pi * 1e-7          # Vacuum permeability (H/m)
EPS0 = 1.0 / (MU0 * C0 * C0)        # Vacuum permittivity (F/m)
ETA0 = math.sqrt(MU0 / EPS0)        # Free-space intrinsic impedance (~376.730313668 Ohm)
Y0 = 1.0 / ETA0                     # Free-space admittance (S)

Q_E = 1.602176634e-19               # Elementary charge (C)
HBAR = 1.054571817e-34              # Reduced Planck constant (J*s)
K_B = 1.380649e-23                  # Boltzmann constant (J/K)
M_E = 9.1093837015e-31              # Electron rest mass (kg)


def ghz_to_hz(freq_ghz: float) -> float:
    return freq_ghz * 1e9


def ghz_to_omega(freq_ghz: float) -> float:
    return 2.0 * math.pi * freq_ghz * 1e9


def ghz_to_k0(freq_ghz: float) -> float:
    return 2.0 * math.pi * freq_ghz * 1e9 / C0


def ghz_to_wavelength_m(freq_ghz: float) -> float:
    return C0 / (freq_ghz * 1e9)
