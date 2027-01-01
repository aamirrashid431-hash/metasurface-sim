"""Meta-atom phase-amplitude lookup library for finite-aperture metalenses, reflectarrays & RIS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

import numpy as np

from metasurface_sim.backends import BACKEND_REGISTRY
from metasurface_sim.backends.base import ComputeDevice
from metasurface_sim.geometry.cad import MetasurfaceStack


@dataclass
class MetaAtomLibrary:
    """Indexed unit-cell complex scattering library for synthesizing finite-aperture metasurfaces."""

    param_name: str
    param_values: np.ndarray
    freq_ghz: float
    channel: str
    complex_response: np.ndarray  # (N_atoms,) complex S-parameter (r_xx, t_xx, etc.)
    period_x_m: float
    period_y_m: float

    @property
    def amplitudes(self) -> np.ndarray:
        return np.abs(self.complex_response)

    @property
    def phases_rad(self) -> np.ndarray:
        return np.angle(self.complex_response)

    @property
    def phase_coverage_deg(self) -> float:
        """Continuous unwrapped phase span covered by the library (degrees)."""
        unwrapped = np.unwrap(self.phases_rad)
        return float(np.degrees(np.max(unwrapped) - np.min(unwrapped)))

    def synthesize_aperture_field(
        self,
        target_phase_rad: np.ndarray,
        *,
        quantize_bits: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Map a 2D target phase map (Nx, Ny) onto the closest library meta-atoms.

        If `quantize_bits` is set (e.g. 1-bit or 2-bit digital coding RIS), first quantizes
        `target_phase_rad` to `2**quantize_bits` uniform discrete phase states.

        Returns
        -------
        (aperture_complex_field, atom_indices) : both shape (Nx, Ny).
        """
        phi_t = np.asarray(target_phase_rad, dtype=np.float64)
        if quantize_bits is not None:
            n_states = 2 ** int(quantize_bits)
            step = 2.0 * np.pi / n_states
            phi_t = np.round(phi_t / step) * step

        # Match on unit-circle phase distance (and prefer higher amplitude on ties)
        target_unit = np.exp(1j * phi_t)
        lib_unit = np.exp(1j * self.phases_rad)
        # Distance |exp(j*phi_lib) - exp(j*phi_target)|^2 = 2 - 2*cos(dphi)
        dist = np.abs(target_unit[..., None] - lib_unit[None, None, :])
        idx = np.argmin(dist, axis=-1)
        field_2d = self.complex_response[idx]
        return field_2d, idx


def build_meta_atom_library(
    param_name: str,
    param_values: np.ndarray | list[float],
    stack_builder: Callable[[float], MetasurfaceStack],
    freq_ghz: float,
    *,
    channel: Literal["r_xx", "r_yy", "r_xy", "t_xx", "t_yy"] = "r_xx",
    solver: str = "rwg_mom",
    theta_deg: float = 0.0,
    phi_deg: float = 0.0,
    device: ComputeDevice = "auto",
    solver_kwargs: dict[str, Any] | None = None,
) -> MetaAtomLibrary:
    """Sweep a single-parameter unit cell across `param_values` to build a `MetaAtomLibrary`."""
    vals = np.asarray(param_values, dtype=np.float64)
    backend = BACKEND_REGISTRY.get(solver)
    kw = dict(solver_kwargs or {})
    resp = np.zeros(vals.shape[0], dtype=np.complex128)
    px = py = 0.0

    for i, v in enumerate(vals):
        stk = stack_builder(float(v))
        if i == 0:
            px, py = stk.period_x_m, stk.period_y_m
        res = backend.solve(stk, [freq_ghz], theta_deg=theta_deg, phi_deg=phi_deg, device=device, **kw)
        resp[i] = complex(getattr(res, channel)[0])

    return MetaAtomLibrary(
        param_name=param_name,
        param_values=vals,
        freq_ghz=float(freq_ghz),
        channel=channel,
        complex_response=resp,
        period_x_m=px,
        period_y_m=py,
    )
