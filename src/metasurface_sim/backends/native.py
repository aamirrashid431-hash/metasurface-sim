"""Native MIT core & optional LGPL FEM backend wrappers for `metasurface-sim`."""

from __future__ import annotations

from typing import Any

import numpy as np

from metasurface_sim.backends.base import (
    BackendCapabilities,
    ComputeDevice,
    SolverBackend,
    resolve_device,
)
from metasurface_sim.geometry.cad import MetasurfaceStack
from metasurface_sim.solvers.rwg_mom import SimulationResult


class RWGMomBackend(SolverBackend):
    """Native Conformal Periodic RWG EFIE-MoM backend (Numba JIT + BLAS ZGEMM)."""

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="rwg_mom",
            paradigm="mom_ie",
            license="MIT",
            isolated_subprocess=False,
            time_convention="exp_plus_jwt",
            supports_gpu=False,
            supports_oblique=True,
            supports_anisotropic=False,
            supports_gyrotropic=False,
            supports_skewed_lattice=True,
            supports_lumped_ports=True,
            supports_volumetric_3d=False,
            supports_time_domain=False,
            supports_slot_mfie=False,
            description="Conformal Periodic RWG EFIE-MoM with delta-gap lumped ports, vias & Bravais lattices.",
        )

    def is_available(self) -> bool:
        return True

    def version(self) -> str | None:
        return "2.0.0-native"

    def solve(
        self,
        stack: MetasurfaceStack,
        freqs_ghz: np.ndarray | list[float],
        *,
        theta_deg: float = 0.0,
        phi_deg: float = 0.0,
        device: ComputeDevice = "auto",
        **kwargs: Any,
    ) -> SimulationResult:
        from metasurface_sim.solvers.rwg_mom import solve_rwg_mom

        resolve_device(device, supports_gpu=False)
        return solve_rwg_mom(stack, freqs_ghz, theta_deg=theta_deg, phi_deg=phi_deg, **kwargs)


class SlotMFIEBackend(SolverBackend):
    """Native Dual Slot / Aperture MFIE-MoM backend for Babinet complementary metasurfaces."""

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="slot_mfie",
            paradigm="mom_ie",
            license="MIT",
            isolated_subprocess=False,
            time_convention="exp_plus_jwt",
            supports_gpu=False,
            supports_oblique=True,
            supports_anisotropic=False,
            supports_gyrotropic=False,
            supports_skewed_lattice=True,
            supports_lumped_ports=False,
            supports_volumetric_3d=False,
            supports_time_domain=False,
            supports_slot_mfie=True,
            description="Dual Slot MFIE-MoM expanding magnetic currents strictly over perforated PEC apertures.",
        )

    def is_available(self) -> bool:
        return True

    def version(self) -> str | None:
        return "2.0.0-native"

    def solve(
        self,
        stack: MetasurfaceStack,
        freqs_ghz: np.ndarray | list[float],
        *,
        theta_deg: float = 0.0,
        phi_deg: float = 0.0,
        device: ComputeDevice = "auto",
        **kwargs: Any,
    ) -> SimulationResult:
        from metasurface_sim.solvers.slot_mfie import solve_slot_mfie

        resolve_device(device, supports_gpu=False)
        return solve_slot_mfie(stack, freqs_ghz, theta_deg=theta_deg, phi_deg=phi_deg, **kwargs)


class ApertureMFIEBackend(SolverBackend):
    """Native v1.1.0 Aperture Periodic MFIE-MoM backend (`solve_aperture_mfie`)."""

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="aperture_mfie",
            paradigm="mom_ie",
            license="MIT",
            isolated_subprocess=False,
            time_convention="exp_plus_jwt",
            supports_gpu=False,
            supports_oblique=True,
            supports_anisotropic=False,
            supports_gyrotropic=False,
            supports_skewed_lattice=False,
            supports_lumped_ports=False,
            supports_volumetric_3d=False,
            supports_time_domain=False,
            supports_slot_mfie=True,
            description="Aperture Periodic MFIE-MoM meshing open slots of perforated conducting screens.",
        )

    def is_available(self) -> bool:
        return True

    def version(self) -> str | None:
        return "2.0.0-native"

    def solve(
        self,
        stack: MetasurfaceStack,
        freqs_ghz: np.ndarray | list[float],
        *,
        theta_deg: float = 0.0,
        phi_deg: float = 0.0,
        device: ComputeDevice = "auto",
        **kwargs: Any,
    ) -> SimulationResult:
        from metasurface_sim.solvers.aperture_mfie import solve_aperture_mfie

        resolve_device(device, supports_gpu=False)
        return solve_aperture_mfie(stack, freqs_ghz, theta_deg=theta_deg, phi_deg=phi_deg, **kwargs)


class RCWABackend(SolverBackend):
    """Native Enhanced 2D / Anisotropic Li-Factorized RCWA backend."""

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="rcwa",
            paradigm="rcwa_fmm",
            license="MIT",
            isolated_subprocess=False,
            time_convention="exp_plus_jwt",
            supports_gpu=False,
            supports_oblique=True,
            supports_anisotropic=True,
            supports_gyrotropic=False,
            supports_skewed_lattice=False,
            supports_lumped_ports=False,
            supports_volumetric_3d=True,
            supports_time_domain=False,
            supports_slot_mfie=False,
            description="2D Li-factorized RCWA with diagonal anisotropy, dielectric inclusions & Redheffer S-matrix.",
        )

    def is_available(self) -> bool:
        return True

    def version(self) -> str | None:
        return "2.0.0-native"

    def solve(
        self,
        stack: MetasurfaceStack,
        freqs_ghz: np.ndarray | list[float],
        *,
        theta_deg: float = 0.0,
        phi_deg: float = 0.0,
        device: ComputeDevice = "auto",
        **kwargs: Any,
    ) -> SimulationResult:
        from metasurface_sim.solvers.rcwa import solve_rcwa

        resolve_device(device, supports_gpu=False)
        return solve_rcwa(stack, freqs_ghz, theta_deg=theta_deg, phi_deg=phi_deg, **kwargs)


class BerremanTMMBackend(SolverBackend):
    """Native Exact Berreman 4x4 Full-Tensor Anisotropic, Gyrotropic & Chiral TMM backend."""

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="berreman_tmm",
            paradigm="tmm",
            license="MIT",
            isolated_subprocess=False,
            time_convention="exp_plus_jwt",
            supports_gpu=False,
            supports_oblique=True,
            supports_anisotropic=True,
            supports_gyrotropic=True,
            supports_skewed_lattice=True,
            supports_lumped_ports=False,
            supports_volumetric_3d=False,
            supports_time_domain=False,
            supports_slot_mfie=False,
            description="Exact 4x4 Berreman S-matrix TMM for 3x3 anisotropic, gyrotropic, magnetized graphene & chiral media.",
        )

    def is_available(self) -> bool:
        return True

    def version(self) -> str | None:
        return "2.0.0-native"

    def solve(
        self,
        stack: MetasurfaceStack,
        freqs_ghz: np.ndarray | list[float],
        *,
        theta_deg: float = 0.0,
        phi_deg: float = 0.0,
        device: ComputeDevice = "auto",
        **kwargs: Any,
    ) -> SimulationResult:
        from metasurface_sim.solvers.berreman_tmm import solve_berreman_tmm

        resolve_device(device, supports_gpu=False)
        return solve_berreman_tmm(stack, freqs_ghz, theta_deg=theta_deg, phi_deg=phi_deg, **kwargs)


class NGSolveFEMBackend(SolverBackend):
    """Optional 3D Periodic H(curl) NGSolve FEM backend (`pip install metasurface-sim[fem]`)."""

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="fem_ngsolve",
            paradigm="fem",
            license="LGPL",
            isolated_subprocess=False,
            time_convention="exp_plus_jwt",
            supports_gpu=False,
            supports_oblique=True,
            supports_anisotropic=True,
            supports_gyrotropic=False,
            supports_skewed_lattice=False,
            supports_lumped_ports=False,
            supports_volumetric_3d=True,
            supports_time_domain=False,
            supports_slot_mfie=False,
            description="3D Periodic H(curl) Nedelec FEM via NGSolve (optional dynamic LGPL extra).",
        )

    def is_available(self) -> bool:
        from metasurface_sim.solvers.fem_ngsolve import HAS_NGSOLVE

        return bool(HAS_NGSOLVE)

    def version(self) -> str | None:
        if not self.is_available():
            return None
        try:
            import ngsolve

            return str(getattr(ngsolve, "__version__", "installed"))
        except Exception:
            return "installed"

    def solve(
        self,
        stack: MetasurfaceStack,
        freqs_ghz: np.ndarray | list[float],
        *,
        theta_deg: float = 0.0,
        phi_deg: float = 0.0,
        device: ComputeDevice = "auto",
        **kwargs: Any,
    ) -> SimulationResult:
        from metasurface_sim.solvers.fem_ngsolve import solve_fem_ngsolve

        resolve_device(device, supports_gpu=False)
        return solve_fem_ngsolve(stack, freqs_ghz, theta_deg=theta_deg, phi_deg=phi_deg, **kwargs)
