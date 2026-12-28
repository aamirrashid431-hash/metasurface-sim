"""Electromagnetic periodic metasurface solvers (RWG EFIE-MoM, Aperture MFIE-MoM, 2D/Anisotropic RCWA, 3D NGSolve FEM)."""

from metasurface_sim.solvers.aperture_mfie import solve_aperture_mfie
from metasurface_sim.solvers.fem_ngsolve import HAS_NGSOLVE, solve_fem_ngsolve
from metasurface_sim.solvers.multilayer_green import (
    MultilayerSpectralData,
    analytical_fresnel_slab,
    compute_multilayer_greens,
    passive_kz,
)
from metasurface_sim.solvers.rcwa import solve_rcwa
from metasurface_sim.solvers.rwg_mom import (
    SimulationResult,
    build_floquet_indices,
    build_rwg_gram_matrix,
    compute_rwg_fourier_matrices,
    solve_rwg_mom,
)

__all__ = [
    "HAS_NGSOLVE",
    "MultilayerSpectralData",
    "analytical_fresnel_slab",
    "compute_multilayer_greens",
    "passive_kz",
    "SimulationResult",
    "build_floquet_indices",
    "build_rwg_gram_matrix",
    "compute_rwg_fourier_matrices",
    "solve_rwg_mom",
    "solve_aperture_mfie",
    "solve_rcwa",
    "solve_fem_ngsolve",
]
