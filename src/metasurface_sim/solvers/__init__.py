"""Electromagnetic periodic metasurface solvers (RWG EFIE-MoM, Aperture/Slot MFIE, Ewald, Berreman 4x4 TMM, Li-RCWA, 3D NGSolve FEM)."""

from metasurface_sim.solvers.aperture_mfie import solve_aperture_mfie
from metasurface_sim.solvers.berreman_tmm import solve_berreman_tmm
from metasurface_sim.solvers.ewald import (
    ewald_periodic_greens_2d,
    ewald_spectral_cutoff_estimate,
    optimal_ewald_parameter,
)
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
from metasurface_sim.solvers.slot_mfie import solve_slot_mfie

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
    "solve_slot_mfie",
    "solve_rcwa",
    "solve_berreman_tmm",
    "solve_fem_ngsolve",
    "ewald_periodic_greens_2d",
    "optimal_ewald_parameter",
    "ewald_spectral_cutoff_estimate",
]
