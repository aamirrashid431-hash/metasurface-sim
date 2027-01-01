"""Finite-Aperture Metasurface, GSTC, Metalens, Reflectarray & RIS Engineering Module."""

from metasurface_sim.aperture.gstc import (
    GSTCSusceptibilities,
    extract_gstc_from_result,
    extract_gstc_susceptibilities,
    synthesize_gstc_rt,
)
from metasurface_sim.aperture.library import MetaAtomLibrary, build_meta_atom_library
from metasurface_sim.aperture.propagator import (
    FarFieldPatternReport,
    FocalPlaneReport,
    aperture_grid,
    beam_steering_phase,
    coding_checkerboard_phase,
    compute_farfield_pattern,
    hyperbolic_metalens_phase,
    oam_vortex_phase,
    propagate_angular_spectrum,
)

__all__ = [
    "GSTCSusceptibilities",
    "extract_gstc_susceptibilities",
    "extract_gstc_from_result",
    "synthesize_gstc_rt",
    "MetaAtomLibrary",
    "build_meta_atom_library",
    "FocalPlaneReport",
    "FarFieldPatternReport",
    "aperture_grid",
    "hyperbolic_metalens_phase",
    "beam_steering_phase",
    "oam_vortex_phase",
    "coding_checkerboard_phase",
    "propagate_angular_spectrum",
    "compute_farfield_pattern",
]
