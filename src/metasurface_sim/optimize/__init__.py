"""Metasurface Inverse Design Studio: fabrication filters, objectives, parametric shape & adjoint topology optimization."""

from metasurface_sim.optimize.engine import (
    FabricationRobustnessReport,
    ShapeOptimizationResult,
    TopologyOptimizationResult,
    evaluate_adjoint_sheet_loss_and_grad,
    optimize_freeform_topology,
    optimize_parametric_shape,
)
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
from metasurface_sim.optimize.objectives import (
    ObjectiveFn,
    broadband_absorption_objective,
    pcr_objective,
    phase_amplitude_objective,
)

__all__ = [
    "SymmetryMode",
    "conic_filter_kernel",
    "apply_periodic_filter",
    "apply_periodic_filter_vjp",
    "enforce_symmetry",
    "enforce_symmetry_vjp",
    "heaviside_projection",
    "heaviside_projection_grad",
    "binarization_metric",
    "erosion_dilation_triplet",
    "density_to_shapely_geometry",
    "ObjectiveFn",
    "broadband_absorption_objective",
    "pcr_objective",
    "phase_amplitude_objective",
    "ShapeOptimizationResult",
    "FabricationRobustnessReport",
    "TopologyOptimizationResult",
    "evaluate_adjoint_sheet_loss_and_grad",
    "optimize_parametric_shape",
    "optimize_freeform_topology",
]
