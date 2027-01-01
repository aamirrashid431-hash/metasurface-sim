"""Pluggable multi-paradigm solver backend registry for `metasurface-sim` v2.0.

All native MIT solvers, permissive Apache-2.0 adapters (AWS Palace), and strictly isolated
GPL subprocess bridges (openEMS EC-FDTD, Meep FDTD) register automatically into `BACKEND_REGISTRY`.
"""

from __future__ import annotations

from metasurface_sim.backends.base import (
    BACKEND_REGISTRY,
    BackendCapabilities,
    BackendLicense,
    BackendRegistry,
    ComputeDevice,
    ConventionBridge,
    GateCheckResult,
    SolverBackend,
    SolverParadigm,
    TimeHarmonicConvention,
    detect_compute_hardware,
    resolve_device,
    run_backend_analytical_gate,
)
from metasurface_sim.backends.meep_fdtd import (
    MeepFDTDBackend,
    export_meep_script,
    parse_meep_result_json,
)
from metasurface_sim.backends.native import (
    ApertureMFIEBackend,
    BerremanTMMBackend,
    NGSolveFEMBackend,
    RCWABackend,
    RWGMomBackend,
    SlotMFIEBackend,
)
from metasurface_sim.backends.openems_fdtd import (
    OpenEMSFDTDBackend,
    export_openems_script,
    parse_openems_result_json,
)
from metasurface_sim.backends.palace_fem import (
    PalaceFEMBackend,
    export_palace_project,
    parse_palace_floquet_csv,
)


def _register_default_backends() -> None:
    for backend in (
        RWGMomBackend(),
        ApertureMFIEBackend(),
        SlotMFIEBackend(),
        RCWABackend(),
        BerremanTMMBackend(),
        NGSolveFEMBackend(),
        PalaceFEMBackend(),
        OpenEMSFDTDBackend(),
        MeepFDTDBackend(),
    ):
        BACKEND_REGISTRY.register(backend, overwrite=True)


_register_default_backends()

__all__ = [
    "BACKEND_REGISTRY",
    "BackendCapabilities",
    "BackendLicense",
    "BackendRegistry",
    "ComputeDevice",
    "ConventionBridge",
    "GateCheckResult",
    "SolverBackend",
    "SolverParadigm",
    "TimeHarmonicConvention",
    "detect_compute_hardware",
    "resolve_device",
    "run_backend_analytical_gate",
    "RWGMomBackend",
    "SlotMFIEBackend",
    "RCWABackend",
    "BerremanTMMBackend",
    "NGSolveFEMBackend",
    "PalaceFEMBackend",
    "OpenEMSFDTDBackend",
    "MeepFDTDBackend",
    "export_palace_project",
    "parse_palace_floquet_csv",
    "export_openems_script",
    "parse_openems_result_json",
    "export_meep_script",
    "parse_meep_result_json",
]
