"""CAD geometry I/O (DXF, GDSII, SVG), Figure 1 image tracer, and CST/HFSS exporters."""

from metasurface_sim.io.cad_io import (
    HAS_EZDXF,
    HAS_GDSTK,
    export_dxf,
    export_gds,
    export_svg,
    load_dxf_geometry,
    load_gds_geometry,
    load_svg_geometry,
)
from metasurface_sim.io.eda_export import export_cst_vba, export_hfss_pyaedt
from metasurface_sim.io.image_tracer import (
    SymmetryAnalysis,
    TracedGeometryResult,
    analyze_geometry_symmetry,
    trace_unit_cell_image,
)

__all__ = [
    "HAS_EZDXF",
    "HAS_GDSTK",
    "load_dxf_geometry",
    "export_dxf",
    "load_gds_geometry",
    "export_gds",
    "load_svg_geometry",
    "export_svg",
    "SymmetryAnalysis",
    "TracedGeometryResult",
    "analyze_geometry_symmetry",
    "trace_unit_cell_image",
    "export_cst_vba",
    "export_hfss_pyaedt",
]
