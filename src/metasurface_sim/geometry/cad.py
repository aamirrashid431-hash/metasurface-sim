"""Declarative Shapely-backed parametric CAD API for multilayer periodic metasurfaces.

All internal coordinates are in meters (SI). Convenience constructors accept mm or um
via `mm(...)` and `um(...)` helpers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Optional

from shapely import affinity
from shapely.geometry import Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from metasurface_sim.materials import (
    PEC,
    ConductorMaterial,
    DielectricMaterial,
    LumpedLoad,
)


# Unit helpers (convert to SI meters)
def mm(val: float) -> float:
    return val * 1e-3


def um(val: float) -> float:
    return val * 1e-6


def nm(val: float) -> float:
    return val * 1e-9


# =============================================================================
# Parametric 2D Geometry Primitives (return Shapely geometries in meters)
# =============================================================================


def rect(cx: float, cy: float, wx: float, wy: float, angle_deg: float = 0.0) -> Polygon:
    """Centered rectangle of size (wx, wy), optionally rotated counter-clockwise by angle_deg."""
    poly = box(cx - 0.5 * wx, cy - 0.5 * wy, cx + 0.5 * wx, cy + 0.5 * wy)
    if abs(angle_deg) > 1e-12:
        poly = affinity.rotate(poly, angle_deg, origin=(cx, cy))
    return poly


def circle(cx: float, cy: float, radius: float, n_seg: int = 48) -> Polygon:
    """Conformal circular disk approximated by n_seg polygon segments."""
    quad_segs = max(4, n_seg // 4)
    return Point(cx, cy).buffer(radius, quad_segs=quad_segs)


def ring(cx: float, cy: float, r_outer: float, r_inner: float, n_seg: int = 48) -> BaseGeometry:
    """Circular ring (annulus) with outer radius r_outer and inner radius r_inner."""
    if r_inner >= r_outer or r_inner <= 0:
        raise ValueError("Requires 0 < r_inner < r_outer.")
    return circle(cx, cy, r_outer, n_seg=n_seg).difference(circle(cx, cy, r_inner, n_seg=n_seg))


def square_ring(
    cx: float, cy: float, w_outer: float, w_inner: float, angle_deg: float = 0.0
) -> BaseGeometry:
    """Square metallic loop with outer side w_outer and inner cutout w_inner."""
    if w_inner >= w_outer or w_inner <= 0:
        raise ValueError("Requires 0 < w_inner < w_outer.")
    outer = rect(cx, cy, w_outer, w_outer, angle_deg=0.0)
    inner = rect(cx, cy, w_inner, w_inner, angle_deg=0.0)
    loop = outer.difference(inner)
    if abs(angle_deg) > 1e-12:
        loop = affinity.rotate(loop, angle_deg, origin=(cx, cy))
    return loop


def split_ring(
    cx: float,
    cy: float,
    w_outer: float,
    w_inner: float,
    gap_width: float,
    gap_side: str = "top",
    gap_offset: float = 0.0,
    angle_deg: float = 0.0,
) -> BaseGeometry:
    """Square split-ring resonator with configurable gap side ('top','bottom','left','right') and offset."""
    loop = square_ring(cx, cy, w_outer, w_inner, angle_deg=0.0)
    arm_w = 0.5 * (w_outer - w_inner)
    cut_depth = arm_w * 2.2
    mid_r = 0.5 * (w_outer + w_inner) * 0.5

    if gap_side == "top":
        cut = rect(cx + gap_offset, cy + mid_r, gap_width, cut_depth)
    elif gap_side == "bottom":
        cut = rect(cx + gap_offset, cy - mid_r, gap_width, cut_depth)
    elif gap_side == "right":
        cut = rect(cx + mid_r, cy + gap_offset, cut_depth, gap_width)
    elif gap_side == "left":
        cut = rect(cx - mid_r, cy + gap_offset, cut_depth, gap_width)
    else:
        raise ValueError(f"Unknown gap_side {gap_side!r}")

    res = loop.difference(cut)
    if abs(angle_deg) > 1e-12:
        res = affinity.rotate(res, angle_deg, origin=(cx, cy))
    return res


def cross(cx: float, cy: float, length: float, width: float, angle_deg: float = 0.0) -> BaseGeometry:
    """Symmetric cross resonator."""
    h = rect(cx, cy, length, width)
    v = rect(cx, cy, width, length)
    c = unary_union([h, v])
    if abs(angle_deg) > 1e-12:
        c = affinity.rotate(c, angle_deg, origin=(cx, cy))
    return c


def l_shape(
    corner_x: float,
    corner_y: float,
    len_x: float,
    len_y: float,
    width: float,
    dir_x: int = 1,
    dir_y: int = 1,
) -> BaseGeometry:
    """L-shaped resonator anchored at outer corner (corner_x, corner_y)."""
    x0 = corner_x if dir_x > 0 else corner_x - len_x
    x1 = corner_x + len_x if dir_x > 0 else corner_x
    yw0 = corner_y if dir_y > 0 else corner_y - width
    yw1 = corner_y + width if dir_y > 0 else corner_y
    arm_h = box(x0, yw0, x1, yw1)

    xw0 = corner_x if dir_x > 0 else corner_x - width
    xw1 = corner_x + width if dir_x > 0 else corner_x
    y0 = corner_y if dir_y > 0 else corner_y - len_y
    y1 = corner_y + len_y if dir_y > 0 else corner_y
    arm_v = box(xw0, y0, xw1, y1)
    return unary_union([arm_h, arm_v])


def polygon(vertices: Iterable[tuple[float, float]]) -> Polygon:
    return Polygon(list(vertices))


def union(*geoms: BaseGeometry) -> BaseGeometry:
    return unary_union(list(geoms))


def difference(base: BaseGeometry, *cuts: BaseGeometry) -> BaseGeometry:
    res = base
    for c in cuts:
        res = res.difference(c)
    return res


# =============================================================================
# Stack, Lumped Ports & Via Specifications
# =============================================================================


@dataclass
class LumpedPortSpec:
    """Delta-gap lumped element port placed across a line segment (p1 -> p2) on a patterned plane."""

    p1: tuple[float, float]
    p2: tuple[float, float]
    load: LumpedLoad
    label: str = "port"

    @property
    def width_m(self) -> float:
        return math.hypot(self.p2[0] - self.p1[0], self.p2[1] - self.p1[1])


@dataclass
class ViaSpec:
    """Vertical metallic via connecting two interfaces (e.g. top plane to ground plane)."""

    x_m: float
    y_m: float
    radius_m: float
    from_interface: int = 0  # 0 = bottom / ground plane
    to_interface: int = 1
    conductivity_s_m: float = 5.8e7
    label: str = "via"


@dataclass
class DielectricInclusion:
    """2D extruded dielectric or bulk-material inclusion embedded inside a DielectricLayerSpec."""

    geometry: BaseGeometry
    material: DielectricMaterial
    label: str = "inclusion"


@dataclass
class DielectricLayerSpec:
    """Single homogeneous or patterned dielectric spacer layer in the stack (ordered bottom -> top)."""

    material: DielectricMaterial
    thickness_m: float
    inclusions: list[DielectricInclusion] = field(default_factory=list)


@dataclass
class PatternedPlane:
    """Patterned metallic, resistive, or tunable sheet at a specific stack interface.

    interface_idx:
      - 0 = bottom of layer 0
      - k = top of layer k-1 / bottom of layer k
      - len(dielectric_layers) = top interface facing upper free space (default)
    """

    geometry: BaseGeometry
    conductor: ConductorMaterial = field(default_factory=PEC)
    thickness_m: float = 35e-6
    interface_idx: Optional[int] = None  # None => top air-dielectric interface
    lumped_ports: list[LumpedPortSpec] = field(default_factory=list)
    label: str = "metal_top"


@dataclass
class MetasurfaceStack:
    """Complete multilayer periodic metasurface unit-cell specification."""

    name: str
    period_x_m: float
    period_y_m: float
    dielectric_layers: list[DielectricLayerSpec] = field(default_factory=list)
    planes: list[PatternedPlane] = field(default_factory=list)
    has_ground_plane: bool = True
    ground_conductor: ConductorMaterial = field(default_factory=PEC)
    ground_thickness_m: float = 35e-6
    vias: list[ViaSpec] = field(default_factory=list)
    description: str = ""
    doi: Optional[str] = None

    def unit_cell_box(self) -> Polygon:
        return box(
            -0.5 * self.period_x_m,
            -0.5 * self.period_y_m,
            0.5 * self.period_x_m,
            0.5 * self.period_y_m,
        )

    def resolved_interface_idx(self, plane: PatternedPlane) -> int:
        return len(self.dielectric_layers) if plane.interface_idx is None else plane.interface_idx

    @property
    def total_thickness_m(self) -> float:
        return sum(layer.thickness_m for layer in self.dielectric_layers)
