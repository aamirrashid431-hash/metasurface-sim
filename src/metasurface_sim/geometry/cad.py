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


import numpy as np


@dataclass
class BravaisLattice:
    """General 2D Bravais lattice specified by primitive vectors a1, a2 (meters).

    Supports rectangular, square, hexagonal/triangular, and arbitrary oblique periodic arrays.
    """

    a1: tuple[float, float]
    a2: tuple[float, float]

    def __post_init__(self) -> None:
        if self.area_m2 <= 1e-24:
            raise ValueError(f"Degenerate Bravais lattice with near-zero area: a1={self.a1}, a2={self.a2}")

    @classmethod
    def rectangular(cls, px_m: float, py_m: float) -> "BravaisLattice":
        return cls(a1=(float(px_m), 0.0), a2=(0.0, float(py_m)))

    @classmethod
    def hexagonal(cls, a_m: float) -> "BravaisLattice":
        """Equilateral triangular/hexagonal lattice with lattice constant `a_m`."""
        return cls(a1=(float(a_m), 0.0), a2=(0.5 * float(a_m), 0.5 * math.sqrt(3.0) * float(a_m)))

    @classmethod
    def oblique(cls, a1_m: float, a2_m: float, gamma_deg: float) -> "BravaisLattice":
        """Oblique lattice with |a1|=a1_m along +x and |a2|=a2_m at angle gamma_deg."""
        g = math.radians(gamma_deg)
        return cls(a1=(float(a1_m), 0.0), a2=(float(a2_m) * math.cos(g), float(a2_m) * math.sin(g)))

    @property
    def area_m2(self) -> float:
        return abs(self.a1[0] * self.a2[1] - self.a1[1] * self.a2[0])

    @property
    def is_rectangular(self) -> bool:
        return abs(self.a1[1]) < 1e-15 and abs(self.a2[0]) < 1e-15 and self.a1[0] > 0 and self.a2[1] > 0

    def reciprocal_vectors(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return 2D reciprocal basis vectors (b1, b2) in rad/m satisfying a_i . b_j = 2*pi*delta_ij."""
        det = self.a1[0] * self.a2[1] - self.a1[1] * self.a2[0]
        scale = 2.0 * math.pi / det
        b1 = (scale * self.a2[1], -scale * self.a2[0])
        b2 = (-scale * self.a1[1], scale * self.a1[0])
        return b1, b2

    def floquet_wavevectors(
        self, m_idx: np.ndarray, n_idx: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute reciprocal lattice vectors G_mn = m*b1 + n*b2 for integer arrays (m_idx, n_idx)."""
        b1, b2 = self.reciprocal_vectors()
        gx = m_idx * b1[0] + n_idx * b2[0]
        gy = m_idx * b1[1] + n_idx * b2[1]
        return gx.astype(np.float64), gy.astype(np.float64)

    def unit_cell_polygon(self) -> Polygon:
        """Centered primitive parallelogram unit cell."""
        if self.is_rectangular:
            return box(-0.5 * self.a1[0], -0.5 * self.a2[1], 0.5 * self.a1[0], 0.5 * self.a2[1])
        ax, ay = self.a1
        bx, by = self.a2
        p0 = (-0.5 * ax - 0.5 * bx, -0.5 * ay - 0.5 * by)
        p1 = (0.5 * ax - 0.5 * bx, 0.5 * ay - 0.5 * by)
        p2 = (0.5 * ax + 0.5 * bx, 0.5 * ay + 0.5 * by)
        p3 = (-0.5 * ax + 0.5 * bx, -0.5 * ay + 0.5 * by)
        return Polygon([p0, p1, p2, p3])

    def first_grating_lobe_ghz(
        self, *, theta_deg: float = 0.0, phi_deg: float = 0.0, n_bg: float = 1.0
    ) -> float:
        """Exact first Rayleigh-Wood diffraction onset frequency (GHz) for any 2D Bravais lattice."""
        c0 = 299792458.0
        th = math.radians(theta_deg)
        ph = math.radians(phi_deg)
        ux = math.sin(th) * math.cos(ph)
        uy = math.sin(th) * math.sin(ph)
        b1, b2 = self.reciprocal_vectors()
        k0_min = float("inf")
        for m in range(-2, 3):
            for n in range(-2, 3):
                if m == 0 and n == 0:
                    continue
                gx = m * b1[0] + n * b2[0]
                gy = m * b1[1] + n * b2[1]
                g_sq = gx * gx + gy * gy
                # Solve |k0*n_bg*(ux, uy) + (gx, gy)|^2 = (k0*n_bg)^2
                # => (n_bg^2 * cos^2(th)) * k0^2 - 2*n_bg*(ux*gx + uy*gy)*k0 - g_sq = 0
                a_q = (n_bg * math.cos(th)) ** 2
                b_q = -2.0 * n_bg * (ux * gx + uy * gy)
                c_q = -g_sq
                disc = b_q * b_q - 4.0 * a_q * c_q
                if disc >= 0 and a_q > 1e-18:
                    k_pos = (-b_q + math.sqrt(disc)) / (2.0 * a_q)
                    if k_pos > 0:
                        k0_min = min(k0_min, k_pos)
        return (k0_min * c0) / (2.0 * math.pi * 1e9)


@dataclass
class PatternedPlane:
    """Patterned metallic, resistive, tunable, or complementary slot sheet at a stack interface.

    interface_idx:
      - 0 = bottom of layer 0
      - k = top of layer k-1 / bottom of layer k
      - len(dielectric_layers) = top interface facing upper free space (default)

    is_aperture:
      - False (default): `geometry` represents conducting/resistive patches (EFIE-MoM).
      - True: `geometry` represents open slots/apertures cut into a conducting screen (Slot MFIE-MoM).
    """

    geometry: BaseGeometry
    conductor: ConductorMaterial = field(default_factory=PEC)
    thickness_m: float = 35e-6
    interface_idx: Optional[int] = None  # None => top air-dielectric interface
    lumped_ports: list[LumpedPortSpec] = field(default_factory=list)
    label: str = "metal_top"
    is_aperture: bool = False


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
    lattice: Optional[BravaisLattice] = None

    def resolved_lattice(self) -> BravaisLattice:
        if self.lattice is not None:
            return self.lattice
        return BravaisLattice.rectangular(self.period_x_m, self.period_y_m)

    def unit_cell_box(self) -> Polygon:
        return self.resolved_lattice().unit_cell_polygon()

    def resolved_interface_idx(self, plane: PatternedPlane) -> int:
        return len(self.dielectric_layers) if plane.interface_idx is None else plane.interface_idx

    @property
    def total_thickness_m(self) -> float:
        return sum(layer.thickness_m for layer in self.dielectric_layers)
