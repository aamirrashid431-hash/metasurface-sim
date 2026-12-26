"""CAD geometry importers and exporters: DXF (ezdxf), GDSII (gdstk), and SVG.

All returned Shapely geometries are in SI meters, normalized with valid topology
and proper interior-hole subtraction (even-odd nesting).
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable, Literal

import numpy as np
from shapely import affinity
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient as orient_polygon
from shapely.ops import unary_union

try:
    import ezdxf

    HAS_EZDXF = True
except ImportError:  # pragma: no cover
    ezdxf = None  # type: ignore[assignment]
    HAS_EZDXF = False

try:
    import gdstk

    HAS_GDSTK = True
except ImportError:  # pragma: no cover
    gdstk = None  # type: ignore[assignment]
    HAS_GDSTK = False

UnitName = Literal["m", "mm", "um", "nm"]

_UNIT_SCALE: dict[str, float] = {
    "m": 1.0,
    "mm": 1e-3,
    "um": 1e-6,
    "nm": 1e-9,
}


def _extract_polygons(geom: BaseGeometry) -> list[Polygon]:
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 0 else []
    if isinstance(geom, MultiPolygon):
        return [g for g in geom.geoms if g.area > 0]
    if hasattr(geom, "geoms"):
        out: list[Polygon] = []
        for g in geom.geoms:
            out.extend(_extract_polygons(g))
        return out
    return []


def _combine_with_even_odd_holes(polys: list[Polygon]) -> BaseGeometry:
    """Combine polygons using even-odd nesting (inner contained loops become holes)."""
    valid = [p.buffer(0) if not p.is_valid else p for p in polys if p.area > 1e-24]
    valid = [p for g in valid for p in _extract_polygons(g)]
    if not valid:
        return Polygon()
    # Sort largest -> smallest and apply symmetric_difference so nested contours carve holes
    valid.sort(key=lambda p: p.area, reverse=True)
    acc: BaseGeometry = valid[0]
    for p in valid[1:]:
        acc = acc.symmetric_difference(p)
    return acc.buffer(0)


def _recenter_geometry(geom: BaseGeometry) -> BaseGeometry:
    if geom.is_empty:
        return geom
    minx, miny, maxx, maxy = geom.bounds
    cx = 0.5 * (minx + maxx)
    cy = 0.5 * (miny + maxy)
    return affinity.translate(geom, xoff=-cx, yoff=-cy)


# =============================================================================
# 1. DXF Import & Export (ezdxf)
# =============================================================================


def load_dxf_geometry(
    path: Path | str,
    *,
    unit: UnitName = "mm",
    layer: str | None = None,
    recenter: bool = False,
    even_odd_holes: bool = True,
    circle_segs: int = 48,
) -> BaseGeometry:
    """Import 2D closed contours from a DXF file into a Shapely geometry in meters."""
    if not HAS_EZDXF:  # pragma: no cover
        raise ImportError("ezdxf is required for DXF I/O. Install with: pip install metasurface-sim[cad]")

    scale = _UNIT_SCALE[unit]
    doc = ezdxf.readfile(str(path))
    msp = doc.modelspace()
    polys: list[Polygon] = []

    for entity in msp:
        if layer is not None and entity.dxf.get("layer", "") != layer:
            continue
        etype = entity.dxftype()
        if etype == "LWPOLYLINE":
            pts = [(float(p[0]) * scale, float(p[1]) * scale) for p in entity.get_points("xy")]
            if len(pts) >= 3:
                polys.append(Polygon(pts))
        elif etype == "POLYLINE":
            pts = [(float(v.dxf.location.x) * scale, float(v.dxf.location.y) * scale) for v in entity.vertices]
            if len(pts) >= 3:
                polys.append(Polygon(pts))
        elif etype == "CIRCLE":
            c = entity.dxf.center
            r = float(entity.dxf.radius) * scale
            polys.append(Point(float(c.x) * scale, float(c.y) * scale).buffer(r, quad_segs=max(4, circle_segs // 4)))
        elif etype == "SOLID":
            pts = [
                (float(entity.dxf.vtx0.x) * scale, float(entity.dxf.vtx0.y) * scale),
                (float(entity.dxf.vtx1.x) * scale, float(entity.dxf.vtx1.y) * scale),
                (float(entity.dxf.vtx3.x) * scale, float(entity.dxf.vtx3.y) * scale),
                (float(entity.dxf.vtx2.x) * scale, float(entity.dxf.vtx2.y) * scale),
            ]
            polys.append(Polygon(pts))
        elif etype == "HATCH":
            for bpath in entity.paths:
                if hasattr(bpath, "vertices") and len(bpath.vertices) >= 3:
                    pts = [(float(v[0]) * scale, float(v[1]) * scale) for v in bpath.vertices]
                    polys.append(Polygon(pts))

    geom = _combine_with_even_odd_holes(polys) if even_odd_holes else unary_union([p.buffer(0) for p in polys])
    return _recenter_geometry(geom) if recenter else geom


def export_dxf(
    geom: BaseGeometry,
    path: Path | str,
    *,
    unit: UnitName = "mm",
    layer: str = "METAL",
) -> Path:
    """Export a Shapely geometry (in meters) to a clean closed-LWPOLYLINE DXF file."""
    if not HAS_EZDXF:  # pragma: no cover
        raise ImportError("ezdxf is required for DXF I/O. Install with: pip install metasurface-sim[cad]")

    inv_scale = 1.0 / _UNIT_SCALE[unit]
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    if layer not in doc.layers:
        doc.layers.add(layer)

    for raw_poly in _extract_polygons(geom):
        poly = orient_polygon(raw_poly, sign=1.0)
        ext = [(x * inv_scale, y * inv_scale) for x, y in list(poly.exterior.coords)[:-1]]
        if len(ext) >= 3:
            msp.add_lwpolyline(ext, close=True, dxfattribs={"layer": layer})
        for interior in poly.interiors:
            hole = [(x * inv_scale, y * inv_scale) for x, y in list(interior.coords)[:-1]]
            if len(hole) >= 3:
                msp.add_lwpolyline(hole, close=True, dxfattribs={"layer": layer})

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(str(out))
    return out


# =============================================================================
# 2. GDSII Import & Export (gdstk)
# =============================================================================


def load_gds_geometry(
    path: Path | str,
    *,
    cell_name: str | None = None,
    layer: int | None = None,
    datatype: int | None = None,
    unit_scale_m: float | None = None,
    recenter: bool = False,
    even_odd_holes: bool = True,
) -> BaseGeometry:
    """Import polygons from a GDSII (.gds) file into a Shapely geometry in meters."""
    if not HAS_GDSTK:  # pragma: no cover
        raise ImportError("gdstk is required for GDSII I/O. Install with: pip install metasurface-sim[cad]")

    lib = gdstk.read_gds(str(path))
    scale = float(lib.unit) if unit_scale_m is None else float(unit_scale_m)

    if cell_name is not None:
        cells = [c for c in lib.cells if c.name == cell_name]
        if not cells:
            raise ValueError(f"Cell {cell_name!r} not found in GDSII file {path}.")
        cell = cells[0]
    else:
        top = lib.top_level()
        cell = top[0] if top else lib.cells[0]

    # Flatten references to get all polygons in top coordinates
    flat = cell.copy("_flat_tmp").flatten()
    polys: list[Polygon] = []
    for gpoly in flat.polygons:
        if layer is not None and gpoly.layer != layer:
            continue
        if datatype is not None and gpoly.datatype != datatype:
            continue
        pts = [(float(pt[0]) * scale, float(pt[1]) * scale) for pt in gpoly.points]
        if len(pts) >= 3:
            polys.append(Polygon(pts))

    geom = _combine_with_even_odd_holes(polys) if even_odd_holes else unary_union([p.buffer(0) for p in polys])
    return _recenter_geometry(geom) if recenter else geom


def export_gds(
    geom: BaseGeometry,
    path: Path | str,
    *,
    cell_name: str = "UNIT_CELL",
    layer: int = 1,
    datatype: int = 0,
    unit_scale_m: float = 1e-6,
) -> Path:
    """Export a Shapely geometry (in meters) to a GDSII (.gds) layout file."""
    if not HAS_GDSTK:  # pragma: no cover
        raise ImportError("gdstk is required for GDSII I/O. Install with: pip install metasurface-sim[cad]")

    inv_scale = 1.0 / unit_scale_m
    lib = gdstk.Library(unit=unit_scale_m, precision=unit_scale_m * 1e-3)
    cell = lib.new_cell(cell_name)

    for raw_poly in _extract_polygons(geom):
        poly = orient_polygon(raw_poly, sign=1.0)
        ext_pts = [(x * inv_scale, y * inv_scale) for x, y in list(poly.exterior.coords)[:-1]]
        outer_g = gdstk.Polygon(ext_pts, layer=layer, datatype=datatype)
        if poly.interiors:
            hole_gs = [
                gdstk.Polygon([(x * inv_scale, y * inv_scale) for x, y in list(h.coords)[:-1]], layer=layer, datatype=datatype)
                for h in poly.interiors
            ]
            carved = gdstk.boolean([outer_g], hole_gs, "not", layer=layer, datatype=datatype)
            for c_poly in carved:
                cell.add(c_poly)
        else:
            cell.add(outer_g)

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lib.write_gds(str(out))
    return out


# =============================================================================
# 3. SVG Import & Export (Pure Python XML + Shapely)
# =============================================================================


_PATH_TOKEN_RE = re.compile(r"[MmLlHhVvCcQqZz]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")


def _parse_svg_path_d(d_str: str, bezier_steps: int = 12) -> list[list[tuple[float, float]]]:
    """Parse common SVG path commands (M/L/H/V/C/Q/Z, absolute & relative) into closed point rings."""
    tokens = _PATH_TOKEN_RE.findall(d_str)
    rings: list[list[tuple[float, float]]] = []
    cur_ring: list[tuple[float, float]] = []
    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0
    i = 0
    cmd = ""

    def next_f() -> float:
        nonlocal i
        val = float(tokens[i])
        i += 1
        return val

    while i < len(tokens):
        tok = tokens[i]
        if tok.isalpha():
            cmd = tok
            i += 1
        if cmd in ("M", "m"):
            if len(cur_ring) >= 3:
                rings.append(cur_ring)
            cur_ring = []
            x, y = next_f(), next_f()
            if cmd == "m":
                x, y = cx + x, cy + y
            cx, cy = x, y
            sx, sy = x, y
            cur_ring.append((cx, cy))
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            x, y = next_f(), next_f()
            if cmd == "l":
                x, y = cx + x, cy + y
            cx, cy = x, y
            cur_ring.append((cx, cy))
        elif cmd in ("H", "h"):
            x = next_f()
            cx = cx + x if cmd == "h" else x
            cur_ring.append((cx, cy))
        elif cmd in ("V", "v"):
            y = next_f()
            cy = cy + y if cmd == "v" else y
            cur_ring.append((cx, cy))
        elif cmd in ("C", "c"):
            x1, y1, x2, y2, x3, y3 = next_f(), next_f(), next_f(), next_f(), next_f(), next_f()
            if cmd == "c":
                x1, y1 = cx + x1, cy + y1
                x2, y2 = cx + x2, cy + y2
                x3, y3 = cx + x3, cy + y3
            p0x, p0y = cx, cy
            for s in range(1, bezier_steps + 1):
                t = s / bezier_steps
                mt = 1.0 - t
                bx = mt**3 * p0x + 3 * mt**2 * t * x1 + 3 * mt * t**2 * x2 + t**3 * x3
                by = mt**3 * p0y + 3 * mt**2 * t * y1 + 3 * mt * t**2 * y2 + t**3 * y3
                cur_ring.append((bx, by))
            cx, cy = x3, y3
        elif cmd in ("Q", "q"):
            x1, y1, x2, y2 = next_f(), next_f(), next_f(), next_f()
            if cmd == "q":
                x1, y1 = cx + x1, cy + y1
                x2, y2 = cx + x2, cy + y2
            p0x, p0y = cx, cy
            for s in range(1, bezier_steps + 1):
                t = s / bezier_steps
                mt = 1.0 - t
                bx = mt**2 * p0x + 2 * mt * t * x1 + t**2 * x2
                by = mt**2 * p0y + 2 * mt * t * y1 + t**2 * y2
                cur_ring.append((bx, by))
            cx, cy = x2, y2
        elif cmd in ("Z", "z"):
            cx, cy = sx, sy
            if len(cur_ring) >= 3:
                rings.append(cur_ring)
            cur_ring = []
            cmd = ""
        else:
            break

    if len(cur_ring) >= 3:
        rings.append(cur_ring)
    return rings


def load_svg_geometry(
    path: Path | str,
    *,
    period_x_m: float,
    period_y_m: float,
    flip_y: bool = True,
    even_odd_holes: bool = True,
    skip_background_rect: bool = True,
) -> BaseGeometry:
    """Import 2D vector primitives from an SVG file, mapping its viewBox onto [-Px/2, Px/2] x [-Py/2, Py/2]."""
    tree = ET.parse(str(path))
    root = tree.getroot()

    vb_str = root.attrib.get("viewBox")
    if vb_str:
        vb = [float(x) for x in re.split(r"[\s,]+", vb_str.strip()) if x]
        vx0, vy0, vw, vh = vb[0], vb[1], vb[2], vb[3]
    else:
        vx0, vy0 = 0.0, 0.0
        vw = float(re.sub(r"[^0-9.\-]", "", root.attrib.get("width", "100")) or 100.0)
        vh = float(re.sub(r"[^0-9.\-]", "", root.attrib.get("height", "100")) or 100.0)

    def map_pt(x: float, y: float) -> tuple[float, float]:
        nx = (x - vx0) / vw - 0.5
        ny = (y - vy0) / vh - 0.5
        if flip_y:
            ny = -ny
        return (nx * period_x_m, ny * period_y_m)

    polys: list[Polygon] = []
    for elem in root.iter():
        tag = elem.tag.split("}")[-1].lower()
        if elem.attrib.get("data-role") == "background":
            continue
        if tag == "rect":
            x = float(elem.attrib.get("x", "0"))
            y = float(elem.attrib.get("y", "0"))
            w = float(elem.attrib.get("width", "0"))
            h = float(elem.attrib.get("height", "0"))
            if skip_background_rect and abs(w - vw) < 1e-3 * vw and abs(h - vh) < 1e-3 * vh:
                continue
            if w > 0 and h > 0:
                pts = [map_pt(x, y), map_pt(x + w, y), map_pt(x + w, y + h), map_pt(x, y + h)]
                polys.append(Polygon(pts))
        elif tag == "circle":
            cx = float(elem.attrib.get("cx", "0"))
            cy = float(elem.attrib.get("cy", "0"))
            r = float(elem.attrib.get("r", "0"))
            if r > 0:
                ang = np.linspace(0.0, 2.0 * math.pi, 49)[:-1]
                pts = [map_pt(cx + r * math.cos(a), cy + r * math.sin(a)) for a in ang]
                polys.append(Polygon(pts))
        elif tag == "ellipse":
            cx = float(elem.attrib.get("cx", "0"))
            cy = float(elem.attrib.get("cy", "0"))
            rx = float(elem.attrib.get("rx", "0"))
            ry = float(elem.attrib.get("ry", "0"))
            if rx > 0 and ry > 0:
                ang = np.linspace(0.0, 2.0 * math.pi, 49)[:-1]
                pts = [map_pt(cx + rx * math.cos(a), cy + ry * math.sin(a)) for a in ang]
                polys.append(Polygon(pts))
        elif tag in ("polygon", "polyline"):
            nums = [float(n) for n in re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?", elem.attrib.get("points", ""))]
            pts = [map_pt(nums[k], nums[k + 1]) for k in range(0, len(nums) - 1, 2)]
            if len(pts) >= 3:
                polys.append(Polygon(pts))
        elif tag == "path":
            d_str = elem.attrib.get("d", "")
            for ring in _parse_svg_path_d(d_str):
                pts = [map_pt(x, y) for x, y in ring]
                if len(pts) >= 3:
                    polys.append(Polygon(pts))

    return _combine_with_even_odd_holes(polys) if even_odd_holes else unary_union([p.buffer(0) for p in polys])


def export_svg(
    geom: BaseGeometry,
    path: Path | str,
    *,
    period_x_m: float,
    period_y_m: float,
    fill: str = "#d4a017",
    background: str = "#f5f7fa",
) -> Path:
    """Export a Shapely unit-cell geometry (in meters) to a clean vector SVG."""
    vw, vh = 1000.0, 1000.0 * (period_y_m / period_x_m)

    def to_svg(x: float, y: float) -> tuple[float, float]:
        sx = (x / period_x_m + 0.5) * vw
        sy = (0.5 - y / period_y_m) * vh
        return sx, sy

    path_parts: list[str] = []
    for raw_poly in _extract_polygons(geom):
        poly = orient_polygon(raw_poly, sign=1.0)
        for ring in [poly.exterior, *poly.interiors]:
            pts = [to_svg(x, y) for x, y in list(ring.coords)[:-1]]
            if len(pts) >= 3:
                d_seg = f"M {pts[0][0]:.3f} {pts[0][1]:.3f} " + " ".join(
                    f"L {px:.3f} {py:.3f}" for px, py in pts[1:]
                ) + " Z"
                path_parts.append(d_seg)

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {vw:.1f} {vh:.1f}" width="{vw:.0f}" height="{vh:.0f}">',
        f'  <rect x="0" y="0" width="{vw:.1f}" height="{vh:.1f}" fill="{background}" data-role="background" />',
        f'  <path d="{" ".join(path_parts)}" fill="{fill}" fill-rule="evenodd" stroke="none" />',
        "</svg>",
    ]
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(svg) + "\n", encoding="utf-8")
    return out
