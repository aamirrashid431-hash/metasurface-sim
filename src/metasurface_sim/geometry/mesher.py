"""Conformal 2D periodic triangular mesher and RWG edge basis extractor.

Uses GEOS/Shapely Constrained Delaunay Triangulation followed by conformal Rivara
longest-edge bisection (with synchronized periodic-wall splits) to guarantee:
  - Zero staircasing on curved rings, 45-deg rotated strips, and split-ring gaps
  - Exact collinear mesh edges along delta-gap lumped-port cuts
  - Exact 1-to-1 periodic boundary edge pairing across x = +/-Px/2 and y = +/-Py/2
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import split as shapely_split

from metasurface_sim.geometry.cad import LumpedPortSpec, PatternedPlane


@dataclass
class LumpedPortBinding:
    """RWG edges belonging to one delta-gap lumped port."""

    port: LumpedPortSpec
    edge_indices: list[int] = field(default_factory=list)


@dataclass
class RWGMesh:
    """Conformal 2D triangular mesh with extracted interior and periodic RWG basis functions."""

    vertices: np.ndarray            # (Nv, 2) float64 in meters
    triangles: np.ndarray           # (Nt, 3) int32 vertex indices (CCW oriented)
    tri_areas: np.ndarray           # (Nt,) float64 positive triangle areas (m^2)

    # RWG basis function arrays (Ne = number of RWG edges)
    t_plus: np.ndarray              # (Ne,) int32 triangle index on + side
    t_minus: np.ndarray             # (Ne,) int32 triangle index on - side
    v_plus: np.ndarray              # (Ne,) int32 free vertex index in t_plus
    v_minus: np.ndarray             # (Ne,) int32 free vertex index in t_minus
    edge_v0: np.ndarray             # (Ne,) int32 first shared edge vertex (on t_plus)
    edge_v1: np.ndarray             # (Ne,) int32 second shared edge vertex (on t_plus)
    edge_lengths: np.ndarray        # (Ne,) float64 edge lengths l_e (m)
    periodic_shift: np.ndarray      # (Ne, 2) int32 (sx, sy): shift from t_minus to physical neighbor touching t_plus

    lumped_bindings: list[LumpedPortBinding] = field(default_factory=list)
    plane_index: int = 0
    interface_idx: int = 0

    @property
    def num_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def num_triangles(self) -> int:
        return int(self.triangles.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.t_plus.shape[0])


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


def _split_by_ports(polys: list[Polygon], ports: list[LumpedPortSpec]) -> list[Polygon]:
    """Split polygons along lumped-port line segments so conformal edges align with every port."""
    current = list(polys)
    for port in ports:
        # Extend line slightly by 1e-6 so GEOS split cleanly slices narrow strips
        dx = port.p2[0] - port.p1[0]
        dy = port.p2[1] - port.p1[1]
        eps = 1e-6
        line = LineString([(port.p1[0] - eps * dx, port.p1[1] - eps * dy), (port.p2[0] + eps * dx, port.p2[1] + eps * dy)])
        next_polys: list[Polygon] = []
        for poly in current:
            if poly.intersects(line):
                res = shapely_split(poly, line)
                parts = _extract_polygons(res)
                next_polys.extend(parts if parts else [poly])
            else:
                next_polys.append(poly)
        current = next_polys
    return current


def _point_key(x: float, y: float, snap_tol: float) -> tuple[int, int]:
    return (int(round(x / snap_tol)), int(round(y / snap_tol)))


def _build_wall_grid(coords: list[float], h_max: float, tol: float) -> list[float]:
    """Deduplicate sorted 1D wall coordinates and subdivide intervals > h_max uniformly."""
    if not coords:
        return []
    s = sorted(coords)
    uniq: list[float] = [s[0]]
    for val in s[1:]:
        if val - uniq[-1] > tol:
            uniq.append(val)
    grid: list[float] = [uniq[0]]
    for a, b in zip(uniq[:-1], uniq[1:]):
        span = b - a
        n_sub = max(1, int(math.ceil(span / h_max)))
        for k in range(1, n_sub + 1):
            grid.append(a + (span * k) / n_sub)
    return grid


def _segmentize_ring_periodic(
    coords: list[tuple[float, float]],
    px: float,
    py: float,
    h_max: float,
    wall_tol: float,
    x_wall_ygrid: list[float],
    y_wall_xgrid: list[float],
) -> list[tuple[float, float]]:
    """Subdivide a closed polygon ring with synchronized Steiner nodes on periodic walls."""
    if len(coords) < 3:
        return coords
    out: list[tuple[float, float]] = []
    half_x = 0.5 * px
    half_y = 0.5 * py

    for p0, p1 in zip(coords[:-1], coords[1:]):
        x0, y0 = float(p0[0]), float(p0[1])
        x1, y1 = float(p1[0]), float(p1[1])
        out.append((x0, y0))

        # Check if edge lies on x = +/- Px/2
        if abs(abs(x0) - half_x) < wall_tol and abs(abs(x1) - half_x) < wall_tol and x0 * x1 > 0:
            x_w = half_x if x0 > 0 else -half_x
            lo, hi = (y0, y1) if y0 < y1 else (y1, y0)
            pts = [y for y in x_wall_ygrid if lo + wall_tol < y < hi - wall_tol]
            if y1 < y0:
                pts.reverse()
            for y_m in pts:
                out.append((x_w, y_m))
        # Check if edge lies on y = +/- Py/2
        elif abs(abs(y0) - half_y) < wall_tol and abs(abs(y1) - half_y) < wall_tol and y0 * y1 > 0:
            y_w = half_y if y0 > 0 else -half_y
            lo, hi = (x0, x1) if x0 < x1 else (x1, x0)
            pts = [x for x in y_wall_xgrid if lo + wall_tol < x < hi - wall_tol]
            if x1 < x0:
                pts.reverse()
            for x_m in pts:
                out.append((x_m, y_w))
        else:
            # Interior or slot edge: subdivide uniformly to <= h_max
            seg_len = math.hypot(x1 - x0, y1 - y0)
            n_sub = max(1, int(math.ceil(seg_len / h_max)))
            for k in range(1, n_sub):
                t = k / n_sub
                out.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))

    out.append(out[0])
    return out


def _synchronize_periodic_polygons(
    polys: list[Polygon],
    px: float,
    py: float,
    h_max: float,
    snap_tol: float,
) -> list[Polygon]:
    """Ensure opposite periodic walls share identical 1D vertex coordinates across all overlaps."""
    if not polys:
        return []
    wall_tol = snap_tol * 20.0
    half_x = 0.5 * px
    half_y = 0.5 * py

    x_wall_ys: list[float] = []
    y_wall_xs: list[float] = []

    def collect_ring(ring_coords: list[tuple[float, float]]) -> None:
        for p0, p1 in zip(ring_coords[:-1], ring_coords[1:]):
            x0, y0 = float(p0[0]), float(p0[1])
            x1, y1 = float(p1[0]), float(p1[1])
            if abs(abs(x0) - half_x) < wall_tol and abs(abs(x1) - half_x) < wall_tol and x0 * x1 > 0:
                x_wall_ys.extend([y0, y1])
            if abs(abs(y0) - half_y) < wall_tol and abs(abs(y1) - half_y) < wall_tol and y0 * y1 > 0:
                y_wall_xs.extend([x0, x1])

    for poly in polys:
        collect_ring(list(poly.exterior.coords))
        for hole in poly.interiors:
            collect_ring(list(hole.coords))

    x_wall_ygrid = _build_wall_grid(x_wall_ys, h_max=h_max, tol=wall_tol)
    y_wall_xgrid = _build_wall_grid(y_wall_xs, h_max=h_max, tol=wall_tol)

    synced: list[Polygon] = []
    for poly in polys:
        ext = _segmentize_ring_periodic(
            list(poly.exterior.coords), px, py, h_max, wall_tol, x_wall_ygrid, y_wall_xgrid
        )
        holes = [
            _segmentize_ring_periodic(
                list(h.coords), px, py, h_max, wall_tol, x_wall_ygrid, y_wall_xgrid
            )
            for h in poly.interiors
        ]
        synced.append(Polygon(ext, holes))
    return synced


def _triangulate_polygons(
    polys: list[Polygon],
    h_max: float,
    snap_tol: float,
    px: float | None = None,
    py: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Densify boundaries to <= h_max (synchronized across periodic walls), run GEOS CDT, return (V, T)."""
    vert_map: dict[tuple[int, int], int] = {}
    verts: list[tuple[float, float]] = []
    tris: list[tuple[int, int, int]] = []

    def get_vid(x: float, y: float) -> int:
        k = _point_key(x, y, snap_tol)
        idx = vert_map.get(k)
        if idx is None:
            idx = len(verts)
            vert_map[k] = idx
            verts.append((float(x), float(y)))
        return idx

    work_polys = (
        _synchronize_periodic_polygons(polys, px=px, py=py, h_max=h_max, snap_tol=snap_tol)
        if (px is not None and py is not None)
        else [shapely.segmentize(poly, max_segment_length=h_max) for poly in polys]
    )

    for seg_poly in work_polys:
        cdt = shapely.constrained_delaunay_triangles(seg_poly)
        for tri_geom in cdt.geoms:
            coords = list(tri_geom.exterior.coords)[:3]
            if len(coords) != 3:
                continue
            v0 = get_vid(coords[0][0], coords[0][1])
            v1 = get_vid(coords[1][0], coords[1][1])
            v2 = get_vid(coords[2][0], coords[2][1])
            if len({v0, v1, v2}) < 3:
                continue
            # Ensure CCW orientation
            p0, p1, p2 = verts[v0], verts[v1], verts[v2]
            signed_2a = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
            if abs(signed_2a) < 1e-24:
                continue
            if signed_2a < 0:
                v1, v2 = v2, v1
            tris.append((v0, v1, v2))

    if not tris:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int32)


def _refine_longest_edge_bisection(
    verts: np.ndarray,
    tris: np.ndarray,
    h_max: float,
    px: float,
    py: float,
    snap_tol: float,
    max_iters: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Conformal Rivara-style longest-edge bisection with synchronized periodic-wall splits."""
    if len(tris) == 0:
        return verts, tris

    v_list: list[tuple[float, float]] = [(float(p[0]), float(p[1])) for p in verts]
    vert_map: dict[tuple[int, int], int] = {
        _point_key(x, y, snap_tol): i for i, (x, y) in enumerate(v_list)
    }
    t_list: list[tuple[int, int, int]] = [tuple(int(i) for i in t) for t in tris]

    def get_vid(x: float, y: float) -> int:
        k = _point_key(x, y, snap_tol)
        idx = vert_map.get(k)
        if idx is None:
            idx = len(v_list)
            vert_map[k] = idx
            v_list.append((float(x), float(y)))
        return idx

    def edge_len(a: int, b: int) -> float:
        pa, pb = v_list[a], v_list[b]
        return math.hypot(pb[0] - pa[0], pb[1] - pa[1])

    def canonical_edge(a: int, b: int) -> tuple[int, int]:
        return (a, b) if a < b else (b, a)

    wall_tol = snap_tol * 5.0

    for _ in range(max_iters):
        # Identify edges to split (any triangle edge > 1.45 * h_max, plus longest edge of large triangles)
        split_edges: set[tuple[int, int]] = set()
        for t in t_list:
            e01 = edge_len(t[0], t[1])
            e12 = edge_len(t[1], t[2])
            e20 = edge_len(t[2], t[0])
            lmax = max(e01, e12, e20)
            if lmax > 1.45 * h_max:
                if e01 == lmax:
                    split_edges.add(canonical_edge(t[0], t[1]))
                elif e12 == lmax:
                    split_edges.add(canonical_edge(t[1], t[2]))
                else:
                    split_edges.add(canonical_edge(t[2], t[0]))

        if not split_edges:
            break

        # Synchronize periodic boundary splits so opposite walls stay 1-to-1 matched
        all_edges: set[tuple[int, int]] = set()
        for t in t_list:
            all_edges.add(canonical_edge(t[0], t[1]))
            all_edges.add(canonical_edge(t[1], t[2]))
            all_edges.add(canonical_edge(t[2], t[0]))

        extra_splits: set[tuple[int, int]] = set()
        for a, b in list(split_edges):
            pa, pb = v_list[a], v_list[b]
            # Check x = +/- Px/2 walls
            if abs(abs(pa[0]) - 0.5 * px) < wall_tol and abs(abs(pb[0]) - 0.5 * px) < wall_tol and pa[0] * pb[0] > 0:
                tx = -pa[0]
                ka = _point_key(tx, pa[1], snap_tol)
                kb = _point_key(tx, pb[1], snap_tol)
                if ka in vert_map and kb in vert_map:
                    twin = canonical_edge(vert_map[ka], vert_map[kb])
                    if twin in all_edges:
                        extra_splits.add(twin)
            # Check y = +/- Py/2 walls
            if abs(abs(pa[1]) - 0.5 * py) < wall_tol and abs(abs(pb[1]) - 0.5 * py) < wall_tol and pa[1] * pb[1] > 0:
                ty = -pa[1]
                ka = _point_key(pa[0], ty, snap_tol)
                kb = _point_key(pb[0], ty, snap_tol)
                if ka in vert_map and kb in vert_map:
                    twin = canonical_edge(vert_map[ka], vert_map[kb])
                    if twin in all_edges:
                        extra_splits.add(twin)
        split_edges |= extra_splits

        # Compute midpoint vertex IDs for all marked edges
        edge_mid: dict[tuple[int, int], int] = {}
        for a, b in split_edges:
            pa, pb = v_list[a], v_list[b]
            edge_mid[(a, b)] = get_vid(0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]))

        # Subdivide triangles cleanly without hanging nodes
        new_tris: list[tuple[int, int, int]] = []
        for v0, v1, v2 in t_list:
            e01 = canonical_edge(v0, v1)
            e12 = canonical_edge(v1, v2)
            e20 = canonical_edge(v2, v0)
            m01 = edge_mid.get(e01)
            m12 = edge_mid.get(e12)
            m20 = edge_mid.get(e20)
            n_marked = (m01 is not None) + (m12 is not None) + (m20 is not None)

            if n_marked == 0:
                new_tris.append((v0, v1, v2))
            elif n_marked == 3:
                assert m01 is not None and m12 is not None and m20 is not None
                new_tris.extend(
                    [(v0, m01, m20), (m01, v1, m12), (m20, m12, v2), (m01, m12, m20)]
                )
            elif n_marked == 1:
                if m01 is not None:
                    new_tris.extend([(v0, m01, v2), (m01, v1, v2)])
                elif m12 is not None:
                    new_tris.extend([(v0, v1, m12), (v0, m12, v2)])
                else:
                    assert m20 is not None
                    new_tris.extend([(v0, v1, m20), (v1, v2, m20)])
            else:
                # 2 edges marked: connect the two midpoints, and split the resulting quad along shorter diagonal
                if m01 is None:
                    assert m12 is not None and m20 is not None
                    new_tris.append((m20, m12, v2))
                    if edge_len(v0, m12) <= edge_len(v1, m20):
                        new_tris.extend([(v0, v1, m12), (v0, m12, m20)])
                    else:
                        new_tris.extend([(v0, v1, m20), (v1, m12, m20)])
                elif m12 is None:
                    assert m01 is not None and m20 is not None
                    new_tris.append((v0, m01, m20))
                    if edge_len(m01, v2) <= edge_len(v1, m20):
                        new_tris.extend([(m01, v1, v2), (m01, v2, m20)])
                    else:
                        new_tris.extend([(m01, v1, m20), (v1, v2, m20)])
                else:
                    assert m01 is not None and m12 is not None
                    new_tris.append((m01, v1, m12))
                    if edge_len(v0, m12) <= edge_len(m01, v2):
                        new_tris.extend([(v0, m01, m12), (v0, m12, v2)])
                    else:
                        new_tris.extend([(v0, m01, v2), (m01, m12, v2)])

        t_list = new_tris

    return np.asarray(v_list, dtype=np.float64), np.asarray(t_list, dtype=np.int32)


def _point_on_segment(px: float, py: float, p1: tuple[float, float], p2: tuple[float, float], tol: float) -> bool:
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    seg_len2 = dx * dx + dy * dy
    if seg_len2 < 1e-24:
        return False
    t = ((px - p1[0]) * dx + (py - p1[1]) * dy) / seg_len2
    if t < -1e-4 or t > 1.0 + 1e-4:
        return False
    proj_x = p1[0] + t * dx
    proj_y = p1[1] + t * dy
    return math.hypot(px - proj_x, py - proj_y) <= tol


def mesh_patterned_plane(
    plane: PatternedPlane,
    period_x_m: float,
    period_y_m: float,
    *,
    h_max: float | None = None,
    plane_index: int = 0,
    interface_idx: int = 0,
) -> RWGMesh:
    """Conformally triangulate a PatternedPlane and extract all interior & periodic RWG edges."""
    p_max = max(period_x_m, period_y_m)
    target_h = h_max if h_max is not None else p_max / 12.0
    snap_tol = max(1e-12, p_max * 1e-7)

    cell_box = shapely.geometry.box(
        -0.5 * period_x_m, -0.5 * period_y_m, 0.5 * period_x_m, 0.5 * period_y_m
    )
    clipped = plane.geometry.intersection(cell_box)
    polys = _extract_polygons(clipped)
    if plane.lumped_ports:
        polys = _split_by_ports(polys, plane.lumped_ports)

    verts, tris = _triangulate_polygons(
        polys, h_max=target_h, snap_tol=snap_tol, px=period_x_m, py=period_y_m
    )
    verts, tris = _refine_longest_edge_bisection(
        verts, tris, h_max=target_h, px=period_x_m, py=period_y_m, snap_tol=snap_tol
    )

    if len(tris) == 0:
        return RWGMesh(
            vertices=np.zeros((0, 2), dtype=np.float64),
            triangles=np.zeros((0, 3), dtype=np.int32),
            tri_areas=np.zeros((0,), dtype=np.float64),
            t_plus=np.zeros((0,), dtype=np.int32),
            t_minus=np.zeros((0,), dtype=np.int32),
            v_plus=np.zeros((0,), dtype=np.int32),
            v_minus=np.zeros((0,), dtype=np.int32),
            edge_v0=np.zeros((0,), dtype=np.int32),
            edge_v1=np.zeros((0,), dtype=np.int32),
            edge_lengths=np.zeros((0,), dtype=np.float64),
            periodic_shift=np.zeros((0, 2), dtype=np.int32),
            lumped_bindings=[],
            plane_index=plane_index,
            interface_idx=interface_idx,
        )

    # Triangle areas
    p0 = verts[tris[:, 0]]
    p1 = verts[tris[:, 1]]
    p2 = verts[tris[:, 2]]
    areas = 0.5 * np.abs((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))

    # Build edge -> list of (tri_idx, free_vertex_idx)
    edge_adj: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for t_idx, (a, b, c) in enumerate(tris):
        for u, v, free in ((a, b, c), (b, c, a), (c, a, b)):
            key = (int(u), int(v)) if u < v else (int(v), int(u))
            edge_adj.setdefault(key, []).append((t_idx, int(free)))

    t_plus_l: list[int] = []
    t_minus_l: list[int] = []
    v_plus_l: list[int] = []
    v_minus_l: list[int] = []
    ev0_l: list[int] = []
    ev1_l: list[int] = []
    elen_l: list[float] = []
    pshift_l: list[tuple[int, int]] = []

    boundary_edges: list[tuple[int, int, int, int]] = []  # (u, v, t_idx, free_v)

    for (u, v), owners in edge_adj.items():
        if len(owners) == 2:
            (tp, vp), (tm, vm) = owners
            t_plus_l.append(tp)
            t_minus_l.append(tm)
            v_plus_l.append(vp)
            v_minus_l.append(vm)
            ev0_l.append(u)
            ev1_l.append(v)
            elen_l.append(float(np.linalg.norm(verts[v] - verts[u])))
            pshift_l.append((0, 0))
        elif len(owners) == 1:
            t_idx, free_v = owners[0]
            boundary_edges.append((u, v, t_idx, free_v))

    # Match periodic boundary edges on x = +Px/2 <-> x = -Px/2 and y = +Py/2 <-> y = -Py/2
    wall_tol = snap_tol * 20.0
    x_pos: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    x_neg: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    y_pos: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    y_neg: dict[tuple[int, int], tuple[int, int, int, int]] = {}

    for u, v, t_idx, free_v in boundary_edges:
        pu, pv = verts[u], verts[v]
        if abs(pu[0] - 0.5 * period_x_m) < wall_tol and abs(pv[0] - 0.5 * period_x_m) < wall_tol:
            yk = tuple(sorted((int(round(pu[1] / wall_tol)), int(round(pv[1] / wall_tol)))))
            x_pos[yk] = (u, v, t_idx, free_v)
        elif abs(pu[0] + 0.5 * period_x_m) < wall_tol and abs(pv[0] + 0.5 * period_x_m) < wall_tol:
            yk = tuple(sorted((int(round(pu[1] / wall_tol)), int(round(pv[1] / wall_tol)))))
            x_neg[yk] = (u, v, t_idx, free_v)
        elif abs(pu[1] - 0.5 * period_y_m) < wall_tol and abs(pv[1] - 0.5 * period_y_m) < wall_tol:
            xk = tuple(sorted((int(round(pu[0] / wall_tol)), int(round(pv[0] / wall_tol)))))
            y_pos[xk] = (u, v, t_idx, free_v)
        elif abs(pu[1] + 0.5 * period_y_m) < wall_tol and abs(pv[1] + 0.5 * period_y_m) < wall_tol:
            xk = tuple(sorted((int(round(pu[0] / wall_tol)), int(round(pv[0] / wall_tol)))))
            y_neg[xk] = (u, v, t_idx, free_v)

    for yk, (u, v, tp, vp) in x_pos.items():
        if yk in x_neg:
            _, _, tm, vm = x_neg[yk]
            t_plus_l.append(tp)
            t_minus_l.append(tm)
            v_plus_l.append(vp)
            v_minus_l.append(vm)
            ev0_l.append(u)
            ev1_l.append(v)
            elen_l.append(float(np.linalg.norm(verts[v] - verts[u])))
            pshift_l.append((+1, 0))  # t_minus + (+Px, 0) touches t_plus at x=+Px/2

    for xk, (u, v, tp, vp) in y_pos.items():
        if xk in y_neg:
            _, _, tm, vm = y_neg[xk]
            t_plus_l.append(tp)
            t_minus_l.append(tm)
            v_plus_l.append(vp)
            v_minus_l.append(vm)
            ev0_l.append(u)
            ev1_l.append(v)
            elen_l.append(float(np.linalg.norm(verts[v] - verts[u])))
            pshift_l.append((0, +1))  # t_minus + (0, +Py) touches t_plus at y=+Py/2

    # Bind lumped-port edges
    port_tol = max(wall_tol * 5.0, p_max * 1e-4)
    bindings: list[LumpedPortBinding] = []
    for port in plane.lumped_ports:
        matched: list[int] = []
        for e_idx, (u, v) in enumerate(zip(ev0_l, ev1_l)):
            if pshift_l[e_idx] != (0, 0):
                continue
            pu, pv = verts[u], verts[v]
            if _point_on_segment(pu[0], pu[1], port.p1, port.p2, port_tol) and _point_on_segment(
                pv[0], pv[1], port.p1, port.p2, port_tol
            ):
                matched.append(e_idx)
        bindings.append(LumpedPortBinding(port=port, edge_indices=matched))

    return RWGMesh(
        vertices=verts,
        triangles=tris,
        tri_areas=areas,
        t_plus=np.asarray(t_plus_l, dtype=np.int32),
        t_minus=np.asarray(t_minus_l, dtype=np.int32),
        v_plus=np.asarray(v_plus_l, dtype=np.int32),
        v_minus=np.asarray(v_minus_l, dtype=np.int32),
        edge_v0=np.asarray(ev0_l, dtype=np.int32),
        edge_v1=np.asarray(ev1_l, dtype=np.int32),
        edge_lengths=np.asarray(elen_l, dtype=np.float64),
        periodic_shift=np.asarray(pshift_l, dtype=np.int32),
        lumped_bindings=bindings,
        plane_index=plane_index,
        interface_idx=interface_idx,
    )
