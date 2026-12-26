"""Figure 1 Image-to-Geometry Tracer & Automated Symmetry Analyzer.

Converts a cropped top-view unit-cell PNG/JPG (e.g., Figure 1 of a published paper)
into a clean, conformal Shapely Polygon/MultiPolygon (with holes) scaled to
[-Px/2, Px/2] x [-Py/2, Py/2] meters, ready for immediate RWG EFIE-MoM simulation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import contourpy
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage
from shapely import affinity
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union


SegmentationMode = Literal["auto", "dark", "light", "hsv_gold"]


@dataclass
class SymmetryAnalysis:
    """Quantitative geometric symmetry metrics (IoU in [0, 1]) for cross-pol prediction."""

    c4_iou: float                    # 90-deg rotation IoU
    mirror_x_iou: float              # Reflection across y-axis (x -> -x) IoU
    mirror_y_iou: float              # Reflection across x-axis (y -> -y) IoU
    mirror_diag_pos_iou: float       # Reflection across y = +x IoU
    mirror_diag_neg_iou: float       # Reflection across y = -x IoU
    is_c4_symmetric: bool
    breaks_xy_mirror_symmetry: bool
    cross_pol_risk: str              # "LOW", "MODERATE", or "HIGH"


@dataclass
class TracedGeometryResult:
    """Result of tracing a published unit-cell image into vector Shapely geometry."""

    geometry: BaseGeometry
    period_x_m: float
    period_y_m: float
    fill_fraction: float
    num_polygons: int
    num_holes: int
    symmetry: SymmetryAnalysis
    binary_mask: np.ndarray          # (H, W) bool mask (origin top-left matching image)
    source_rgb: np.ndarray           # (H, W, 3) uint8

    def save_overlay_preview(self, path: Path | str) -> Path:
        """Save side-by-side Figure 1 input vs. traced vector Shapely outline preview."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.3), constrained_layout=True)

        ax1.imshow(self.source_rgb)
        ax1.set_title("Input Unit-Cell Image")
        ax1.axis("off")

        scale = 1e6 if self.period_x_m < 1e-3 else 1e3
        unit = "µm" if self.period_x_m < 1e-3 else "mm"
        hx = 0.5 * self.period_x_m * scale
        hy = 0.5 * self.period_y_m * scale
        ax2.imshow(self.source_rgb, extent=[-hx, hx, -hy, hy], alpha=0.35)

        polys = (
            [self.geometry]
            if isinstance(self.geometry, Polygon)
            else list(self.geometry.geoms)
            if isinstance(self.geometry, MultiPolygon)
            else []
        )
        for poly in polys:
            xs, ys = poly.exterior.xy
            ax2.fill(np.asarray(xs) * scale, np.asarray(ys) * scale, facecolor="#D55E00", alpha=0.45, edgecolor="#0072B2", linewidth=1.4)
            for hole in poly.interiors:
                hxs, hys = hole.xy
                ax2.fill(np.asarray(hxs) * scale, np.asarray(hys) * scale, facecolor="white", alpha=0.85, edgecolor="#0072B2", linewidth=1.0)

        ax2.set_xlim(-hx, hx)
        ax2.set_ylim(-hy, hy)
        ax2.set_aspect("equal")
        ax2.set_xlabel(f"x ({unit})")
        ax2.set_ylabel(f"y ({unit})")
        ax2.set_title(
            f"Traced Vector ({self.num_polygons} poly, {self.num_holes} holes)\n"
            f"Cross-Pol Risk: {self.symmetry.cross_pol_risk}"
        )
        fig.savefig(p, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return p


def _iou(g1: BaseGeometry, g2: BaseGeometry) -> float:
    if g1.is_empty and g2.is_empty:
        return 1.0
    u = g1.union(g2).area
    if u < 1e-24:
        return 0.0
    return float(g1.intersection(g2).area / u)


def analyze_geometry_symmetry(
    geom: BaseGeometry,
    *,
    tol_iou: float = 0.92,
) -> SymmetryAnalysis:
    """Quantify C4, x/y mirror, and diagonal mirror symmetries of a 2D unit-cell resonator."""
    g_rot90 = affinity.rotate(geom, 90.0, origin=(0.0, 0.0))
    g_mx = affinity.scale(geom, xfact=-1.0, yfact=1.0, origin=(0.0, 0.0))
    g_my = affinity.scale(geom, xfact=1.0, yfact=-1.0, origin=(0.0, 0.0))
    # Reflection across y = +x: rotate -45, flip y, rotate +45
    g_dp = affinity.rotate(
        affinity.scale(affinity.rotate(geom, -45.0, origin=(0.0, 0.0)), xfact=1.0, yfact=-1.0, origin=(0.0, 0.0)),
        45.0,
        origin=(0.0, 0.0),
    )
    g_dn = affinity.rotate(
        affinity.scale(affinity.rotate(geom, 45.0, origin=(0.0, 0.0)), xfact=1.0, yfact=-1.0, origin=(0.0, 0.0)),
        -45.0,
        origin=(0.0, 0.0),
    )

    c4 = _iou(geom, g_rot90)
    mx = _iou(geom, g_mx)
    my = _iou(geom, g_my)
    dp = _iou(geom, g_dp)
    dn = _iou(geom, g_dn)

    is_c4 = c4 >= tol_iou
    breaks_xy = (mx < tol_iou) and (my < tol_iou)

    if breaks_xy and (dp >= 0.85 or dn >= 0.85):
        # Classic diagonal-mirror polarization converter signature (e.g. cut-wire, L-shape, 45-deg SRR)
        risk = "HIGH"
    elif breaks_xy:
        risk = "MODERATE"
    else:
        risk = "LOW"

    return SymmetryAnalysis(
        c4_iou=c4,
        mirror_x_iou=mx,
        mirror_y_iou=my,
        mirror_diag_pos_iou=dp,
        mirror_diag_neg_iou=dn,
        is_c4_symmetric=is_c4,
        breaks_xy_mirror_symmetry=breaks_xy,
        cross_pol_risk=risk,
    )


def _otsu_threshold(gray: np.ndarray) -> float:
    """Compute Otsu optimal bimodal threshold on float array in [0, 1]."""
    hist, bin_edges = np.histogram(gray.ravel(), bins=256, range=(0.0, 1.0))
    hist = hist.astype(np.float64)
    total = np.sum(hist)
    if total == 0:
        return 0.5
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    w0 = np.cumsum(hist)
    w1 = total - w0
    mu0 = np.cumsum(hist * centers) / np.maximum(w0, 1e-12)
    mu_tot = np.sum(hist * centers) / total
    mu1 = (mu_tot * total - np.cumsum(hist * centers)) / np.maximum(w1, 1e-12)
    between_var = w0 * w1 * ((mu0 - mu1) ** 2)
    return float(centers[int(np.argmax(between_var))])


def _segment_image(
    rgb: np.ndarray,
    mode: SegmentationMode,
    threshold: float | None,
) -> np.ndarray:
    """Segment metallic resonator foreground mask from an RGB unit-cell image."""
    r = rgb[:, :, 0].astype(np.float64) / 255.0
    g = rgb[:, :, 1].astype(np.float64) / 255.0
    b = rgb[:, :, 2].astype(np.float64) / 255.0

    if mode == "hsv_gold":
        # Metallic copper / gold / yellow / orange resonators drawn on green/blue/grey substrates:
        # High saturation + warm hue (R > B and R >= 0.35, G >= 0.25)
        cmax = np.maximum(np.maximum(r, g), b)
        cmin = np.minimum(np.minimum(r, g), b)
        sat = np.where(cmax > 1e-6, (cmax - cmin) / np.maximum(cmax, 1e-6), 0.0)
        return (sat > 0.25) & (r > b + 0.12) & (r > 0.35) & (g > 0.20)

    gray = 0.299 * r + 0.587 * g + 0.114 * b
    thr = _otsu_threshold(gray) if threshold is None else float(threshold)
    if mode == "dark":
        return gray < thr
    if mode == "light":
        return gray > thr

    # Auto mode: assume unit-cell border pixels belong mostly to the dielectric background
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_median = float(np.median(border))
    return (gray < thr) if bg_median >= thr else (gray > thr)


def trace_unit_cell_image(
    image_path: Path | str,
    period_x_m: float,
    period_y_m: float,
    *,
    mode: SegmentationMode = "auto",
    threshold: float | None = None,
    simplify_tol_ratio: float = 0.005,
    min_area_ratio: float = 0.002,
    morph_clean: bool = True,
) -> TracedGeometryResult:
    """Trace a cropped Figure 1 unit-cell image into clean Shapely polygons in meters.

    Parameters
    ----------
    image_path : Path | str
        Path to PNG/JPG unit-cell top-view image (cropped to exact unit-cell boundary).
    period_x_m, period_y_m : float
        Physical unit-cell periodicity in meters.
    mode : "auto" | "dark" | "light" | "hsv_gold"
        Foreground segmentation strategy. "hsv_gold" targets copper/gold patches on colored substrates.
    threshold : float | None
        Optional manual grayscale threshold in [0, 1] (overrides Otsu).
    simplify_tol_ratio : float
        Douglas-Peucker simplification tolerance as a fraction of max(Px, Py).
    min_area_ratio : float
        Discard noise islands smaller than min_area_ratio * (Px * Py).
    morph_clean : bool
        Apply 3x3 morphological opening/closing to suppress tiny pixel artifacts.
    """
    img = Image.open(str(image_path)).convert("RGB")
    rgb = np.asarray(img, dtype=np.uint8)
    h, w, _ = rgb.shape

    mask = _segment_image(rgb, mode=mode, threshold=threshold)
    if morph_clean and min(h, w) >= 24:
        mask = ndimage.binary_opening(mask, iterations=1)
        mask = ndimage.binary_closing(mask, iterations=1)

    # Pad by 1 pixel of False so shapes touching the unit-cell border form closed contours
    padded = np.zeros((h + 2, w + 2), dtype=np.float64)
    padded[1:-1, 1:-1] = mask.astype(np.float64)

    # Physical coordinates of padded pixel centers (image row 0 -> y = +Py/2, row h-1 -> y = -Py/2)
    dx = period_x_m / w
    dy = period_y_m / h
    xs = (np.arange(w + 2) - 0.5) * dx - 0.5 * period_x_m
    ys = 0.5 * period_y_m - (np.arange(h + 2) - 0.5) * dy

    # Use compiled C++ contourpy marching-squares with exact exterior + hole hierarchy
    cgen = contourpy.contour_generator(
        x=xs,
        y=ys,
        z=padded,
        fill_type=contourpy.FillType.OuterOffset,
    )
    filled = cgen.filled(0.5, 1.5)
    polys: list[Polygon] = []
    min_area = min_area_ratio * period_x_m * period_y_m
    simp_tol = simplify_tol_ratio * max(period_x_m, period_y_m)

    # OuterOffset returns (list_of_vertex_arrays, list_of_offset_arrays) per polygon-with-holes
    verts_list, offsets_list = filled[0], filled[1]
    for verts, offsets in zip(verts_list, offsets_list):
        ext = verts[offsets[0] : offsets[1]]
        if len(ext) < 3:
            continue
        holes = [
            verts[offsets[k] : offsets[k + 1]]
            for k in range(1, len(offsets) - 1)
            if (offsets[k + 1] - offsets[k]) >= 3
        ]
        poly = Polygon(ext, holes).buffer(0)
        if poly.area < min_area:
            continue
        if simp_tol > 0.0:
            poly = poly.simplify(simp_tol, preserve_topology=True).buffer(0)
        if not poly.is_empty and poly.area >= min_area:
            if isinstance(poly, Polygon):
                polys.append(poly)
            elif isinstance(poly, MultiPolygon):
                polys.extend([g for g in poly.geoms if g.area >= min_area])

    geom: BaseGeometry = unary_union(polys).buffer(0) if polys else Polygon()
    final_polys = (
        [geom]
        if isinstance(geom, Polygon) and not geom.is_empty
        else list(geom.geoms)
        if isinstance(geom, MultiPolygon)
        else []
    )
    n_holes = sum(len(p.interiors) for p in final_polys)
    fill_frac = float(geom.area / (period_x_m * period_y_m)) if not geom.is_empty else 0.0
    sym = analyze_geometry_symmetry(geom)

    return TracedGeometryResult(
        geometry=geom,
        period_x_m=period_x_m,
        period_y_m=period_y_m,
        fill_fraction=fill_frac,
        num_polygons=len(final_polys),
        num_holes=n_holes,
        symmetry=sym,
        binary_mask=mask,
        source_rgb=rgb,
    )
