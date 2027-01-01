"""Fabrication-ready density filters, Heaviside projections, symmetry operators & CAD contour extractor.

Every filter and projection provides both forward evaluation and exact analytical reverse-mode
Vector-Jacobian Products (VJPs) so gradient-based topology optimization runs identically on
NumPy/SciPy (CPU) and JAX (CPU/GPU).
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from shapely.geometry import Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

SymmetryMode = Literal["none", "mirror_x", "mirror_y", "mirror_xy", "c4"]


def conic_filter_kernel(nx: int, ny: int, radius_px: float) -> np.ndarray:
    """Build normalized periodic 2D conic (linear hat) filter kernel of shape (nx, ny) for FFT convolution."""
    if radius_px <= 0.0:
        k = np.zeros((nx, ny), dtype=np.float64)
        k[0, 0] = 1.0
        return k
    ix = np.fft.fftfreq(nx) * nx
    iy = np.fft.fftfreq(ny) * ny
    xx, yy = np.meshgrid(ix, iy, indexing="ij")
    dist = np.hypot(xx, yy)
    w = np.maximum(0.0, 1.0 - dist / radius_px)
    w_sum = float(np.sum(w))
    return w / max(w_sum, 1e-30)


def apply_periodic_filter(rho: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Convolve 2D periodic density `rho` with normalized symmetric `kernel` via 2D real FFT."""
    out = np.fft.irfft2(np.fft.rfft2(rho) * np.fft.rfft2(kernel), s=rho.shape)
    return np.asarray(out, dtype=np.float64)


def apply_periodic_filter_vjp(grad_out: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Exact reverse-mode VJP of `apply_periodic_filter` (self-adjoint for symmetric conic kernel)."""
    out = np.fft.irfft2(np.fft.rfft2(grad_out) * np.conj(np.fft.rfft2(kernel)), s=grad_out.shape)
    return np.asarray(out, dtype=np.float64)


def enforce_symmetry(rho: np.ndarray, symmetry: SymmetryMode = "none") -> np.ndarray:
    """Project a 2D unit-cell density array onto a requested point-group symmetry."""
    if symmetry == "none":
        return np.asarray(rho, dtype=np.float64)
    arr = np.asarray(rho, dtype=np.float64)
    if symmetry == "mirror_x":
        return 0.5 * (arr + arr[::-1, :])
    if symmetry == "mirror_y":
        return 0.5 * (arr + arr[:, ::-1])
    if symmetry == "mirror_xy":
        a = 0.5 * (arr + arr[::-1, :])
        return 0.5 * (a + a[:, ::-1])
    if symmetry == "c4":
        if arr.shape[0] != arr.shape[1]:
            raise ValueError(f"C4 symmetry requires square grid, got shape {arr.shape}.")
        # Average over full D4 dihedral orbit (4 rotations + mirrors => polarization-insensitive!)
        r0 = arr
        r1 = np.rot90(arr, 1)
        r2 = np.rot90(arr, 2)
        r3 = np.rot90(arr, 3)
        c4 = 0.25 * (r0 + r1 + r2 + r3)
        return 0.5 * (c4 + c4.T)
    raise ValueError(f"Unknown symmetry mode: {symmetry!r}")


def enforce_symmetry_vjp(grad_out: np.ndarray, symmetry: SymmetryMode = "none") -> np.ndarray:
    """Exact VJP of `enforce_symmetry` (orthogonal projection onto invariant subspace is self-adjoint)."""
    return enforce_symmetry(grad_out, symmetry=symmetry)


def heaviside_projection(
    rho_tilde: np.ndarray,
    beta: float,
    eta: float = 0.5,
) -> np.ndarray:
    """Smooth threshold projection pushing filtered densities smoothly toward binary {0, 1}."""
    if beta <= 1e-6:
        return np.clip(rho_tilde, 0.0, 1.0)
    t_eta = math.tanh(beta * eta)
    denom = t_eta + math.tanh(beta * (1.0 - eta))
    return (t_eta + np.tanh(beta * (rho_tilde - eta))) / max(denom, 1e-30)


def heaviside_projection_grad(
    rho_tilde: np.ndarray,
    beta: float,
    eta: float = 0.5,
) -> np.ndarray:
    """Exact analytical elementwise derivative d(rho_bar) / d(rho_tilde)."""
    if beta <= 1e-6:
        return np.ones_like(rho_tilde, dtype=np.float64)
    denom = math.tanh(beta * eta) + math.tanh(beta * (1.0 - eta))
    sech2 = 1.0 / (np.cosh(beta * (rho_tilde - eta)) ** 2)
    return (beta * sech2) / max(denom, 1e-30)


def binarization_metric(rho_bar: np.ndarray) -> float:
    """Measure of binary crispness in [0, 1]: 1.0 = perfectly binary {0, 1}, 0.0 = uniform 0.5 gray."""
    mnd = float(4.0 * np.mean(rho_bar * (1.0 - rho_bar)))
    return float(np.clip(1.0 - mnd, 0.0, 1.0))


def erosion_dilation_triplet(
    rho_tilde: np.ndarray,
    beta: float,
    delta_eta: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (eroded, nominal, dilated) projected densities for fabrication over/under-etch robustness."""
    eroded = heaviside_projection(rho_tilde, beta=beta, eta=min(0.9, 0.5 + delta_eta))
    nominal = heaviside_projection(rho_tilde, beta=beta, eta=0.5)
    dilated = heaviside_projection(rho_tilde, beta=beta, eta=max(0.1, 0.5 - delta_eta))
    return eroded, nominal, dilated


def density_to_shapely_geometry(
    rho: np.ndarray,
    px_m: float,
    py_m: float,
    *,
    threshold: float = 0.5,
    simplify_tol_m: float | None = None,
) -> BaseGeometry:
    """Extract clean conformal Shapely polygons (preserving holes) from a 2D unit-cell density grid.

    Uses `contourpy` marching squares on a zero-padded grid so features touching the unit-cell
    boundary close cleanly and clip accurately to `[-px/2, px/2] x [-py/2, py/2]`.
    """
    from contourpy import FillType, contour_generator

    nx, ny = rho.shape
    dx = px_m / nx
    dy = py_m / ny

    # Pad with 1-pixel zero border so closed contours always form valid polygons
    padded = np.zeros((nx + 2, ny + 2), dtype=np.float64)
    padded[1:-1, 1:-1] = rho

    xs = np.linspace(-0.5 * px_m - 0.5 * dx, 0.5 * px_m + 0.5 * dx, nx + 2)
    ys = np.linspace(-0.5 * py_m - 0.5 * dy, 0.5 * py_m + 0.5 * dy, ny + 2)
    # contourpy expects z[y_idx, x_idx] => transpose padded
    cg = contour_generator(x=xs, y=ys, z=padded.T, fill_type=FillType.OuterCode)
    filled = cg.filled(threshold, float(np.max(padded)) + 1.0)

    cell = box(-0.5 * px_m, -0.5 * py_m, 0.5 * px_m, 0.5 * py_m)
    polys: list[Polygon] = []

    if filled and len(filled[0]) > 0:
        for coords, codes in zip(filled[0], filled[1]):
            # Split OuterCode rings by MOVETO (code == 1)
            starts = [i for i, c in enumerate(codes) if int(c) == 1]
            rings: list[np.ndarray] = []
            for k, s in enumerate(starts):
                e = starts[k + 1] if k + 1 < len(starts) else len(coords)
                if e - s >= 4:
                    rings.append(coords[s:e])
            if not rings:
                continue
            ext = rings[0]
            holes = rings[1:] if len(rings) > 1 else []
            poly = Polygon(ext, holes)
            if not poly.is_valid:
                poly = poly.buffer(0.0)
            if not poly.is_empty and poly.area > 0.25 * dx * dy:
                polys.append(poly)

    if not polys:
        return Polygon()

    merged = unary_union(polys).intersection(cell)
    tol = 0.25 * min(dx, dy) if simplify_tol_m is None else simplify_tol_m
    if tol > 0.0 and not merged.is_empty:
        merged = merged.simplify(tol, preserve_topology=True)
    return merged
