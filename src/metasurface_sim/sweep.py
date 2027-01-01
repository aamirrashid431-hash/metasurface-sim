"""Parametric sweep and oblique angular stability engine for metasurface-sim."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from metasurface_sim.benchmark import SolverName, extract_metric_series
from metasurface_sim.geometry.cad import MetasurfaceStack
from metasurface_sim.solvers.aperture_mfie import solve_aperture_mfie
from metasurface_sim.solvers.fem_ngsolve import solve_fem_ngsolve
from metasurface_sim.solvers.rcwa import solve_rcwa
from metasurface_sim.solvers.rwg_mom import SimulationResult, solve_rwg_mom


@dataclass
class ParametricSweepResult:
    """Container for a 1D parametric or oblique-incidence sweep across frequencies."""

    param_name: str
    param_unit: str
    param_values: np.ndarray            # (Np,) float64
    freqs_ghz: np.ndarray               # (Nf,) float64
    solver: SolverName
    results: list[SimulationResult] = field(default_factory=list, repr=False)
    elapsed_s: float = 0.0

    def metric_grid(self, metric: str = "a_true_x") -> np.ndarray:
        """Return 2D array of shape (Np, Nf) for any SimulationResult metric."""
        rows = [extract_metric_series(r, metric) for r in self.results]
        return np.vstack(rows)

    def peak_frequencies(self, metric: str = "a_true_x", *, find_dip: bool = False) -> np.ndarray:
        """Track resonance peak (or reflection dip) frequency in GHz across parameter values."""
        grid = self.metric_grid(metric)
        idxs = np.argmin(grid, axis=1) if find_dip else np.argmax(grid, axis=1)
        return self.freqs_ghz[idxs]

    def bandwidth_summary(
        self,
        metric: str = "a_true_x",
        *,
        threshold: float = 0.90,
    ) -> list[dict[str, float]]:
        """Compute continuous bandwidth (GHz) and fractional bandwidth (%) above threshold for each step."""
        grid = self.metric_grid(metric)
        out: list[dict[str, float]] = []
        df = float(self.freqs_ghz[1] - self.freqs_ghz[0]) if self.freqs_ghz.shape[0] > 1 else 0.0
        for i, pval in enumerate(self.param_values):
            row = grid[i]
            above = np.nonzero(row >= threshold)[0]
            if above.size == 0:
                bw = 0.0
                fbw = 0.0
                f_lo, f_hi = float("nan"), float("nan")
            else:
                f_lo = float(self.freqs_ghz[above[0]])
                f_hi = float(self.freqs_ghz[above[-1]])
                bw = max(f_hi - f_lo, df if above.size >= 1 else 0.0)
                f_mid = 0.5 * (f_lo + f_hi)
                fbw = 100.0 * bw / max(f_mid, 1e-12)
            out.append(
                {
                    "param": float(pval),
                    "max_val": float(np.max(row)),
                    "f_peak_ghz": float(self.freqs_ghz[int(np.argmax(row))]),
                    "f_lo_ghz": f_lo,
                    "f_hi_ghz": f_hi,
                    "bw_ghz": bw,
                    "fbw_pct": fbw,
                }
            )
        return out

    def save_csv(self, path: Path | str, metric: str = "a_true_x") -> Path:
        """Export 2D sweep matrix as CSV with first column = freq_ghz and columns per parameter value."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        grid = self.metric_grid(metric)  # (Np, Nf)
        header_cols = ["freq_ghz"] + [f"{self.param_name}_{v:g}" for v in self.param_values]
        arr = np.column_stack([self.freqs_ghz, grid.T])
        np.savetxt(p, arr, delimiter=",", header=",".join(header_cols), comments="", fmt="%.6f")
        return p


def _dispatch_solver(
    stack: MetasurfaceStack,
    freqs_ghz: np.ndarray,
    solver: SolverName,
    theta_deg: float,
    phi_deg: float,
    solver_kwargs: dict[str, Any],
) -> SimulationResult:
    if solver == "rwg_mom":
        return solve_rwg_mom(stack, freqs_ghz, theta_deg=theta_deg, phi_deg=phi_deg, **solver_kwargs)
    if solver == "aperture_mfie":
        return solve_aperture_mfie(stack, freqs_ghz, theta_deg=theta_deg, phi_deg=phi_deg, **solver_kwargs)
    if solver == "rcwa":
        return solve_rcwa(stack, freqs_ghz, theta_deg=theta_deg, phi_deg=phi_deg, **solver_kwargs)
    if solver == "fem":
        return solve_fem_ngsolve(stack, freqs_ghz, theta_deg=theta_deg, phi_deg=phi_deg, **solver_kwargs)
    raise ValueError(f"Unknown solver {solver!r}")


def run_parametric_sweep(
    builder: Callable[[float], MetasurfaceStack],
    param_name: str,
    param_values: Sequence[float] | np.ndarray,
    freqs_ghz: Sequence[float] | np.ndarray,
    *,
    param_unit: str = "",
    solver: SolverName = "rwg_mom",
    theta_deg: float = 0.0,
    phi_deg: float = 0.0,
    solver_kwargs: dict[str, Any] | None = None,
) -> ParametricSweepResult:
    """Sweep any geometry or material parameter by calling builder(val) -> MetasurfaceStack."""
    t0 = time.perf_counter()
    pvals = np.asarray(param_values, dtype=np.float64)
    freqs = np.asarray(freqs_ghz, dtype=np.float64)
    kw = dict(solver_kwargs or {})

    results: list[SimulationResult] = []
    for v in pvals:
        stack = builder(float(v))
        results.append(_dispatch_solver(stack, freqs, solver, theta_deg, phi_deg, kw))

    return ParametricSweepResult(
        param_name=param_name,
        param_unit=param_unit,
        param_values=pvals,
        freqs_ghz=freqs,
        solver=solver,
        results=results,
        elapsed_s=time.perf_counter() - t0,
    )


def run_angular_sweep(
    stack: MetasurfaceStack,
    freqs_ghz: Sequence[float] | np.ndarray,
    thetas_deg: Sequence[float] | np.ndarray = (0.0, 15.0, 30.0, 45.0, 60.0),
    *,
    phi_deg: float = 0.0,
    solver: SolverName = "rwg_mom",
    solver_kwargs: dict[str, Any] | None = None,
) -> ParametricSweepResult:
    """Evaluate oblique-incidence angular stability across polar angles theta_deg (both TM & TE)."""
    t0 = time.perf_counter()
    thetas = np.asarray(thetas_deg, dtype=np.float64)
    freqs = np.asarray(freqs_ghz, dtype=np.float64)
    kw = dict(solver_kwargs or {})

    results: list[SimulationResult] = []
    for th in thetas:
        results.append(_dispatch_solver(stack, freqs, solver, float(th), phi_deg, kw))

    return ParametricSweepResult(
        param_name="theta",
        param_unit="deg",
        param_values=thetas,
        freqs_ghz=freqs,
        solver=solver,
        results=results,
        elapsed_s=time.perf_counter() - t0,
    )
