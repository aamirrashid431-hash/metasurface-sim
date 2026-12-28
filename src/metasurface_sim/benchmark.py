"""Quantitative benchmark, Touchstone (.s2p/.s4p), digitized-CSV, convergence & cross-validation harness."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from metasurface_sim.geometry.cad import MetasurfaceStack
from metasurface_sim.solvers.aperture_mfie import solve_aperture_mfie
from metasurface_sim.solvers.fem_ngsolve import solve_fem_ngsolve
from metasurface_sim.solvers.rcwa import solve_rcwa
from metasurface_sim.solvers.rwg_mom import SimulationResult, solve_rwg_mom

SolverName = Literal["rwg_mom", "aperture_mfie", "rcwa", "fem"]


# =============================================================================
# Touchstone (.s2p / .s4p) Reader & Writer (CST Studio / HFSS Compatible)
# =============================================================================


@dataclass
class TouchstoneData:
    """Parsed Touchstone S-parameter matrix of shape (Nf, Np, Np)."""

    freqs_ghz: np.ndarray     # (Nf,) float64 in GHz
    s_matrix: np.ndarray      # (Nf, Np, Np) complex128
    z0_ohm: float = 50.0
    n_ports: int = 2
    source_path: str = ""

    def to_jones_dict(self) -> dict[str, np.ndarray]:
        """Map 2-port (grounded Floquet Zmax: pol1=x, pol2=y) or 4-port (Zmax/Zmin x,y) S-matrix to Jones R/T."""
        out: dict[str, np.ndarray] = {
            "r_xx": self.s_matrix[:, 0, 0],
            "r_xy": self.s_matrix[:, 0, 1],
            "r_yx": self.s_matrix[:, 1, 0],
            "r_yy": self.s_matrix[:, 1, 1],
        }
        if self.n_ports >= 4:
            out["t_xx"] = self.s_matrix[:, 2, 0]
            out["t_xy"] = self.s_matrix[:, 2, 1]
            out["t_yx"] = self.s_matrix[:, 3, 0]
            out["t_yy"] = self.s_matrix[:, 3, 1]
        else:
            zeros = np.zeros_like(out["r_xx"])
            out["t_xx"] = zeros
            out["t_xy"] = zeros
            out["t_yx"] = zeros
            out["t_yy"] = zeros

        abs_rxx2 = np.abs(out["r_xx"]) ** 2
        abs_ryx2 = np.abs(out["r_yx"]) ** 2
        abs_txx2 = np.abs(out["t_xx"]) ** 2
        abs_tyx2 = np.abs(out["t_yx"]) ** 2
        out["a_co_x"] = 1.0 - abs_rxx2 - abs_txx2
        out["a_true_x"] = 1.0 - abs_rxx2 - abs_ryx2 - abs_txx2 - abs_tyx2
        out["pcr_x"] = np.where(
            abs_rxx2 + abs_ryx2 > 1e-24,
            abs_ryx2 / np.maximum(abs_rxx2 + abs_ryx2, 1e-24),
            0.0,
        )
        return out


def _pair_to_complex(a: np.ndarray, b: np.ndarray, fmt: str) -> np.ndarray:
    fmt_u = fmt.upper()
    if fmt_u == "RI":
        return a + 1j * b
    if fmt_u == "MA":
        rad = np.radians(b)
        return a * (np.cos(rad) + 1j * np.sin(rad))
    if fmt_u == "DB":
        mag = np.power(10.0, a / 20.0)
        rad = np.radians(b)
        return mag * (np.cos(rad) + 1j * np.sin(rad))
    raise ValueError(f"Unsupported Touchstone format {fmt!r}. Expected RI, MA, or DB.")


def load_touchstone(path: Path | str, n_ports: int | None = None) -> TouchstoneData:
    """Load a Touchstone 1.0 .s2p or .s4p file (RI, MA, or DB format; Hz/kHz/MHz/GHz)."""
    p = Path(path)
    if n_ports is None:
        ext = p.suffix.lower()
        if ext.startswith(".s") and ext.endswith("p") and ext[2:-1].isdigit():
            n_ports = int(ext[2:-1])
        else:
            n_ports = 2

    freq_scale = 1.0  # multiplier to GHz
    fmt = "MA"
    z0 = 50.0
    tokens: list[float] = []

    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("!", 1)[0].strip()
        if not line:
            continue
        if line.startswith("#"):
            parts = line[1:].strip().upper().split()
            i = 0
            while i < len(parts):
                tok = parts[i]
                if tok == "HZ":
                    freq_scale = 1e-9
                elif tok == "KHZ":
                    freq_scale = 1e-6
                elif tok == "MHZ":
                    freq_scale = 1e-3
                elif tok == "GHZ":
                    freq_scale = 1.0
                elif tok in ("RI", "MA", "DB"):
                    fmt = tok
                elif tok == "R" and i + 1 < len(parts):
                    z0 = float(parts[i + 1])
                    i += 1
                i += 1
            continue
        for tok in line.split():
            tokens.append(float(tok))

    row_len = 1 + 2 * n_ports * n_ports
    if len(tokens) == 0 or len(tokens) % row_len != 0:
        raise ValueError(
            f"Touchstone file {p} has {len(tokens)} numeric values, not divisible by {row_len} for {n_ports}-port data."
        )

    arr = np.asarray(tokens, dtype=np.float64).reshape(-1, row_len)
    freqs_ghz = arr[:, 0] * freq_scale
    nf = freqs_ghz.shape[0]
    s_mat = np.zeros((nf, n_ports, n_ports), dtype=np.complex128)

    if n_ports == 2:
        # Touchstone 2-port order: S11, S21, S12, S22
        s_mat[:, 0, 0] = _pair_to_complex(arr[:, 1], arr[:, 2], fmt)
        s_mat[:, 1, 0] = _pair_to_complex(arr[:, 3], arr[:, 4], fmt)
        s_mat[:, 0, 1] = _pair_to_complex(arr[:, 5], arr[:, 6], fmt)
        s_mat[:, 1, 1] = _pair_to_complex(arr[:, 7], arr[:, 8], fmt)
    else:
        # Touchstone >= 3-port order: row-major S11, S12, ..., S1N, S21, ...
        col = 1
        for r in range(n_ports):
            for c in range(n_ports):
                s_mat[:, r, c] = _pair_to_complex(arr[:, col], arr[:, col + 1], fmt)
                col += 2

    return TouchstoneData(
        freqs_ghz=freqs_ghz,
        s_matrix=s_mat,
        z0_ohm=z0,
        n_ports=n_ports,
        source_path=str(p),
    )


def save_touchstone(
    result: SimulationResult,
    path: Path | str,
    *,
    n_ports: int | None = None,
    fmt: Literal["RI", "MA", "DB"] = "RI",
) -> Path:
    """Export SimulationResult to CST/HFSS-compatible Touchstone .s2p or .s4p file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if n_ports is None:
        ext = p.suffix.lower()
        if ext == ".s4p":
            n_ports = 4
        elif ext == ".s2p":
            n_ports = 2
        else:
            has_trans = float(np.max(np.abs(result.t_xx)) + np.max(np.abs(result.t_yy))) > 1e-9
            n_ports = 4 if has_trans else 2

    def _fmt_val(z: complex) -> tuple[float, float]:
        if fmt == "RI":
            return float(z.real), float(z.imag)
        mag = abs(z)
        ang = math.degrees(math.atan2(z.imag, z.real))
        if fmt == "MA":
            return mag, ang
        return 20.0 * math.log10(max(mag, 1e-15)), ang

    lines = [
        f"! Exported by metasurface-sim ({result.stack_name})",
        f"! theta={result.theta_deg} deg, phi={result.phi_deg} deg",
        f"# GHz S {fmt} R 50",
    ]
    for i, f_ghz in enumerate(result.freqs_ghz):
        if n_ports == 2:
            # S11=r_xx, S21=r_yx, S12=r_xy, S22=r_yy
            entries = [result.r_xx[i], result.r_yx[i], result.r_xy[i], result.r_yy[i]]
            vals = " ".join(f"{a:.8e} {b:.8e}" for a, b in (_fmt_val(z) for z in entries))
            lines.append(f"{f_ghz:.8f} {vals}")
        elif n_ports == 4:
            # 4x4 Floquet S-matrix (ports 1,2 = Zmax x,y; ports 3,4 = Zmin x,y; symmetric top/bot assumed for S33/S44)
            mat = [
                [result.r_xx[i], result.r_xy[i], result.t_xx[i], result.t_xy[i]],
                [result.r_yx[i], result.r_yy[i], result.t_yx[i], result.t_yy[i]],
                [result.t_xx[i], result.t_xy[i], result.r_xx[i], result.r_xy[i]],
                [result.t_yx[i], result.t_yy[i], result.r_yx[i], result.r_yy[i]],
            ]
            for r_idx, row in enumerate(mat):
                vals = " ".join(f"{a:.8e} {b:.8e}" for a, b in (_fmt_val(z) for z in row))
                prefix = f"{f_ghz:.8f} " if r_idx == 0 else "           "
                lines.append(prefix + vals)
        else:
            raise ValueError(f"Only 2-port (.s2p) and 4-port (.s4p) export are supported, got {n_ports}.")

    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


# =============================================================================
# Digitized Paper CSV Loader & Quantitative Curve Comparison
# =============================================================================


def load_digitized_csv(
    path: Path | str,
    *,
    freq_col: int = 0,
    val_col: int = 1,
    freq_scale_to_ghz: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Load a digitized curve CSV (e.g. WebPlotDigitizer export) as sorted (freqs_ghz, values)."""
    rows: list[tuple[float, float]] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [tok.strip() for tok in line.replace(";", ",").split(",")]
        if len(parts) <= max(freq_col, val_col):
            continue
        try:
            f = float(parts[freq_col]) * freq_scale_to_ghz
            v = float(parts[val_col])
        except ValueError:
            continue  # skip header row
        rows.append((f, v))

    if not rows:
        raise ValueError(f"No numeric (freq, value) pairs found in {path}")
    rows.sort(key=lambda item: item[0])
    arr = np.asarray(rows, dtype=np.float64)
    return arr[:, 0], arr[:, 1]


def extract_metric_series(result: SimulationResult, metric: str) -> np.ndarray:
    """Extract a named real-valued 1D curve from SimulationResult."""
    m = metric.strip().lower()
    mapping = {
        "a_true_x": result.a_true_x,
        "a_true_y": result.a_true_y,
        "a_co_x": result.a_co_x,
        "a_co_y": result.a_co_y,
        "pcr_x": result.pcr_x,
        "pcr_y": result.pcr_y,
        "abs_rxx": np.abs(result.r_xx),
        "abs_ryx": np.abs(result.r_yx),
        "abs_rxy": np.abs(result.r_xy),
        "abs_ryy": np.abs(result.r_yy),
        "abs_txx": np.abs(result.t_xx),
        "abs_tyx": np.abs(result.t_yx),
        "abs_txy": np.abs(result.t_xy),
        "abs_tyy": np.abs(result.t_yy),
        "rxx_db": 20.0 * np.log10(np.maximum(np.abs(result.r_xx), 1e-12)),
        "ryx_db": 20.0 * np.log10(np.maximum(np.abs(result.r_yx), 1e-12)),
        "ar_ref_x_db": result.ar_ref_x_db,
        "at_lin_x": result.at_lin_x,
        "phase_diff_uv_deg": result.phase_diff_uv_deg,
    }
    if m not in mapping:
        raise ValueError(f"Unknown metric {metric!r}. Available: {', '.join(sorted(mapping))}")
    return np.asarray(mapping[m], dtype=np.float64)


@dataclass
class CurveComparison:
    """Quantitative agreement metrics between a simulated curve and a reference curve."""

    label_sim: str
    label_ref: str
    metric: str
    n_overlap_points: int
    rmse: float
    mae: float
    max_abs_error: float
    pearson_r: float
    peak_freq_sim_ghz: float
    peak_freq_ref_ghz: float
    peak_shift_ghz: float
    peak_shift_pct: float
    passed: bool
    tolerance_rmse: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "label_sim": self.label_sim,
            "label_ref": self.label_ref,
            "metric": self.metric,
            "n_overlap_points": self.n_overlap_points,
            "rmse": round(self.rmse, 6),
            "mae": round(self.mae, 6),
            "max_abs_error": round(self.max_abs_error, 6),
            "pearson_r": round(self.pearson_r, 6),
            "peak_freq_sim_ghz": round(self.peak_freq_sim_ghz, 4),
            "peak_freq_ref_ghz": round(self.peak_freq_ref_ghz, 4),
            "peak_shift_ghz": round(self.peak_shift_ghz, 4),
            "peak_shift_pct": round(self.peak_shift_pct, 3),
            "passed": self.passed,
            "tolerance_rmse": self.tolerance_rmse,
        }


def compare_curves(
    freqs_sim: np.ndarray,
    vals_sim: np.ndarray,
    freqs_ref: np.ndarray,
    vals_ref: np.ndarray,
    *,
    label_sim: str = "sim",
    label_ref: str = "ref",
    metric: str = "a_true_x",
    tolerance_rmse: float = 0.03,
    find_dip: bool = False,
) -> CurveComparison:
    """Compare two frequency-domain curves over their overlapping frequency range."""
    fs = np.asarray(freqs_sim, dtype=np.float64)
    vs = np.asarray(vals_sim, dtype=np.float64)
    fr = np.asarray(freqs_ref, dtype=np.float64)
    vr = np.asarray(vals_ref, dtype=np.float64)

    f_lo = max(float(np.min(fs)), float(np.min(fr)))
    f_hi = min(float(np.max(fs)), float(np.max(fr)))
    if f_hi <= f_lo:
        raise ValueError("No overlapping frequency range between simulation and reference curves.")

    # Evaluate on the overlapping reference grid (or simulation grid if finer)
    mask_ref = (fr >= f_lo - 1e-12) & (fr <= f_hi + 1e-12)
    f_eval = fr[mask_ref]
    if f_eval.shape[0] < 2:
        f_eval = np.linspace(f_lo, f_hi, max(len(fs), len(fr)))

    v_sim_i = np.interp(f_eval, fs, vs)
    v_ref_i = np.interp(f_eval, fr, vr)
    diff = v_sim_i - v_ref_i

    rmse = float(np.sqrt(np.mean(diff * diff)))
    mae = float(np.mean(np.abs(diff)))
    max_err = float(np.max(np.abs(diff)))

    std_s = float(np.std(v_sim_i))
    std_r = float(np.std(v_ref_i))
    if std_s < 1e-12 and std_r < 1e-12:
        pearson = 1.0 if max_err < 1e-9 else 0.0
    elif std_s < 1e-12 or std_r < 1e-12:
        pearson = 0.0
    else:
        pearson = float(np.corrcoef(v_sim_i, v_ref_i)[0, 1])

    idx_sim = int(np.argmin(v_sim_i) if find_dip else np.argmax(v_sim_i))
    idx_ref = int(np.argmin(v_ref_i) if find_dip else np.argmax(v_ref_i))
    fp_sim = float(f_eval[idx_sim])
    fp_ref = float(f_eval[idx_ref])
    shift = fp_sim - fp_ref
    shift_pct = 100.0 * abs(shift) / max(abs(fp_ref), 1e-12)

    return CurveComparison(
        label_sim=label_sim,
        label_ref=label_ref,
        metric=metric,
        n_overlap_points=int(f_eval.shape[0]),
        rmse=rmse,
        mae=mae,
        max_abs_error=max_err,
        pearson_r=pearson,
        peak_freq_sim_ghz=fp_sim,
        peak_freq_ref_ghz=fp_ref,
        peak_shift_ghz=shift,
        peak_shift_pct=shift_pct,
        passed=(rmse <= tolerance_rmse),
        tolerance_rmse=tolerance_rmse,
    )


@dataclass
class PaperAuditResult:
    """Audit comparing a claimed published absorption curve against both A_true and naive A_co."""

    cmp_vs_true: CurveComparison
    cmp_vs_co: CurveComparison
    suspected_omitted_cross_pol: bool
    max_pcr_sim: float
    verdict: str


def audit_claimed_absorption_curve(
    sim_result: SimulationResult,
    freqs_paper_ghz: np.ndarray,
    claimed_absorption: np.ndarray,
    *,
    pol: Literal["x", "y"] = "x",
) -> PaperAuditResult:
    """Detect whether a published paper's absorption curve actually matches naive A_co instead of A_true."""
    a_true = sim_result.a_true_x if pol == "x" else sim_result.a_true_y
    a_co = sim_result.a_co_x if pol == "x" else sim_result.a_co_y
    pcr = sim_result.pcr_x if pol == "x" else sim_result.pcr_y

    cmp_true = compare_curves(
        sim_result.freqs_ghz, a_true, freqs_paper_ghz, claimed_absorption,
        label_sim="A_true", label_ref="paper", metric=f"a_true_{pol}",
    )
    cmp_co = compare_curves(
        sim_result.freqs_ghz, a_co, freqs_paper_ghz, claimed_absorption,
        label_sim="A_co", label_ref="paper", metric=f"a_co_{pol}",
    )

    max_pcr = float(np.max(pcr))
    suspected = (max_pcr > 0.25) and (cmp_co.rmse < 0.5 * cmp_true.rmse) and (cmp_true.rmse > 0.10)
    if suspected:
        verdict = (
            f"DISCREPANCY DETECTED: Paper curve matches co-pol-only A_co (RMSE={cmp_co.rmse:.3f}) "
            f"far closer than true physical absorption A_true (RMSE={cmp_true.rmse:.3f}); "
            f"max PCR={max_pcr:.2f} indicates omitted cross-polarization reflection."
        )
    elif cmp_true.rmse <= 0.05:
        verdict = f"VERIFIED: Paper curve agrees closely with true physical absorption (RMSE={cmp_true.rmse:.3f})."
    else:
        verdict = (
            f"INCONCLUSIVE/MISMATCH: RMSE vs A_true={cmp_true.rmse:.3f}, vs A_co={cmp_co.rmse:.3f} "
            f"(check geometry/material parameters or dispersion)."
        )

    return PaperAuditResult(
        cmp_vs_true=cmp_true,
        cmp_vs_co=cmp_co,
        suspected_omitted_cross_pol=suspected,
        max_pcr_sim=max_pcr,
        verdict=verdict,
    )


# =============================================================================
# Automated Convergence Study & Multi-Solver Cross-Validation
# =============================================================================


@dataclass
class ConvergenceStep:
    parameter_name: str
    parameter_value: float | int
    num_dof: int
    elapsed_s: float
    delta_rmse_vs_prev: float | None
    delta_max_vs_prev: float | None


@dataclass
class ConvergenceReport:
    stack_name: str
    solver: SolverName
    metric: str
    steps: list[ConvergenceStep]
    converged: bool
    tolerance: float


def run_convergence_study(
    stack: MetasurfaceStack,
    freqs_ghz: np.ndarray | list[float],
    *,
    solver: SolverName = "rwg_mom",
    metric: str = "abs_rxx",
    param_values: list[int] | list[float] | None = None,
    theta_deg: float = 0.0,
    phi_deg: float = 0.0,
    tolerance: float = 0.015,
) -> ConvergenceReport:
    """Sweep harmonic truncation order or mesh density and quantify successive curve convergence."""
    steps: list[ConvergenceStep] = []
    prev_curve: np.ndarray | None = None

    if solver in ("rwg_mom", "aperture_mfie"):
        p_name = "n_harmonics"
        vals = param_values if param_values is not None else [8, 12, 16, 20]
    elif solver == "rcwa":
        p_name = "n_harmonics"
        vals = param_values if param_values is not None else [3, 5, 7]
    else:
        p_name = "maxh_m"
        p_max = max(stack.period_x_m, stack.period_y_m)
        vals = param_values if param_values is not None else [p_max / 4.0, p_max / 6.0, p_max / 8.0]

    for val in vals:
        if solver == "rwg_mom":
            res = solve_rwg_mom(stack, freqs_ghz, theta_deg=theta_deg, phi_deg=phi_deg, n_harmonics=int(val))
            dof = res.num_edges
        elif solver == "aperture_mfie":
            res = solve_aperture_mfie(stack, freqs_ghz, theta_deg=theta_deg, phi_deg=phi_deg, n_harmonics=int(val))
            dof = res.num_edges
        elif solver == "rcwa":
            res = solve_rcwa(stack, freqs_ghz, theta_deg=theta_deg, phi_deg=phi_deg, n_harmonics=int(val))
            dof = res.num_modes
        else:
            res = solve_fem_ngsolve(stack, freqs_ghz, theta_deg=theta_deg, phi_deg=phi_deg, maxh_m=float(val))
            dof = res.num_edges

        curve = extract_metric_series(res, metric)
        if prev_curve is None:
            d_rmse, d_max = None, None
        else:
            diff = curve - prev_curve
            d_rmse = float(np.sqrt(np.mean(diff * diff)))
            d_max = float(np.max(np.abs(diff)))

        steps.append(
            ConvergenceStep(
                parameter_name=p_name,
                parameter_value=val,
                num_dof=dof,
                elapsed_s=res.elapsed_s,
                delta_rmse_vs_prev=d_rmse,
                delta_max_vs_prev=d_max,
            )
        )
        prev_curve = curve

    last_delta = steps[-1].delta_rmse_vs_prev if steps else None
    converged = last_delta is not None and last_delta <= tolerance
    return ConvergenceReport(
        stack_name=stack.name,
        solver=solver,
        metric=metric,
        steps=steps,
        converged=converged,
        tolerance=tolerance,
    )


@dataclass
class CrossValidationReport:
    """Multi-solver cross-validation results and pairwise quantitative comparisons."""

    stack_name: str
    metric: str
    results: dict[str, SimulationResult] = field(default_factory=dict)
    comparisons: list[CurveComparison] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        return all(c.passed for c in self.comparisons)

    def to_markdown(self) -> str:
        lines = [
            f"### Cross-Solver Validation Report: `{self.stack_name}` (`{self.metric}`)",
            "",
            "| Solver | DOF / Modes | Runtime (s) | Max Passivity Viol. | Max Reciprocity Err. |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, res in self.results.items():
            dof = res.num_edges if res.num_edges > 0 else res.num_modes
            lines.append(
                f"| `{name}` | {dof} | {res.elapsed_s:.3f} | {res.max_passivity_violation:.2e} | {res.max_reciprocity_error:.2e} |"
            )
        lines.extend(
            [
                "",
                "| Pair | RMSE | Max Abs Err | Pearson r | Peak Shift (%) | Status |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for c in self.comparisons:
            status = "PASS" if c.passed else "FAIL"
            lines.append(
                f"| `{c.label_sim}` vs `{c.label_ref}` | {c.rmse:.4f} | {c.max_abs_error:.4f} | "
                f"{c.pearson_r:.4f} | {c.peak_shift_pct:.2f}% | **{status}** |"
            )
        return "\n".join(lines)


def cross_validate_solvers(
    stack: MetasurfaceStack,
    freqs_ghz: np.ndarray | list[float],
    *,
    solvers: list[SolverName] | None = None,
    metric: str = "abs_rxx",
    theta_deg: float = 0.0,
    phi_deg: float = 0.0,
    tolerance_rmse: float = 0.04,
    solver_kwargs: dict[str, dict[str, Any]] | None = None,
) -> CrossValidationReport:
    """Run multiple independent EM solvers on the same stack and cross-compare their curves."""
    chosen: list[SolverName] = solvers if solvers is not None else ["rwg_mom", "rcwa"]
    kwargs_map = solver_kwargs or {}
    results: dict[str, SimulationResult] = {}

    for s_name in chosen:
        kw = dict(kwargs_map.get(s_name, {}))
        if s_name == "rwg_mom":
            results[s_name] = solve_rwg_mom(stack, freqs_ghz, theta_deg=theta_deg, phi_deg=phi_deg, **kw)
        elif s_name == "aperture_mfie":
            results[s_name] = solve_aperture_mfie(stack, freqs_ghz, theta_deg=theta_deg, phi_deg=phi_deg, **kw)
        elif s_name == "rcwa":
            results[s_name] = solve_rcwa(stack, freqs_ghz, theta_deg=theta_deg, phi_deg=phi_deg, **kw)
        elif s_name == "fem":
            results[s_name] = solve_fem_ngsolve(stack, freqs_ghz, theta_deg=theta_deg, phi_deg=phi_deg, **kw)
        else:
            raise ValueError(f"Unknown solver {s_name!r}")

    comparisons: list[CurveComparison] = []
    names = list(results.keys())
    find_dip = metric.startswith("abs_r") or metric.endswith("_db")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            na, nb = names[i], names[j]
            ra, rb = results[na], results[nb]
            va = extract_metric_series(ra, metric)
            vb = extract_metric_series(rb, metric)
            comparisons.append(
                compare_curves(
                    ra.freqs_ghz,
                    va,
                    rb.freqs_ghz,
                    vb,
                    label_sim=na,
                    label_ref=nb,
                    metric=metric,
                    tolerance_rmse=tolerance_rmse,
                    find_dip=find_dip,
                )
            )

    return CrossValidationReport(
        stack_name=stack.name,
        metric=metric,
        results=results,
        comparisons=comparisons,
    )
