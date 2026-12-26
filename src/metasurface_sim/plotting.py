"""Publication-grade IEEE / MDPI figure exporter and field visualization helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection

from metasurface_sim.analysis import (
    EffectiveParameters,
    NearFieldMap,
    PowerLossBreakdown,
    RLCEquivalentCircuit,
    SurfaceCurrentMap,
)
from metasurface_sim.benchmark import CrossValidationReport, extract_metric_series
from metasurface_sim.geometry.cad import MetasurfaceStack
from metasurface_sim.solvers.rwg_mom import SimulationResult
from metasurface_sim.sweep import ParametricSweepResult

# Colorblind-safe Okabe-Ito publication palette
IEEE_COLORS = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "black": "#222222",
}

IEEE_SINGLE_COL_IN = 3.5
IEEE_DOUBLE_COL_IN = 7.16


def apply_ieee_style() -> None:
    """Configure Matplotlib rcParams for crisp IEEE / MDPI publication figures."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "lines.linewidth": 1.5,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def _save_if_requested(fig: Any, out_path: Path | str | None, dpi: int = 300) -> None:
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=dpi, bbox_inches="tight")


def plot_reflection_absorption(
    result: SimulationResult,
    *,
    pol: Literal["x", "y"] = "x",
    db_scale: bool = False,
    out_path: Path | str | None = None,
    title: str | None = None,
) -> tuple[Any, Any]:
    """2-panel IEEE figure: (a) co/cross reflection & transmission, (b) A_co vs A_true & PCR."""
    apply_ieee_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(IEEE_DOUBLE_COL_IN, 2.85), constrained_layout=True)

    f = result.freqs_ghz
    r_co = np.abs(result.r_xx if pol == "x" else result.r_yy)
    r_cr = np.abs(result.r_yx if pol == "x" else result.r_xy)
    t_co = np.abs(result.t_xx if pol == "x" else result.t_yy)
    a_co = result.a_co_x if pol == "x" else result.a_co_y
    a_true = result.a_true_x if pol == "x" else result.a_true_y
    pcr = result.pcr_x if pol == "x" else result.pcr_y

    if db_scale:
        to_db = lambda x: 20.0 * np.log10(np.maximum(x, 1e-4))
        ax1.plot(f, to_db(r_co), color=IEEE_COLORS["blue"], label=f"|R_{pol}{pol}| (co)")
        ax1.plot(f, to_db(r_cr), color=IEEE_COLORS["vermilion"], linestyle="--", label="|R_cross|")
        if float(np.max(t_co)) > 1e-3:
            ax1.plot(f, to_db(t_co), color=IEEE_COLORS["green"], linestyle=":", label=f"|T_{pol}{pol}|")
        ax1.set_ylabel("Magnitude (dB)")
    else:
        ax1.plot(f, r_co, color=IEEE_COLORS["blue"], label=f"|R_{pol}{pol}| (co)")
        ax1.plot(f, r_cr, color=IEEE_COLORS["vermilion"], linestyle="--", label="|R_cross|")
        if float(np.max(t_co)) > 1e-3:
            ax1.plot(f, t_co, color=IEEE_COLORS["green"], linestyle=":", label=f"|T_{pol}{pol}|")
        ax1.set_ylabel("Linear Magnitude")
        ax1.set_ylim(-0.02, 1.05)

    ax1.set_xlabel("Frequency (GHz)")
    ax1.set_title("(a) Scattering Coefficients")
    ax1.legend(frameon=True, loc="best")

    ax2.plot(f, a_true, color=IEEE_COLORS["green"], label=r"$A_{\mathrm{true}}$ (physical)")
    ax2.plot(f, a_co, color=IEEE_COLORS["black"], linestyle=":", label=r"$A_{\mathrm{co}}$ (co-pol only)")
    ax2.plot(f, pcr, color=IEEE_COLORS["vermilion"], linestyle="--", label="PCR")
    ax2.set_xlabel("Frequency (GHz)")
    ax2.set_ylabel("Absorption / PCR")
    ax2.set_ylim(-0.02, 1.05)
    ax2.set_title("(b) True vs. Naive Absorption & PCR")
    ax2.legend(frameon=True, loc="best")

    if title:
        fig.suptitle(title, fontsize=10, fontweight="bold")
    _save_if_requested(fig, out_path)
    return fig, (ax1, ax2)


def plot_effective_parameters(
    eff: EffectiveParameters,
    *,
    out_path: Path | str | None = None,
) -> tuple[Any, Any]:
    """Plot NRW/Smith retrieved (z_eff, n_eff, eps_eff, mu_eff) or grounded input impedance z_in."""
    apply_ieee_style()
    f = eff.freqs_ghz
    if eff.is_grounded:
        fig, ax = plt.subplots(1, 1, figsize=(IEEE_SINGLE_COL_IN, 2.7), constrained_layout=True)
        ax.plot(f, eff.z_in.real, color=IEEE_COLORS["blue"], label=r"Re($z_{\mathrm{in}}$)")
        ax.plot(f, eff.z_in.imag, color=IEEE_COLORS["vermilion"], linestyle="--", label=r"Im($z_{\mathrm{in}}$)")
        ax.axhline(1.0, color=IEEE_COLORS["green"], linestyle=":", linewidth=1.0, label="Matched (Re=1)")
        ax.axhline(0.0, color=IEEE_COLORS["black"], linewidth=0.7)
        ax.set_xlabel("Frequency (GHz)")
        ax.set_ylabel(r"Normalized Impedance $Z_{\mathrm{in}} / \eta_0$")
        ax.set_title("Normalized Input Impedance")
        ax.legend(frameon=True)
        _save_if_requested(fig, out_path)
        return fig, ax

    fig, axes = plt.subplots(2, 2, figsize=(IEEE_DOUBLE_COL_IN, 4.6), constrained_layout=True)
    panels = [
        (axes[0, 0], eff.z_eff, r"Wave Impedance $z_{\mathrm{eff}}/\eta_0$"),
        (axes[0, 1], eff.n_eff, r"Refractive Index $n_{\mathrm{eff}}$"),
        (axes[1, 0], eff.eps_eff, r"Effective Permittivity $\varepsilon_{\mathrm{eff}}$"),
        (axes[1, 1], eff.mu_eff, r"Effective Permeability $\mu_{\mathrm{eff}}$"),
    ]
    for ax, arr, label in panels:
        ax.plot(f, arr.real, color=IEEE_COLORS["blue"], label="Real")
        ax.plot(f, arr.imag, color=IEEE_COLORS["vermilion"], linestyle="--", label="Imag")
        ax.set_xlabel("Frequency (GHz)")
        ax.set_ylabel(label)
        ax.legend(frameon=True, loc="best")
    _save_if_requested(fig, out_path)
    return fig, axes


def plot_power_loss_breakdown(
    loss: PowerLossBreakdown,
    *,
    out_path: Path | str | None = None,
) -> tuple[Any, Any]:
    """Plot fractional power dissipation channels (conductors/sheets, lumped loads, dielectric/ground)."""
    apply_ieee_style()
    fig, ax = plt.subplots(1, 1, figsize=(IEEE_SINGLE_COL_IN * 1.35, 2.8), constrained_layout=True)
    f = loss.freqs_ghz
    ax.plot(f, loss.a_total, color=IEEE_COLORS["black"], linewidth=1.8, label="Total $A_{\\mathrm{true}}$")
    if float(np.max(loss.a_sheets_sum)) > 1e-4:
        ax.plot(f, loss.a_sheets_sum, color=IEEE_COLORS["blue"], linestyle="--", label="Patterned Metal/Sheet")
    if float(np.max(loss.a_lumped_sum)) > 1e-4:
        ax.plot(f, loss.a_lumped_sum, color=IEEE_COLORS["vermilion"], linestyle="-.", label="Lumped SMD Loads")
    if float(np.max(np.abs(loss.a_dielectric_and_ground))) > 1e-4:
        ax.plot(f, loss.a_dielectric_and_ground, color=IEEE_COLORS["green"], linestyle=":", label="Dielectric & Ground")

    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Fractional Power Loss")
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("Physical Power-Loss Breakdown")
    ax.legend(frameon=True, loc="best")
    _save_if_requested(fig, out_path)
    return fig, ax


def plot_surface_current_map(
    stack: MetasurfaceStack,
    curr_map: SurfaceCurrentMap,
    result: SimulationResult,
    *,
    out_path: Path | str | None = None,
) -> tuple[Any, Any]:
    """Plot 2D |J_s| heatmap on conformal RWG triangles with real-part current direction arrows."""
    apply_ieee_style()
    msh = result.meshes[curr_map.plane_index]
    fig, ax = plt.subplots(1, 1, figsize=(IEEE_SINGLE_COL_IN * 1.15, 3.2), constrained_layout=True)

    # Convert meters -> mm for readable microwave plots (or um if sub-mm THz)
    scale = 1e6 if stack.period_x_m < 1e-3 else 1e3
    unit = "µm" if stack.period_x_m < 1e-3 else "mm"

    polys = msh.vertices[msh.triangles] * scale
    coll = PolyCollection(polys, array=curr_map.j_mag_tri, cmap="inferno", edgecolors="none")
    ax.add_collection(coll)
    cbar = fig.colorbar(coll, ax=ax, shrink=0.86)
    cbar.set_label(r"$|\mathbf{J}_s|$ (A/m)")

    # Subsample quiver arrows for clarity
    c_xy = curr_map.centroids * scale
    jx_r = curr_map.jx_tri.real
    jy_r = curr_map.jy_tri.real
    j_norm = np.hypot(jx_r, jy_r)
    step = max(1, len(c_xy) // 160)
    mask = j_norm[::step] > 1e-12
    if np.any(mask):
        ax.quiver(
            c_xy[::step, 0][mask],
            c_xy[::step, 1][mask],
            (jx_r[::step] / np.maximum(j_norm[::step], 1e-12))[mask],
            (jy_r[::step] / np.maximum(j_norm[::step], 1e-12))[mask],
            color="white",
            alpha=0.85,
            scale=22,
            width=0.004,
        )

    hx = 0.5 * stack.period_x_m * scale
    hy = 0.5 * stack.period_y_m * scale
    ax.set_xlim(-hx, hx)
    ax.set_ylim(-hy, hy)
    ax.set_aspect("equal")
    ax.set_xlabel(f"x ({unit})")
    ax.set_ylabel(f"y ({unit})")
    ax.set_title(f"Surface Current |J_s| @ {curr_map.freq_ghz:g} GHz ({curr_map.pol}-pol)")
    _save_if_requested(fig, out_path)
    return fig, ax


def plot_near_field_map(
    stack: MetasurfaceStack,
    field_map: NearFieldMap,
    *,
    out_path: Path | str | None = None,
) -> tuple[Any, Any]:
    """Plot 2D tangential electric field magnitude |E_t(x, y)| across the unit cell."""
    apply_ieee_style()
    fig, ax = plt.subplots(1, 1, figsize=(IEEE_SINGLE_COL_IN * 1.15, 3.2), constrained_layout=True)
    scale = 1e6 if stack.period_x_m < 1e-3 else 1e3
    unit = "µm" if stack.period_x_m < 1e-3 else "mm"

    extent = [
        float(field_map.xs_m[0]) * scale,
        float(field_map.xs_m[-1]) * scale,
        float(field_map.ys_m[0]) * scale,
        float(field_map.ys_m[-1]) * scale,
    ]
    im = ax.imshow(field_map.e_mag, origin="lower", extent=extent, cmap="viridis", aspect="equal")
    cbar = fig.colorbar(im, ax=ax, shrink=0.86)
    cbar.set_label(r"$|\mathbf{E}_t|$ (V/m)")
    ax.set_xlabel(f"x ({unit})")
    ax.set_ylabel(f"y ({unit})")
    ax.set_title(f"|E_t| @ {field_map.freq_ghz:g} GHz (iface {field_map.interface_idx})")
    _save_if_requested(fig, out_path)
    return fig, ax


def plot_parametric_heatmap(
    sweep: ParametricSweepResult,
    *,
    metric: str = "a_true_x",
    out_path: Path | str | None = None,
) -> tuple[Any, Any]:
    """Plot 2D heatmap of frequency vs. swept parameter (e.g., angle theta or graphene mu_c)."""
    apply_ieee_style()
    fig, ax = plt.subplots(1, 1, figsize=(IEEE_SINGLE_COL_IN * 1.4, 2.9), constrained_layout=True)
    grid = sweep.metric_grid(metric)  # (Np, Nf)
    pcm = ax.pcolormesh(sweep.freqs_ghz, sweep.param_values, grid, shading="auto", cmap="inferno")
    cbar = fig.colorbar(pcm, ax=ax)
    cbar.set_label(metric)
    ax.set_xlabel("Frequency (GHz)")
    unit_str = f" ({sweep.param_unit})" if sweep.param_unit else ""
    ax.set_ylabel(f"{sweep.param_name}{unit_str}")
    ax.set_title(f"Parametric Sweep: {metric}")
    _save_if_requested(fig, out_path)
    return fig, ax


def plot_rlc_fit(
    fit: RLCEquivalentCircuit,
    *,
    out_path: Path | str | None = None,
) -> tuple[Any, Any]:
    """Plot simulated vs. RLC equivalent-circuit reflection magnitude and phase."""
    apply_ieee_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(IEEE_DOUBLE_COL_IN, 2.75), constrained_layout=True)
    f = fit.freqs_ghz

    ax1.plot(f, np.abs(fit.r_sim), color=IEEE_COLORS["blue"], label="Full-Wave Sim")
    ax1.plot(f, np.abs(fit.r_fit), color=IEEE_COLORS["vermilion"], linestyle="--", label="RLC Fit")
    ax1.set_xlabel("Frequency (GHz)")
    ax1.set_ylabel("|R|")
    ax1.set_ylim(-0.02, 1.05)
    ax1.set_title(f"(a) Magnitude (RMSE={fit.mag_rmse:.3f})")
    ax1.legend(frameon=True)

    ax2.plot(f, np.degrees(np.angle(fit.r_sim)), color=IEEE_COLORS["blue"], label="Full-Wave Sim")
    ax2.plot(f, np.degrees(np.angle(fit.r_fit)), color=IEEE_COLORS["vermilion"], linestyle="--", label="RLC Fit")
    ax2.set_xlabel("Frequency (GHz)")
    ax2.set_ylabel("Phase (deg)")
    ax2.set_title("(b) Reflection Phase")
    ax2.legend(frameon=True)
    _save_if_requested(fig, out_path)
    return fig, (ax1, ax2)


def plot_cross_validation(
    report: CrossValidationReport,
    *,
    out_path: Path | str | None = None,
) -> tuple[Any, Any]:
    """Plot overlaid curves from all solvers in a CrossValidationReport."""
    apply_ieee_style()
    fig, ax = plt.subplots(1, 1, figsize=(IEEE_SINGLE_COL_IN * 1.4, 2.9), constrained_layout=True)
    styles = [
        (IEEE_COLORS["blue"], "-", None),
        (IEEE_COLORS["vermilion"], "--", "o"),
        (IEEE_COLORS["green"], ":", "s"),
    ]
    for idx, (s_name, res) in enumerate(report.results.items()):
        color, ls, marker = styles[idx % len(styles)]
        vals = extract_metric_series(res, report.metric)
        ax.plot(res.freqs_ghz, vals, color=color, linestyle=ls, marker=marker, markersize=3.5, label=s_name)
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel(report.metric)
    ax.set_title(f"Cross-Solver Validation — {report.stack_name}")
    ax.legend(frameon=True)
    _save_if_requested(fig, out_path)
    return fig, ax
