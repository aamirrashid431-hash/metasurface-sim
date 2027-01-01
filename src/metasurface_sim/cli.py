"""Command-line interface (`msim`) for metasurface-sim."""

from __future__ import annotations

import json
from pathlib import Path

import click
import numpy as np
from rich.console import Console
from rich.table import Table

from metasurface_sim.benchmark import (
    audit_claimed_absorption_curve,
    compare_curves,
    cross_validate_solvers,
    extract_metric_series,
    load_digitized_csv,
    load_touchstone,
    run_convergence_study,
    save_touchstone,
)
from metasurface_sim.geometry.presets import PRESET_REGISTRY, get_preset
from metasurface_sim.materials import get_standard_conductor, get_standard_dielectric
from metasurface_sim.solvers.fem_ngsolve import solve_fem_ngsolve
from metasurface_sim.solvers.rcwa import solve_rcwa
from metasurface_sim.solvers.rwg_mom import solve_rwg_mom

console = Console()


@click.group()
def main() -> None:
    """metasurface-sim: Publication-grade periodic metasurface EM simulator."""


@main.command("list-presets")
def list_presets() -> None:
    """List built-in analytical and published benchmark presets."""
    table = Table(title="Built-In Metasurface Presets")
    table.add_column("Preset", style="cyan", no_wrap=True)
    table.add_column("Title", style="white")
    table.add_column("Default Band (GHz)", style="green")
    table.add_column("Points", justify="right")

    for name, info in PRESET_REGISTRY.items():
        table.add_row(
            name,
            info.title,
            f"{info.default_f_min_ghz:g} – {info.default_f_max_ghz:g}",
            str(info.default_n_freqs),
        )
    console.print(table)


@main.command("run")
@click.option("--preset", required=True, help="Preset name (see `msim list-presets`).")
@click.option(
    "--solver",
    type=click.Choice(["rwg_mom", "aperture_mfie", "rcwa", "fem"], case_sensitive=False),
    default="rwg_mom",
    show_default=True,
    help="Electromagnetic solver backend.",
)
@click.option("--f-min", type=float, default=None, help="Start frequency in GHz.")
@click.option("--f-max", type=float, default=None, help="Stop frequency in GHz.")
@click.option("--n-freqs", type=int, default=None, help="Number of frequency samples.")
@click.option("--theta", type=float, default=0.0, show_default=True, help="Incidence polar angle (deg).")
@click.option("--phi", type=float, default=0.0, show_default=True, help="Incidence azimuth angle (deg).")
@click.option("--harmonics", type=int, default=8, show_default=True, help="Floquet truncation order M (MoM/RCWA).")
@click.option("--h-max-mm", type=float, default=None, help="Max mesh edge length in mm (MoM/FEM).")
@click.option("--out", type=click.Path(path_type=Path), default=None, help="Optional JSON/CSV output path.")
@click.option("--s2p-out", type=click.Path(path_type=Path), default=None, help="Optional Touchstone .s2p/.s4p export path.")
def run_preset(
    preset: str,
    solver: str,
    f_min: float | None,
    f_max: float | None,
    n_freqs: int | None,
    theta: float,
    phi: float,
    harmonics: int,
    h_max_mm: float | None,
    out: Path | None,
    s2p_out: Path | None,
) -> None:
    """Simulate a preset with RWG EFIE-MoM, Aperture MFIE-MoM, 2D/Anisotropic RCWA, or 3D NGSolve FEM."""
    from metasurface_sim.solvers.aperture_mfie import solve_aperture_mfie

    info = get_preset(preset)
    stack = info.builder()
    f0 = f_min if f_min is not None else info.default_f_min_ghz
    f1 = f_max if f_max is not None else info.default_f_max_ghz
    nf = n_freqs if n_freqs is not None else info.default_n_freqs
    freqs = np.linspace(f0, f1, nf)
    h_max = h_max_mm * 1e-3 if h_max_mm is not None else None
    solver_key = solver.lower()

    console.print(
        f"[bold]Running {solver_key.upper()}:[/bold] [cyan]{stack.name}[/cyan] "
        f"({f0:g}–{f1:g} GHz, {nf} pts, theta={theta}°, phi={phi}°)"
    )
    if solver_key == "rwg_mom":
        res = solve_rwg_mom(
            stack, freqs, theta_deg=theta, phi_deg=phi, n_harmonics=harmonics, h_max=h_max
        )
    elif solver_key == "aperture_mfie":
        res = solve_aperture_mfie(
            stack, freqs, theta_deg=theta, phi_deg=phi, n_harmonics=harmonics, h_max=h_max
        )
    elif solver_key == "rcwa":
        res = solve_rcwa(stack, freqs, theta_deg=theta, phi_deg=phi, n_harmonics=harmonics)
    else:
        res = solve_fem_ngsolve(stack, freqs, theta_deg=theta, phi_deg=phi, maxh_m=h_max)

    summary = res.summary_dict()
    table = Table(title=f"Simulation Summary ({solver_key}) — {stack.name}")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right", style="green")
    table.add_row("Mesh / DOF", f"{res.num_triangles} elems / {res.num_edges} DOF")
    table.add_row("Floquet Modes", f"{res.num_modes}")
    table.add_row("Runtime", f"{res.elapsed_s:.3f} s")
    table.add_row("Max A_co (x-pol)", f"{summary['max_a_co_x']:.4f}")
    table.add_row("Max A_true (x-pol)", f"{summary['max_a_true_x']:.4f}")
    table.add_row("Max PCR (x-pol)", f"{summary['max_pcr_x']:.4f}")
    table.add_row("Max |AT_lin|", f"{summary['max_at_lin_x']:.4f}")
    table.add_row("Max Passivity Violation", f"{res.max_passivity_violation:.3e}")
    table.add_row("Max Reciprocity Error", f"{res.max_reciprocity_error:.3e}")
    console.print(table)

    if s2p_out is not None:
        saved = save_touchstone(res, s2p_out)
        console.print(f"[dim]Exported Touchstone S-parameters to {saved}[/dim]")

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() == ".csv":
            header = (
                "freq_ghz,abs_rxx,abs_ryx,abs_rxy,abs_ryy,"
                "abs_txx,abs_tyx,a_co_x,a_true_x,pcr_x,ar_ref_x_db,phase_diff_uv_deg"
            )
            arr = np.column_stack(
                [
                    res.freqs_ghz,
                    np.abs(res.r_xx),
                    np.abs(res.r_yx),
                    np.abs(res.r_xy),
                    np.abs(res.r_yy),
                    np.abs(res.t_xx),
                    np.abs(res.t_yx),
                    res.a_co_x,
                    res.a_true_x,
                    res.pcr_x,
                    res.ar_ref_x_db,
                    res.phase_diff_uv_deg,
                ]
            )
            np.savetxt(out, arr, delimiter=",", header=header, comments="", fmt="%.6f")
        else:
            payload = {
                "solver": solver_key,
                "summary": summary,
                "freqs_ghz": res.freqs_ghz.tolist(),
                "a_co_x": res.a_co_x.tolist(),
                "a_true_x": res.a_true_x.tolist(),
                "pcr_x": res.pcr_x.tolist(),
                "abs_rxx": np.abs(res.r_xx).tolist(),
                "abs_ryx": np.abs(res.r_yx).tolist(),
                "abs_txx": np.abs(res.t_xx).tolist(),
                "abs_tyx": np.abs(res.t_yx).tolist(),
                "ar_ref_x_db": res.ar_ref_x_db.tolist(),
                "phase_diff_uv_deg": res.phase_diff_uv_deg.tolist(),
            }
            out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        console.print(f"[dim]Saved results to {out}[/dim]")


@main.command("cross-validate")
@click.option("--preset", required=True, help="Preset name to cross-validate.")
@click.option(
    "--solvers",
    default="rwg_mom,rcwa",
    show_default=True,
    help="Comma-separated solvers (e.g. rwg_mom,rcwa,fem).",
)
@click.option("--metric", default="abs_rxx", show_default=True, help="Metric to compare.")
@click.option("--n-freqs", type=int, default=7, show_default=True, help="Number of frequency points.")
@click.option("--theta", type=float, default=0.0, show_default=True)
@click.option("--tolerance", type=float, default=0.04, show_default=True, help="Pass/fail RMSE tolerance.")
def cross_validate_cmd(
    preset: str,
    solvers: str,
    metric: str,
    n_freqs: int,
    theta: float,
    tolerance: float,
) -> None:
    """Cross-validate multiple independent EM solvers on the same metasurface preset."""
    info = get_preset(preset)
    stack = info.builder()
    freqs = np.linspace(info.default_f_min_ghz, info.default_f_max_ghz, n_freqs)
    solver_list = [s.strip().lower() for s in solvers.split(",") if s.strip()]

    report = cross_validate_solvers(
        stack,
        freqs,
        solvers=solver_list,  # type: ignore[arg-type]
        metric=metric,
        theta_deg=theta,
        tolerance_rmse=tolerance,
    )

    table = Table(title=f"Cross-Solver Validation — {stack.name} ({metric})")
    table.add_column("Pair", style="cyan")
    table.add_column("RMSE", justify="right")
    table.add_column("Max Err", justify="right")
    table.add_column("Pearson r", justify="right")
    table.add_column("Peak Shift", justify="right")
    table.add_column("Status", justify="center")
    for c in report.comparisons:
        status = "[green]PASS[/green]" if c.passed else "[red]FAIL[/red]"
        table.add_row(
            f"{c.label_sim} vs {c.label_ref}",
            f"{c.rmse:.4f}",
            f"{c.max_abs_error:.4f}",
            f"{c.pearson_r:.4f}",
            f"{c.peak_shift_pct:.2f}%",
            status,
        )
    console.print(table)


@main.command("benchmark")
@click.option("--preset", required=True, help="Preset name to simulate.")
@click.option("--ref", "ref_path", required=True, type=click.Path(exists=True, path_type=Path), help="Reference .s2p/.s4p or CSV file.")
@click.option("--solver", type=click.Choice(["rwg_mom", "rcwa", "fem"], case_sensitive=False), default="rwg_mom", show_default=True)
@click.option("--metric", default="a_true_x", show_default=True, help="Metric to compare.")
@click.option("--audit-absorption", is_flag=True, help="Also check whether reference CSV matches naive A_co instead of A_true.")
def benchmark_cmd(
    preset: str,
    ref_path: Path,
    solver: str,
    metric: str,
    audit_absorption: bool,
) -> None:
    """Compare simulated preset against a CST/HFSS Touchstone (.s2p/.s4p) or digitized paper CSV."""
    info = get_preset(preset)
    stack = info.builder()
    ext = ref_path.suffix.lower()

    if ext in (".s2p", ".s4p"):
        ts = load_touchstone(ref_path)
        freqs = ts.freqs_ghz
        jones = ts.to_jones_dict()
        if metric in ("abs_rxx", "abs_ryx", "abs_rxy", "abs_ryy", "abs_txx", "abs_tyx"):
            key = metric.replace("abs_", "")
            ref_vals = np.abs(jones[key[0] + "_" + key[1:]])
        elif metric in jones:
            ref_vals = np.asarray(jones[metric], dtype=np.float64)
        else:
            raise click.ClickException(f"Metric {metric!r} not available from Touchstone file.")
    else:
        freqs, ref_vals = load_digitized_csv(ref_path)

    if solver == "rwg_mom":
        res = solve_rwg_mom(stack, freqs)
    elif solver == "rcwa":
        res = solve_rcwa(stack, freqs)
    else:
        res = solve_fem_ngsolve(stack, freqs)

    if audit_absorption:
        audit = audit_claimed_absorption_curve(res, freqs, ref_vals)
        console.print(f"[bold]Paper Absorption Audit:[/bold] {audit.verdict}")
        return

    sim_vals = extract_metric_series(res, metric)
    cmp_res = compare_curves(freqs, sim_vals, freqs, ref_vals, label_sim=solver, label_ref=ref_path.name, metric=metric)
    console.print_json(data=cmp_res.to_dict())


@main.command("converge")
@click.option("--preset", required=True, help="Preset name.")
@click.option("--solver", type=click.Choice(["rwg_mom", "rcwa", "fem"], case_sensitive=False), default="rwg_mom", show_default=True)
@click.option("--metric", default="abs_rxx", show_default=True)
@click.option("--n-freqs", type=int, default=7, show_default=True)
def converge_cmd(preset: str, solver: str, metric: str, n_freqs: int) -> None:
    """Run an automated harmonic or mesh convergence study."""
    info = get_preset(preset)
    stack = info.builder()
    freqs = np.linspace(info.default_f_min_ghz, info.default_f_max_ghz, n_freqs)
    rep = run_convergence_study(stack, freqs, solver=solver.lower(), metric=metric)  # type: ignore[arg-type]

    table = Table(title=f"Convergence Study ({solver}) — {stack.name} ({metric})")
    table.add_column("Parameter", style="cyan")
    table.add_column("DOF / Modes", justify="right")
    table.add_column("Runtime (s)", justify="right")
    table.add_column("ΔRMSE vs Prev", justify="right")
    table.add_column("ΔMax vs Prev", justify="right")
    for s in rep.steps:
        table.add_row(
            f"{s.parameter_name}={s.parameter_value}",
            str(s.num_dof),
            f"{s.elapsed_s:.3f}",
            "—" if s.delta_rmse_vs_prev is None else f"{s.delta_rmse_vs_prev:.4f}",
            "—" if s.delta_max_vs_prev is None else f"{s.delta_max_vs_prev:.4f}",
        )
    console.print(table)
    console.print(f"Converged (<= {rep.tolerance}): [bold]{rep.converged}[/bold]")


@main.command("analyze")
@click.option("--preset", required=True, help="Preset name to simulate and analyze.")
@click.option("--f-min", type=float, default=None, help="Start frequency (GHz).")
@click.option("--f-max", type=float, default=None, help="Stop frequency (GHz).")
@click.option("--n-freqs", type=int, default=25, show_default=True, help="Number of frequency points.")
@click.option("--harmonics", type=int, default=8, show_default=True)
@click.option("--rlc-branches", type=int, default=1, show_default=True, help="Number of RLC branches to fit.")
@click.option("--out-dir", type=click.Path(path_type=Path), required=True, help="Directory for figures & JSON report.")
def analyze_cmd(
    preset: str,
    f_min: float | None,
    f_max: float | None,
    n_freqs: int,
    harmonics: int,
    rlc_branches: int,
    out_dir: Path,
) -> None:
    """Run full physics post-processing (NRW/impedance, Rozanov, power-loss, currents, RLC fit) and export IEEE figures."""
    import matplotlib.pyplot as plt

    from metasurface_sim.analysis import (
        compute_power_loss_breakdown,
        compute_rozanov_bound,
        fit_rlc_equivalent_circuit,
        reconstruct_surface_currents,
        retrieve_effective_parameters,
    )
    from metasurface_sim.plotting import (
        plot_effective_parameters,
        plot_power_loss_breakdown,
        plot_reflection_absorption,
        plot_rlc_fit,
        plot_surface_current_map,
    )

    info = get_preset(preset)
    stack = info.builder()
    f0 = f_min if f_min is not None else info.default_f_min_ghz
    f1 = f_max if f_max is not None else info.default_f_max_ghz
    freqs = np.linspace(f0, f1, n_freqs)
    out_dir.mkdir(parents=True, exist_ok=True)

    res = solve_rwg_mom(stack, freqs, n_harmonics=harmonics, store_currents=True)
    report: dict[str, object] = {"summary": res.summary_dict()}

    fig, _ = plot_reflection_absorption(res, out_path=out_dir / "fig_scattering_absorption.png", title=stack.name)
    plt.close(fig)

    d_tot = stack.total_thickness_m
    if d_tot > 0.0:
        eff = retrieve_effective_parameters(res, thickness_m=d_tot)
        fig, _ = plot_effective_parameters(eff, out_path=out_dir / "fig_effective_params.png")
        plt.close(fig)

        if stack.has_ground_plane:
            roz = compute_rozanov_bound(res, actual_thickness_m=d_tot)
            report["rozanov"] = roz.to_dict()

    if res.num_edges > 0:
        loss = compute_power_loss_breakdown(stack, res)
        fig, _ = plot_power_loss_breakdown(loss, out_path=out_dir / "fig_power_loss.png")
        plt.close(fig)
        report["power_loss_peak"] = {
            "max_sheets": round(float(np.max(loss.a_sheets_sum)), 4),
            "max_lumped": round(float(np.max(loss.a_lumped_sum)), 4),
            "max_diel_ground": round(float(np.max(loss.a_dielectric_and_ground)), 4),
        }

        peak_fi = int(np.argmax(res.a_co_x))
        cmap = reconstruct_surface_currents(stack, res, freq_idx=peak_fi, plane_index=0)
        fig, _ = plot_surface_current_map(stack, cmap, res, out_path=out_dir / "fig_surface_current.png")
        plt.close(fig)

    if stack.has_ground_plane and len(stack.dielectric_layers) > 0:
        rlc = fit_rlc_equivalent_circuit(stack, res, n_branches=rlc_branches)
        report["rlc_circuit"] = rlc.to_dict()
        fig, _ = plot_rlc_fit(rlc, out_path=out_dir / "fig_rlc_fit.png")
        plt.close(fig)

    (out_dir / "analysis_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    console.print(f"[green]Analysis complete.[/green] Artifacts saved to [cyan]{out_dir}[/cyan]")
    console.print_json(data=report)


@main.command("sweep-angle")
@click.option("--preset", required=True, help="Preset name.")
@click.option("--thetas", default="0,15,30,45,60", show_default=True, help="Comma-separated polar angles (deg).")
@click.option("--metric", default="a_true_x", show_default=True, help="Metric for heatmap & CSV.")
@click.option("--n-freqs", type=int, default=15, show_default=True)
@click.option("--out-dir", type=click.Path(path_type=Path), required=True, help="Directory for sweep outputs.")
def sweep_angle_cmd(
    preset: str,
    thetas: str,
    metric: str,
    n_freqs: int,
    out_dir: Path,
) -> None:
    """Run an oblique-incidence angular stability sweep and export heatmap + CSV."""
    import matplotlib.pyplot as plt

    from metasurface_sim.plotting import plot_parametric_heatmap
    from metasurface_sim.sweep import run_angular_sweep

    info = get_preset(preset)
    stack = info.builder()
    freqs = np.linspace(info.default_f_min_ghz, info.default_f_max_ghz, n_freqs)
    theta_vals = [float(x.strip()) for x in thetas.split(",") if x.strip()]
    out_dir.mkdir(parents=True, exist_ok=True)

    sw = run_angular_sweep(stack, freqs, thetas_deg=theta_vals, solver="rwg_mom", solver_kwargs={"n_harmonics": 6})
    sw.save_csv(out_dir / f"angular_sweep_{metric}.csv", metric=metric)
    fig, _ = plot_parametric_heatmap(sw, metric=metric, out_path=out_dir / f"fig_angular_{metric}.png")
    plt.close(fig)
    console.print(f"[green]Angular sweep complete[/green] ({sw.elapsed_s:.2f} s) -> [cyan]{out_dir}[/cyan]")


@main.command("trace-image")
@click.argument("image_path", type=click.Path(exists=True, path_type=Path))
@click.option("--px-mm", type=float, required=True, help="Unit-cell period Px in mm.")
@click.option("--py-mm", type=float, default=None, help="Unit-cell period Py in mm (defaults to Px).")
@click.option(
    "--mode",
    type=click.Choice(["auto", "dark", "light", "hsv_gold"], case_sensitive=False),
    default="auto",
    show_default=True,
)
@click.option("--er", type=float, default=4.3, show_default=True, help="Substrate relative permittivity.")
@click.option("--tan-d", type=float, default=0.025, show_default=True, help="Substrate loss tangent.")
@click.option("--thickness-mm", type=float, default=1.6, show_default=True, help="Substrate thickness in mm.")
@click.option("--f-min", type=float, default=4.0, show_default=True)
@click.option("--f-max", type=float, default=16.0, show_default=True)
@click.option("--n-freqs", type=int, default=25, show_default=True)
@click.option("--out-dir", type=click.Path(path_type=Path), required=True)
def trace_image_cmd(
    image_path: Path,
    px_mm: float,
    py_mm: float | None,
    mode: str,
    er: float,
    tan_d: float,
    thickness_mm: float,
    f_min: float,
    f_max: float,
    n_freqs: int,
    out_dir: Path,
) -> None:
    """Trace a Figure 1 unit-cell image, check symmetry, simulate with RWG EFIE-MoM, and export CAD."""
    import matplotlib.pyplot as plt

    from metasurface_sim.geometry.cad import DielectricLayerSpec, MetasurfaceStack, PatternedPlane, mm
    from metasurface_sim.io import export_cst_vba, export_dxf, export_hfss_pyaedt, trace_unit_cell_image
    from metasurface_sim.materials import ConstantDielectric, LossyMetal
    from metasurface_sim.plotting import plot_reflection_absorption

    py_v = py_mm if py_mm is not None else px_mm
    out_dir.mkdir(parents=True, exist_ok=True)
    traced = trace_unit_cell_image(image_path, mm(px_mm), mm(py_v), mode=mode.lower())  # type: ignore[arg-type]
    traced.save_overlay_preview(out_dir / "traced_overlay.png")
    export_dxf(traced.geometry, out_dir / "traced_unit_cell.dxf", unit="mm")

    stack = MetasurfaceStack(
        name=image_path.stem,
        period_x_m=mm(px_mm),
        period_y_m=mm(py_v),
        dielectric_layers=[
            DielectricLayerSpec(material=ConstantDielectric(name="Substrate", er=er, tan_d=tan_d), thickness_m=mm(thickness_mm))
        ],
        planes=[
            PatternedPlane(
                geometry=traced.geometry,
                conductor=LossyMetal(name="Copper", conductivity_s_m=5.8e7),
                label="traced_metal",
            )
        ],
        has_ground_plane=True,
        ground_conductor=LossyMetal(name="Copper", conductivity_s_m=5.8e7),
    )
    export_cst_vba(stack, out_dir / f"{stack.name}_cst.bas", f_min_ghz=f_min, f_max_ghz=f_max)
    export_hfss_pyaedt(stack, out_dir / f"{stack.name}_hfss.py", f_min_ghz=f_min, f_max_ghz=f_max)

    res = solve_rwg_mom(stack, np.linspace(f_min, f_max, n_freqs))
    fig, _ = plot_reflection_absorption(res, out_path=out_dir / "fig_traced_response.png", title=f"Traced: {stack.name}")
    plt.close(fig)

    payload = {
        "fill_fraction": round(traced.fill_fraction, 4),
        "num_polygons": traced.num_polygons,
        "num_holes": traced.num_holes,
        "symmetry": {
            "is_c4_symmetric": traced.symmetry.is_c4_symmetric,
            "breaks_xy_mirror_symmetry": traced.symmetry.breaks_xy_mirror_symmetry,
            "cross_pol_risk": traced.symmetry.cross_pol_risk,
        },
        "simulation": res.summary_dict(),
    }
    (out_dir / "traced_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    console.print(f"[green]Figure 1 trace & simulation complete[/green] -> [cyan]{out_dir}[/cyan]")
    console.print_json(data=payload)


@main.command("export-cad")
@click.option("--preset", required=True, help="Preset name to export.")
@click.option("--out-dir", type=click.Path(path_type=Path), required=True, help="Output directory for DXF/GDS/SVG/CST/HFSS.")
def export_cad_cmd(preset: str, out_dir: Path) -> None:
    """Export any preset to DXF, GDSII, SVG, CST Studio VBA (.bas), and Ansys HFSS PyAEDT (.py)."""
    from metasurface_sim.io import export_cst_vba, export_dxf, export_gds, export_hfss_pyaedt, export_svg

    info = get_preset(preset)
    stack = info.builder()
    out_dir.mkdir(parents=True, exist_ok=True)

    export_cst_vba(stack, out_dir / f"{stack.name}_cst.bas", f_min_ghz=info.default_f_min_ghz, f_max_ghz=info.default_f_max_ghz)
    export_hfss_pyaedt(stack, out_dir / f"{stack.name}_hfss.py", f_min_ghz=info.default_f_min_ghz, f_max_ghz=info.default_f_max_ghz)
    for idx, plane in enumerate(stack.planes):
        export_dxf(plane.geometry, out_dir / f"{stack.name}_plane{idx}.dxf", unit="mm")
        export_gds(plane.geometry, out_dir / f"{stack.name}_plane{idx}.gds")
        export_svg(plane.geometry, out_dir / f"{stack.name}_plane{idx}.svg", period_x_m=stack.period_x_m, period_y_m=stack.period_y_m)
    console.print(f"[green]Exported CST/HFSS/DXF/GDS/SVG for[/green] [cyan]{stack.name}[/cyan] -> {out_dir}")


@main.command("material-info")
@click.argument("name")
@click.option("--freq-ghz", type=float, default=10.0, show_default=True)
def material_info(name: str, freq_ghz: float) -> None:
    """Inspect complex permittivity or surface impedance of a built-in material."""
    try:
        diel = get_standard_dielectric(name)
        eps = diel.eps_r(freq_ghz)
        tan_d = -eps.imag / eps.real if eps.real != 0 else 0.0
        console.print(
            f"[cyan]{diel.name}[/cyan] @ {freq_ghz:g} GHz: "
            f"eps_r = {eps.real:.5f} {eps.imag:+.5f}j  (tan_d = {tan_d:.5f})"
        )
        return
    except ValueError:
        pass

    cond = get_standard_conductor(name)
    zs = cond.surface_impedance(freq_ghz)
    console.print(
        f"[cyan]{cond.name}[/cyan] @ {freq_ghz:g} GHz: "
        f"Z_s = {zs.real:.6g} {zs.imag:+.6g}j Ohm/sq"
    )


@main.command("doctor")
def doctor_cmd() -> None:
    """Inspect CPU/GPU hardware and all registered EM solver backends, licenses, and availability."""
    from metasurface_sim.backends import BACKEND_REGISTRY

    report = BACKEND_REGISTRY.doctor()
    hw = report["hardware"]
    gpu_str = ", ".join(hw["gpu_devices"] or hw["gpu_backends"]) if hw["gpu_available"] else "None (CPU mode)"
    console.print(f"[bold]Compute Hardware:[/bold] {hw['cpu_count']} CPU cores | GPU: [cyan]{gpu_str}[/cyan]")

    table = Table(title="Registered Solver Backends (MIT Core + Permissive + Isolated GPL Bridges)")
    table.add_column("Backend", style="cyan", no_wrap=True)
    table.add_column("Paradigm", style="white")
    table.add_column("License", style="yellow")
    table.add_column("Isolation", style="magenta")
    table.add_column("GPU", justify="center")
    table.add_column("Status", style="green")
    table.add_column("Version")

    for row in report["backends"]:
        status = "[green]READY[/green]" if row["available"] else "[dim]not installed (exporter ready)[/dim]"
        iso = "subprocess" if row["isolated_subprocess"] else "in-process"
        table.add_row(
            row["name"],
            row["paradigm"],
            row["license"],
            iso,
            "Yes" if row["gpu"] else "No",
            status,
            row["version"] or "—",
        )
    console.print(table)


@main.command("export-solver")
@click.option("--preset", required=True, help="Preset name to export.")
@click.option(
    "--engine",
    type=click.Choice(["palace", "openems", "meep", "fmmax", "fdtdx", "treams"], case_sensitive=False),
    required=True,
    help="Target external solver engine.",
)
@click.option("--out-dir", type=click.Path(path_type=Path), required=True, help="Output directory.")
@click.option("--theta", type=float, default=0.0, show_default=True)
@click.option("--phi", type=float, default=0.0, show_default=True)
@click.option("--device", type=click.Choice(["auto", "cpu", "gpu"], case_sensitive=False), default="auto", show_default=True)
def export_solver_cmd(
    preset: str, engine: str, out_dir: Path, theta: float, phi: float, device: str
) -> None:
    """Export standalone Palace FEM, openEMS, Meep, JAX fmmax, JAX FDTDX, or treams T-Matrix projects."""
    from metasurface_sim.backends import (
        export_fdtdx_script,
        export_fmmax_script,
        export_meep_script,
        export_openems_script,
        export_palace_project,
        export_treams_script,
    )

    info = get_preset(preset)
    stack = info.builder()
    freqs = np.linspace(info.default_f_min_ghz, info.default_f_max_ghz, info.default_n_freqs)
    key = engine.lower()
    if key == "palace":
        paths = export_palace_project(
            stack, freqs, out_dir, theta_deg=theta, phi_deg=phi, device=device.lower()  # type: ignore[arg-type]
        )
        console.print(f"[green]Exported AWS Palace FEM project:[/green] {paths['config']} & {paths['geo']}")
    elif key == "openems":
        runner = export_openems_script(stack, freqs, out_dir)
        console.print(f"[green]Exported isolated openEMS EC-FDTD runner:[/green] {runner}")
    elif key == "meep":
        runner = export_meep_script(stack, freqs, out_dir, theta_deg=theta, phi_deg=phi)
        console.print(f"[green]Exported isolated Meep FDTD runner:[/green] {runner}")
    elif key == "fmmax":
        runner = export_fmmax_script(stack, freqs, out_dir, theta_deg=theta, phi_deg=phi)
        console.print(f"[green]Exported JAX fmmax Vector-FMM runner:[/green] {runner}")
    elif key == "fdtdx":
        runner = export_fdtdx_script(stack, freqs, out_dir)
        console.print(f"[green]Exported JAX FDTDX 3D GPU FDTD runner:[/green] {runner}")
    else:
        runner = export_treams_script(stack, freqs, out_dir, theta_deg=theta, phi_deg=phi)
        console.print(f"[green]Exported treams T-Matrix Mie lattice runner:[/green] {runner}")


if __name__ == "__main__":
    main()
