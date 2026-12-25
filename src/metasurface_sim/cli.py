"""Command-line interface (`msim`) for metasurface-sim."""

from __future__ import annotations

import json
from pathlib import Path

import click
import numpy as np
from rich.console import Console
from rich.table import Table

from metasurface_sim.geometry.presets import PRESET_REGISTRY, get_preset
from metasurface_sim.materials import get_standard_conductor, get_standard_dielectric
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
@click.option("--f-min", type=float, default=None, help="Start frequency in GHz.")
@click.option("--f-max", type=float, default=None, help="Stop frequency in GHz.")
@click.option("--n-freqs", type=int, default=None, help="Number of frequency samples.")
@click.option("--theta", type=float, default=0.0, show_default=True, help="Incidence polar angle (deg).")
@click.option("--phi", type=float, default=0.0, show_default=True, help="Incidence azimuth angle (deg).")
@click.option("--harmonics", type=int, default=8, show_default=True, help="Floquet truncation order M.")
@click.option("--h-max-mm", type=float, default=None, help="Max triangle edge length in mm (overrides default P/12).")
@click.option("--out", type=click.Path(path_type=Path), default=None, help="Optional JSON/CSV output path.")
def run_preset(
    preset: str,
    f_min: float | None,
    f_max: float | None,
    n_freqs: int | None,
    theta: float,
    phi: float,
    harmonics: int,
    h_max_mm: float | None,
    out: Path | None,
) -> None:
    """Simulate a preset with the Conformal Periodic RWG EFIE-MoM solver."""
    info = get_preset(preset)
    stack = info.builder()
    f0 = f_min if f_min is not None else info.default_f_min_ghz
    f1 = f_max if f_max is not None else info.default_f_max_ghz
    nf = n_freqs if n_freqs is not None else info.default_n_freqs
    freqs = np.linspace(f0, f1, nf)
    h_max = h_max_mm * 1e-3 if h_max_mm is not None else None

    console.print(
        f"[bold]Running RWG EFIE-MoM:[/bold] [cyan]{stack.name}[/cyan] "
        f"({f0:g}–{f1:g} GHz, {nf} pts, theta={theta}°, phi={phi}°, M={harmonics})"
    )
    res = solve_rwg_mom(
        stack,
        freqs,
        theta_deg=theta,
        phi_deg=phi,
        n_harmonics=harmonics,
        h_max=h_max,
    )

    summary = res.summary_dict()
    table = Table(title=f"Simulation Summary — {stack.name}")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right", style="green")
    table.add_row("Mesh", f"{res.num_triangles} tris / {res.num_edges} RWG edges")
    table.add_row("Floquet Modes", f"{res.num_modes}")
    table.add_row("Runtime", f"{res.elapsed_s:.3f} s")
    table.add_row("Max A_co (x-pol)", f"{summary['max_a_co_x']:.4f}")
    table.add_row("Max A_true (x-pol)", f"{summary['max_a_true_x']:.4f}")
    table.add_row("Max PCR (x-pol)", f"{summary['max_pcr_x']:.4f}")
    table.add_row("Max |AT_lin|", f"{summary['max_at_lin_x']:.4f}")
    table.add_row("Max Passivity Violation", f"{res.max_passivity_violation:.3e}")
    table.add_row("Max Reciprocity Error", f"{res.max_reciprocity_error:.3e}")
    console.print(table)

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


if __name__ == "__main__":
    main()
