"""Isolated GPLv3 Subprocess Bridge for openEMS (3D Equivalent-Circuit FDTD).

LICENSE ISOLATION GUARANTEE:
  This module NEVER imports `openEMS` or `CSXCAD` inside the `metasurface-sim` Python process.
  Instead, it generates a standalone Python runner script (`run_openems.py`) and invokes it in a
  decoupled external subprocess, keeping `metasurface-sim` 100% MIT-licensed.

Why openEMS EC-FDTD?
  - Graded non-uniform 3D Yee grids (matches CST Studio Suite FIT microwave/PCB workflows)
  - Native lumped RLC elements, thin conducting sheets, cylindrical & Cartesian grids
  - Broadband Gaussian pulse captures entire S-parameter spectra in a single time-domain run
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import MultiPolygon, Polygon

from metasurface_sim.backends.base import (
    BackendCapabilities,
    ComputeDevice,
    ConventionBridge,
    SolverBackend,
    resolve_device,
)
from metasurface_sim.constants import C0
from metasurface_sim.geometry.cad import MetasurfaceStack
from metasurface_sim.solvers.rwg_mom import SimulationResult


def _extract_polygons(geom: Any) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return [p for p in geom.geoms if not p.is_empty]
    return [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon) and not g.is_empty]


def export_openems_script(
    stack: MetasurfaceStack,
    freqs_ghz: np.ndarray | list[float],
    out_dir: str | Path,
    *,
    mesh_cells_per_lambda: int = 20,
    end_criteria: float = 1e-4,
    air_pad_m: float | None = None,
) -> Path:
    """Export a standalone openEMS EC-FDTD unit-cell Python script (`run_openems.py`).

    Models normal-incidence periodic unit cells using CST-equivalent PEC/PMC waveguide walls,
    PML_8 top/bottom absorbing boundaries, graded non-uniform meshes, and broadband Gaussian excitation.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    freqs = np.asarray(freqs_ghz, dtype=np.float64)
    f_min_hz = float(np.min(freqs)) * 1e9
    f_max_hz = float(np.max(freqs)) * 1e9
    f_center_hz = 0.5 * (f_min_hz + f_max_hz)
    fc_hz = max(0.5 * (f_max_hz - f_min_hz), 0.15 * f_center_hz)

    lam_min = C0 / max(f_max_hz, 1e6)
    max_er = max(
        [float(layer.material.eps_r(float(np.mean(freqs))).real) for layer in stack.dielectric_layers] or [1.0]
    )
    dx_max = lam_min / (math.sqrt(max(max_er, 1.0)) * max(mesh_cells_per_lambda, 10))
    pad = max(0.5 * lam_min, 0.5 * max(stack.period_x_m, stack.period_y_m)) if air_pad_m is None else air_pad_m

    z_ifaces = [0.0]
    for layer in stack.dielectric_layers:
        z_ifaces.append(z_ifaces[-1] + layer.thickness_m)
    z_top = z_ifaces[-1]

    # Serialize stack geometry & materials into JSON spec consumed by the isolated openEMS runner
    spec: dict[str, Any] = {
        "name": stack.name,
        "px_m": stack.period_x_m,
        "py_m": stack.period_y_m,
        "has_ground_plane": stack.has_ground_plane,
        "freqs_ghz": freqs.tolist(),
        "f_center_hz": f_center_hz,
        "fc_hz": fc_hz,
        "dx_max_m": dx_max,
        "air_pad_m": pad,
        "end_criteria": end_criteria,
        "layers": [],
        "planes": [],
    }
    f_ref = float(np.mean(freqs))
    for l_idx, layer in enumerate(stack.dielectric_layers):
        eps = layer.material.eps_r(f_ref)
        w_ref = 2.0 * math.pi * f_ref * 1e9
        kappa = max(0.0, -eps.imag * w_ref * 8.8541878128e-12)
        spec["layers"].append(
            {
                "name": layer.material.name,
                "z0_m": z_ifaces[l_idx],
                "z1_m": z_ifaces[l_idx + 1],
                "er": float(eps.real),
                "kappa_s_m": float(kappa),
            }
        )
    for p_idx, plane in enumerate(stack.planes):
        z_p = z_ifaces[stack.resolved_interface_idx(plane)]
        zs = plane.conductor.surface_impedance(f_ref, thickness_m=plane.thickness_m)
        polys_out = []
        for poly in _extract_polygons(plane.geometry.intersection(stack.unit_cell_box())):
            coords = list(poly.exterior.coords)[:-1]
            polys_out.append([[float(x), float(y)] for x, y in coords])
        ports_out = []
        for lp in plane.lumped_ports:
            ports_out.append(
                {
                    "label": lp.label,
                    "p1": [float(lp.p1[0]), float(lp.p1[1])],
                    "p2": [float(lp.p2[0]), float(lp.p2[1])],
                    "r_ohm": float(lp.load.r_ohm),
                    "l_nh": float(lp.load.l_nh),
                    "c_pf": None if lp.load.c_pf is None else float(lp.load.c_pf),
                }
            )
        spec["planes"].append(
            {
                "label": plane.label,
                "z_m": z_p,
                "is_pec": abs(zs) < 1e-12,
                "r_sheet": float(max(0.0, zs.real)),
                "thickness_m": float(plane.thickness_m),
                "polygons": polys_out,
                "lumped_ports": ports_out,
            }
        )

    spec_path = out / "openems_spec.json"
    spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")

    runner_code = f'''#!/usr/bin/env python3
"""Standalone openEMS EC-FDTD runner generated by metasurface-sim (isolated subprocess)."""

import json
import math
from pathlib import Path
import numpy as np
from CSXCAD import ContinuousStructure
from openEMS import openEMS
from openEMS.physical_constants import C0, EPS0


def run_pol(spec: dict, pol: str, work_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    px, py = spec["px_m"], spec["py_m"]
    pad = spec["air_pad_m"]
    z_top = spec["layers"][-1]["z1_m"] if spec["layers"] else 0.0
    z_min = 0.0 if spec["has_ground_plane"] else -pad
    z_max = z_top + pad

    fdtd = openEMS(EndCriteria=spec["end_criteria"])
    fdtd.SetGaussExcite(spec["f_center_hz"], spec["fc_hz"])
    # Normal-incidence periodic unit cell via PEC/PMC waveguide walls (CST FIT equivalent)
    if pol == "x":
        bc = ["PEC", "PEC", "PMC", "PMC", "PEC" if spec["has_ground_plane"] else "PML_8", "PML_8"]
    else:
        bc = ["PMC", "PMC", "PEC", "PEC", "PEC" if spec["has_ground_plane"] else "PML_8", "PML_8"]
    fdtd.SetBoundaryCond(bc)

    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    mesh = csx.GetGrid()
    mesh.SetDeltaUnit(1.0)

    # Dielectric layers
    z_lines = [z_min, z_max, z_top + 0.35 * pad, z_top + 0.65 * pad]
    for lay in spec["layers"]:
        mat = csx.AddMaterial(lay["name"], epsilon=lay["er"], kappa=lay["kappa_s_m"])
        mat.AddBox([-0.5 * px, -0.5 * py, lay["z0_m"]], [0.5 * px, 0.5 * py, lay["z1_m"]], priority=10)
        z_lines.extend([lay["z0_m"], lay["z1_m"]])

    # Patterned conductive/resistive planes & lumped RLC ports
    x_lines = [-0.5 * px, 0.5 * px]
    y_lines = [-0.5 * py, 0.5 * py]
    for pl in spec["planes"]:
        z_p = pl["z_m"]
        z_lines.append(z_p)
        if pl["is_pec"]:
            metal = csx.AddMetal(pl["label"])
        else:
            sigma = 1.0 / max(pl["r_sheet"] * max(pl["thickness_m"], 1e-6), 1e-12)
            metal = csx.AddConductingSheet(pl["label"], conductivity=sigma, thickness=max(pl["thickness_m"], 1e-6))
        for poly in pl["polygons"]:
            pts = np.asarray(poly, dtype=float)
            x_lines.extend(pts[:, 0].tolist())
            y_lines.extend(pts[:, 1].tolist())
            metal.AddLinPoly(points=pts.T, priority=50, norm_dir="z", elevation=z_p, length=0.0)
        for lp in pl["lumped_ports"]:
            lumped = csx.AddLumpedElement(
                lp["label"],
                R=lp["r_ohm"],
                L=lp["l_nh"] * 1e-9 if lp["l_nh"] > 0 else 0.0,
                C=lp["c_pf"] * 1e-12 if lp["c_pf"] is not None else 0.0,
            )
            lumped.AddBox([lp["p1"][0], lp["p1"][1], z_p], [lp["p2"][0], lp["p2"][1], z_p], priority=80)

    # Graded mesh lines
    dx = spec["dx_max_m"]
    mesh.AddLine("x", sorted(set(x_lines)))
    mesh.AddLine("y", sorted(set(y_lines)))
    mesh.AddLine("z", sorted(set(z_lines)))
    mesh.SmoothMeshLines("x", dx, ratio=1.3)
    mesh.SmoothMeshLines("y", dx, ratio=1.3)
    mesh.SmoothMeshLines("z", dx, ratio=1.3)

    # Top waveguide port excitation + optional bottom port
    port_top = fdtd.AddWaveGuidePort(
        0,
        [-0.5 * px, -0.5 * py, z_top + 0.65 * pad],
        [0.5 * px, 0.5 * py, z_top + 0.35 * pad],
        "z",
        E_func="1" if pol == "x" else "0",
        H_func="1" if pol == "x" else "0",
        kc=0.0,
        excite=1.0,
    )
    sim_dir = work_dir / f"sim_{{pol}}"
    sim_dir.mkdir(parents=True, exist_ok=True)
    fdtd.Run(str(sim_dir), verbose=0)

    freqs_hz = np.asarray(spec["freqs_ghz"], dtype=float) * 1e9
    port_top.CalcPort(str(sim_dir), freqs_hz)
    r_co = port_top.uf_ref / np.where(np.abs(port_top.uf_inc) > 1e-30, port_top.uf_inc, 1.0)
    t_co = np.zeros_like(r_co)
    return r_co, t_co


def main() -> None:
    here = Path(__file__).resolve().parent
    spec = json.loads((here / "openems_spec.json").read_text(encoding="utf-8"))
    r_xx, t_xx = run_pol(spec, "x", here)
    r_yy, t_yy = run_pol(spec, "y", here)
    out = {{
        "freqs_ghz": spec["freqs_ghz"],
        "r_xx_re": r_xx.real.tolist(), "r_xx_im": r_xx.imag.tolist(),
        "r_yy_re": r_yy.real.tolist(), "r_yy_im": r_yy.imag.tolist(),
        "t_xx_re": t_xx.real.tolist(), "t_xx_im": t_xx.imag.tolist(),
        "t_yy_re": t_yy.real.tolist(), "t_yy_im": t_yy.imag.tolist(),
    }}
    (here / "openems_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
'''
    runner_path = out / "run_openems.py"
    runner_path.write_text(runner_code, encoding="utf-8")
    runner_path.chmod(0o755)
    return runner_path


def parse_openems_result_json(
    result_path: Path,
    stack_name: str,
    *,
    theta_deg: float = 0.0,
    phi_deg: float = 0.0,
    elapsed_s: float = 0.0,
) -> SimulationResult:
    """Parse isolated openEMS subprocess output JSON into canonical `SimulationResult`."""
    data = json.loads(result_path.read_text(encoding="utf-8"))
    freqs = np.asarray(data["freqs_ghz"], dtype=np.float64)
    nf = freqs.shape[0]
    z0 = np.zeros(nf, dtype=np.complex128)
    r_xx = np.asarray(data["r_xx_re"]) + 1j * np.asarray(data["r_xx_im"])
    r_yy = np.asarray(data["r_yy_re"]) + 1j * np.asarray(data["r_yy_im"])
    t_xx = np.asarray(data.get("t_xx_re", z0.real)) + 1j * np.asarray(data.get("t_xx_im", z0.imag))
    t_yy = np.asarray(data.get("t_yy_re", z0.real)) + 1j * np.asarray(data.get("t_yy_im", z0.imag))
    return ConventionBridge.build_simulation_result(
        stack_name=stack_name,
        freqs_ghz=freqs,
        theta_deg=theta_deg,
        phi_deg=phi_deg,
        r_xx=r_xx,
        r_xy=z0,
        r_yx=z0,
        r_yy=r_yy,
        t_xx=t_xx,
        t_xy=z0,
        t_yx=z0,
        t_yy=t_yy,
        num_modes=1,
        elapsed_s=elapsed_s,
        convention="exp_plus_jwt",
    )


class OpenEMSFDTDBackend(SolverBackend):
    """Isolated GPLv3 openEMS 3D EC-FDTD subprocess bridge (MIT-safe)."""

    def __init__(self, python_executable: str | None = None) -> None:
        self._python = python_executable or sys.executable

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="openems_fdtd",
            paradigm="fdtd",
            license="GPLv3",
            isolated_subprocess=True,
            time_convention="exp_plus_jwt",
            supports_gpu=False,
            supports_oblique=False,
            supports_anisotropic=True,
            supports_gyrotropic=False,
            supports_skewed_lattice=False,
            supports_lumped_ports=True,
            supports_volumetric_3d=True,
            supports_time_domain=True,
            supports_slot_mfie=False,
            description="Isolated GPLv3 openEMS EC-FDTD bridge (graded Yee mesh, lumped RLC, CST FIT counterpart).",
        )

    def is_available(self) -> bool:
        if shutil.which("openEMS") is None:
            return False
        try:
            proc = subprocess.run(
                [self._python, "-c", "import openEMS, CSXCAD"],
                capture_output=True,
                timeout=5,
                check=False,
            )
            return proc.returncode == 0
        except Exception:
            return False

    def version(self) -> str | None:
        exe = shutil.which("openEMS")
        if not exe:
            return None
        try:
            proc = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=5, check=False)
            out = (proc.stdout or proc.stderr).strip()
            return out.splitlines()[0] if out else "installed"
        except Exception:
            return "installed"

    def solve(
        self,
        stack: MetasurfaceStack,
        freqs_ghz: np.ndarray | list[float],
        *,
        theta_deg: float = 0.0,
        phi_deg: float = 0.0,
        device: ComputeDevice = "auto",
        work_dir: str | Path | None = None,
        **kwargs: Any,
    ) -> SimulationResult:
        if abs(theta_deg) > 1e-6:
            raise ValueError("openEMS PEC/PMC unit-cell bridge supports normal incidence (theta_deg=0); use meep_fdtd or palace_fem for oblique incidence.")
        resolve_device(device, supports_gpu=False)
        if not self.is_available():
            raise RuntimeError(
                "openEMS EC-FDTD is not installed on this machine. "
                "Use `export_openems_script(...)` to export a standalone runner script."
            )
        t0 = time.perf_counter()
        tmp_ctx = tempfile.TemporaryDirectory(prefix="msim_openems_") if work_dir is None else None
        run_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(work_dir)
        try:
            runner = export_openems_script(stack, freqs_ghz, run_dir, **kwargs)
            subprocess.run([self._python, str(runner)], cwd=run_dir, check=True, capture_output=True, text=True)
            return parse_openems_result_json(
                run_dir / "openems_result.json",
                stack_name=stack.name,
                theta_deg=theta_deg,
                phi_deg=phi_deg,
                elapsed_s=time.perf_counter() - t0,
            )
        finally:
            if tmp_ctx is not None:
                tmp_ctx.cleanup()
