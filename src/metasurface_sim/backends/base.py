"""Unified pluggable solver backend interface, MIT license guardrail, and e^{+jwt}<->e^{-iwt} ConventionBridge.

Every electromagnetic solver integrated into `metasurface-sim` (native MIT core,
permissive MIT/Apache-2.0 adapters, and isolated GPL/LGPL subprocess bridges)
implements `SolverBackend` and normalizes all inputs/outputs through
`ConventionBridge` to the canonical `exp(+j*omega*t)` IEEE convention.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from metasurface_sim.geometry.cad import MetasurfaceStack
from metasurface_sim.solvers.rwg_mom import SimulationResult, _axial_ratio_db

TimeHarmonicConvention = Literal["exp_plus_jwt", "exp_minus_iwt"]
SolverParadigm = Literal["mom_ie", "rcwa_fmm", "fem", "fdtd", "tmm", "tmatrix"]
BackendLicense = Literal["MIT", "Apache-2.0", "BSD-3-Clause", "LGPL", "GPLv2", "GPLv3"]
ComputeDevice = Literal["auto", "cpu", "gpu"]

COPYLEFT_LICENSES: frozenset[str] = frozenset({"GPLv2", "GPLv3"})


def detect_compute_hardware() -> dict[str, Any]:
    """Detect available CPU and GPU compute acceleration without requiring GPU libraries."""
    info: dict[str, Any] = {
        "cpu_count": os.cpu_count() or 1,
        "gpu_available": False,
        "gpu_backends": [],
        "gpu_devices": [],
    }
    # Check nvidia-smi (fast, zero Python import overhead)
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                devs = [line.strip() for line in proc.stdout.strip().splitlines() if line.strip()]
                if devs:
                    info["gpu_available"] = True
                    info["gpu_devices"] = devs
        except Exception:
            pass

    # Check optional Python GPU frameworks (cupy, torch, jax) without failing if absent
    for mod_name in ("cupy", "torch", "jax"):
        try:
            mod = __import__(mod_name)
            if mod_name == "cupy":
                if mod.cuda.runtime.getDeviceCount() > 0:
                    info["gpu_available"] = True
                    info["gpu_backends"].append("cupy")
            elif mod_name == "torch":
                if mod.cuda.is_available():
                    info["gpu_available"] = True
                    info["gpu_backends"].append("torch-cuda")
                elif hasattr(mod.backends, "mps") and mod.backends.mps.is_available():
                    info["gpu_available"] = True
                    info["gpu_backends"].append("torch-mps")
            elif mod_name == "jax":
                gpu_devs = [d for d in mod.devices() if d.platform in ("gpu", "cuda", "rocm")]
                if gpu_devs:
                    info["gpu_available"] = True
                    info["gpu_backends"].append("jax-gpu")
        except Exception:
            continue
    return info


def resolve_device(device: ComputeDevice, supports_gpu: bool) -> Literal["cpu", "gpu"]:
    """Resolve user device preference ('auto', 'cpu', 'gpu') safely."""
    if device == "cpu":
        return "cpu"
    hw = detect_compute_hardware()
    if device == "gpu":
        if not supports_gpu:
            raise ValueError("Requested device='gpu', but this backend does not support GPU execution.")
        if not hw["gpu_available"]:
            raise RuntimeError("Requested device='gpu', but no GPU device was detected.")
        return "gpu"
    # device == "auto"
    if supports_gpu and hw["gpu_available"]:
        return "gpu"
    return "cpu"


# =============================================================================
# Convention Bridge: exp(+j*omega*t) <-> exp(-i*omega*t)
# =============================================================================


class ConventionBridge:
    """Lossless translator between canonical IEEE `exp(+j*w*t)` and optics `exp(-i*w*t)`.

    Under `exp(+j*w*t)`:
      - Passive dielectrics:  eps_r = eps' - j*eps''  (Im(eps_r) <= 0)
      - Passive magnetic:     mu_r  = mu'  - j*mu''   (Im(mu_r) <= 0)
      - Passive sheet Z_s:    Z_s   = R + j*X         (Re(Z_s) >= 0)
      - Forward plane wave:   exp(-j * k * z)
      - Scattering S_mn:      S_plus = conj(S_minus)

    Under `exp(-i*w*t)` (Meep, Palace, fmmax, treams, S4, torcwa):
      - All complex material parameters and scattering amplitudes are exact complex conjugates.
    """

    @staticmethod
    def to_backend(val: complex | np.ndarray, convention: TimeHarmonicConvention) -> complex | np.ndarray:
        """Convert a complex scalar/tensor from canonical `exp(+j*w*t)` to `convention`."""
        if convention == "exp_plus_jwt":
            return val
        if convention == "exp_minus_iwt":
            return np.conj(val) if isinstance(val, np.ndarray) else complex(val).conjugate()
        raise ValueError(f"Unknown time-harmonic convention: {convention!r}")

    @staticmethod
    def from_backend(val: complex | np.ndarray, convention: TimeHarmonicConvention) -> complex | np.ndarray:
        """Convert a complex scattering amplitude/field from `convention` back to `exp(+j*w*t)`."""
        if convention == "exp_plus_jwt":
            return val
        if convention == "exp_minus_iwt":
            return np.conj(val) if isinstance(val, np.ndarray) else complex(val).conjugate()
        raise ValueError(f"Unknown time-harmonic convention: {convention!r}")

    @staticmethod
    def build_simulation_result(
        *,
        stack_name: str,
        freqs_ghz: np.ndarray,
        theta_deg: float,
        phi_deg: float,
        r_xx: np.ndarray,
        r_xy: np.ndarray,
        r_yx: np.ndarray,
        r_yy: np.ndarray,
        t_xx: np.ndarray,
        t_xy: np.ndarray,
        t_yx: np.ndarray,
        t_yy: np.ndarray,
        p_grating_ref_x: np.ndarray | None = None,
        p_grating_ref_y: np.ndarray | None = None,
        p_grating_trans_x: np.ndarray | None = None,
        p_grating_trans_y: np.ndarray | None = None,
        num_edges: int = 0,
        num_triangles: int = 0,
        num_modes: int = 1,
        elapsed_s: float = 0.0,
        convention: TimeHarmonicConvention = "exp_plus_jwt",
        meshes: list[Any] | None = None,
        j_coeffs: np.ndarray | None = None,
    ) -> SimulationResult:
        """Construct a canonical `SimulationResult` from raw Jones matrices in any convention."""
        freqs = np.asarray(freqs_ghz, dtype=np.float64)
        nf = freqs.shape[0]

        def _norm(arr: np.ndarray) -> np.ndarray:
            a = np.asarray(arr, dtype=np.complex128)
            return np.conj(a) if convention == "exp_minus_iwt" else a.copy()

        rxx, rxy, ryx, ryy = _norm(r_xx), _norm(r_xy), _norm(r_yx), _norm(r_yy)
        txx, txy, tyx, tyy = _norm(t_xx), _norm(t_xy), _norm(t_yx), _norm(t_yy)

        z_zero = np.zeros(nf, dtype=np.float64)
        pg_rx = z_zero.copy() if p_grating_ref_x is None else np.asarray(p_grating_ref_x, dtype=np.float64)
        pg_ry = z_zero.copy() if p_grating_ref_y is None else np.asarray(p_grating_ref_y, dtype=np.float64)
        pg_tx = z_zero.copy() if p_grating_trans_x is None else np.asarray(p_grating_trans_x, dtype=np.float64)
        pg_ty = z_zero.copy() if p_grating_trans_y is None else np.asarray(p_grating_trans_y, dtype=np.float64)

        abs_rxx2 = np.abs(rxx) ** 2
        abs_rxy2 = np.abs(rxy) ** 2
        abs_ryx2 = np.abs(ryx) ** 2
        abs_ryy2 = np.abs(ryy) ** 2

        abs_txx2 = np.abs(txx) ** 2
        abs_txy2 = np.abs(txy) ** 2
        abs_tyx2 = np.abs(tyx) ** 2
        abs_tyy2 = np.abs(tyy) ** 2

        a_co_x = 1.0 - abs_rxx2 - abs_txx2
        a_co_y = 1.0 - abs_ryy2 - abs_tyy2
        a_true_x = 1.0 - abs_rxx2 - abs_ryx2 - abs_txx2 - abs_tyx2 - pg_rx - pg_tx
        a_true_y = 1.0 - abs_ryy2 - abs_rxy2 - abs_tyy2 - abs_txy2 - pg_ry - pg_ty

        pcr_x = np.where(abs_rxx2 + abs_ryx2 > 1e-24, abs_ryx2 / np.maximum(abs_rxx2 + abs_ryx2, 1e-24), 0.0)
        pcr_y = np.where(abs_ryy2 + abs_rxy2 > 1e-24, abs_rxy2 / np.maximum(abs_ryy2 + abs_rxy2, 1e-24), 0.0)
        pcr_t_x = np.where(abs_txx2 + abs_tyx2 > 1e-24, abs_tyx2 / np.maximum(abs_txx2 + abs_tyx2, 1e-24), 0.0)
        pcr_t_y = np.where(abs_tyy2 + abs_txy2 > 1e-24, abs_txy2 / np.maximum(abs_tyy2 + abs_txy2, 1e-24), 0.0)

        # IEEE RHCP/LHCP Jones matrices under exp(+j*w*t)
        t_rr = 0.5 * ((txx + tyy) + 1j * (txy - tyx))
        t_rl = 0.5 * ((txx - tyy) - 1j * (txy + tyx))
        t_lr = 0.5 * ((txx - tyy) + 1j * (txy + tyx))
        t_ll = 0.5 * ((txx + tyy) - 1j * (txy - tyx))

        r_rr = 0.5 * ((rxx - ryy) + 1j * (rxy + ryx))
        r_rl = 0.5 * ((rxx + ryy) - 1j * (rxy - ryx))
        r_lr = 0.5 * ((rxx + ryy) + 1j * (rxy - ryx))
        r_ll = 0.5 * ((rxx - ryy) - 1j * (rxy + ryx))

        ar_ref_x_db = _axial_ratio_db(rxx, ryx)
        ar_ref_y_db = _axial_ratio_db(rxy, ryy)

        at_lin_x = abs_tyx2 - abs_txy2
        at_circ = np.abs(t_rl) ** 2 - np.abs(t_lr) ** 2

        r_uu = 0.5 * (rxx + ryy + rxy + ryx)
        r_vv = 0.5 * (rxx + ryy - rxy - ryx)
        phase_diff_uv_deg = np.degrees(np.angle(r_uu / np.where(np.abs(r_vv) > 1e-24, r_vv, 1e-24)))

        max_passivity_violation = float(max(0.0, float(np.max(-a_true_x)), float(np.max(-a_true_y))))
        max_reciprocity_error = float(
            max(float(np.max(np.abs(rxy - ryx))), float(np.max(np.abs(txy - tyx))))
        )

        return SimulationResult(
            stack_name=stack_name,
            freqs_ghz=freqs,
            theta_deg=theta_deg,
            phi_deg=phi_deg,
            r_xx=rxx,
            r_xy=rxy,
            r_yx=ryx,
            r_yy=ryy,
            t_xx=txx,
            t_xy=txy,
            t_yx=tyx,
            t_yy=tyy,
            p_grating_ref_x=pg_rx,
            p_grating_ref_y=pg_ry,
            p_grating_trans_x=pg_tx,
            p_grating_trans_y=pg_ty,
            a_co_x=a_co_x,
            a_co_y=a_co_y,
            a_true_x=a_true_x,
            a_true_y=a_true_y,
            pcr_x=pcr_x,
            pcr_y=pcr_y,
            pcr_t_x=pcr_t_x,
            pcr_t_y=pcr_t_y,
            r_rr=r_rr,
            r_rl=r_rl,
            r_lr=r_lr,
            r_ll=r_ll,
            t_rr=t_rr,
            t_rl=t_rl,
            t_lr=t_lr,
            t_ll=t_ll,
            ar_ref_x_db=ar_ref_x_db,
            ar_ref_y_db=ar_ref_y_db,
            at_lin_x=at_lin_x,
            at_circ=at_circ,
            r_uu=r_uu,
            r_vv=r_vv,
            phase_diff_uv_deg=phase_diff_uv_deg,
            max_passivity_violation=max_passivity_violation,
            max_reciprocity_error=max_reciprocity_error,
            num_edges=num_edges,
            num_triangles=num_triangles,
            num_modes=num_modes,
            elapsed_s=elapsed_s,
            meshes=meshes or [],
            j_coeffs=j_coeffs,
        )


# =============================================================================
# SolverBackend Protocol & Capabilities
# =============================================================================


@dataclass(frozen=True)
class BackendCapabilities:
    """Declarative capability & license descriptor for a solver backend."""

    name: str
    paradigm: SolverParadigm
    license: BackendLicense
    isolated_subprocess: bool
    time_convention: TimeHarmonicConvention = "exp_plus_jwt"
    supports_gpu: bool = False
    supports_oblique: bool = True
    supports_anisotropic: bool = False
    supports_gyrotropic: bool = False
    supports_skewed_lattice: bool = False
    supports_lumped_ports: bool = False
    supports_volumetric_3d: bool = False
    supports_time_domain: bool = False
    supports_slot_mfie: bool = False
    description: str = ""

    def __post_init__(self) -> None:
        # Strict MIT license boundary guardrail: GPL/LGPL solvers MUST run in isolated subprocesses.
        if self.license in COPYLEFT_LICENSES and not self.isolated_subprocess:
            raise ValueError(
                f"License guardrail violation: backend {self.name!r} has copyleft license "
                f"{self.license!r} and MUST set isolated_subprocess=True to preserve MIT licensing."
            )


class SolverBackend(ABC):
    """Abstract interface implemented by all native and external metasurface solver backends."""

    @abstractmethod
    def capabilities(self) -> BackendCapabilities:
        """Return immutable capabilities & license metadata."""

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the backend's runtime dependencies / binaries are installed."""

    def version(self) -> str | None:
        """Return backend version string if available."""
        return None

    @abstractmethod
    def solve(
        self,
        stack: MetasurfaceStack,
        freqs_ghz: np.ndarray | list[float],
        *,
        theta_deg: float = 0.0,
        phi_deg: float = 0.0,
        device: ComputeDevice = "auto",
        **kwargs: Any,
    ) -> SimulationResult:
        """Run electromagnetic simulation and return canonical `exp(+j*w*t)` `SimulationResult`."""


# =============================================================================
# Backend Registry, Doctor & Auto-Router
# =============================================================================


@dataclass
class GateCheckResult:
    """Result of one analytical verification gate test on a backend."""

    test_name: str
    passed: bool
    max_error: float
    tolerance: float
    detail: str = ""


class BackendRegistry:
    """Central registry, availability doctor, and multi-paradigm cross-validation router."""

    def __init__(self) -> None:
        self._backends: dict[str, SolverBackend] = {}

    def register(self, backend: SolverBackend, *, overwrite: bool = True) -> None:
        caps = backend.capabilities()
        if not overwrite and caps.name in self._backends:
            raise KeyError(f"Backend {caps.name!r} is already registered.")
        self._backends[caps.name] = backend

    def get(self, name: str) -> SolverBackend:
        key = name.strip().lower()
        # Support aliases ("fem" -> "fem_ngsolve", "tmm" -> "berreman_tmm")
        aliases = {"fem": "fem_ngsolve", "tmm": "berreman_tmm", "mom": "rwg_mom"}
        key = aliases.get(key, key)
        if key not in self._backends:
            raise KeyError(
                f"Unknown solver backend {name!r}. Available: {sorted(self._backends.keys())}"
            )
        return self._backends[key]

    def list_backends(self, *, available_only: bool = False) -> list[BackendCapabilities]:
        out: list[BackendCapabilities] = []
        for backend in self._backends.values():
            if available_only and not backend.is_available():
                continue
            out.append(backend.capabilities())
        return out

    def doctor(self) -> dict[str, Any]:
        """Inspect local CPU/GPU hardware and all registered solver backends."""
        hw = detect_compute_hardware()
        rows: list[dict[str, Any]] = []
        for name, backend in sorted(self._backends.items()):
            caps = backend.capabilities()
            avail = backend.is_available()
            rows.append(
                {
                    "name": name,
                    "paradigm": caps.paradigm,
                    "license": caps.license,
                    "isolated_subprocess": caps.isolated_subprocess,
                    "available": avail,
                    "version": backend.version() if avail else None,
                    "gpu": caps.supports_gpu,
                    "time_domain": caps.supports_time_domain,
                    "description": caps.description,
                }
            )
        return {"hardware": hw, "backends": rows}

    def recommend_cross_validation_pair(
        self,
        stack: MetasurfaceStack,
        *,
        available_only: bool = True,
    ) -> list[str]:
        """Recommend >= 2 mathematically distinct paradigms tailored to `stack`'s physics."""
        has_inclusions = any(bool(layer.inclusions) for layer in stack.dielectric_layers)
        has_ports = any(bool(p.lumped_ports) for p in stack.planes) or bool(stack.vias)
        has_planes = len(stack.planes) > 0
        has_full_tensor = any(
            getattr(layer.material, "is_full_tensor", False) for layer in stack.dielectric_layers
        ) or any(getattr(p.conductor, "is_gyrotropic", False) for p in stack.planes)

        if not has_planes and not has_inclusions:
            preferred = ["berreman_tmm", "rcwa", "rwg_mom", "palace_fem", "openems_fdtd"]
        elif has_full_tensor and not has_planes:
            preferred = ["berreman_tmm", "rcwa", "palace_fem"]
        elif has_inclusions and not has_planes:
            preferred = ["rcwa", "fem_ngsolve", "palace_fem", "meep_fdtd"]
        elif has_ports:
            preferred = ["rwg_mom", "openems_fdtd", "palace_fem", "rcwa"]
        else:
            preferred = ["rwg_mom", "rcwa", "openems_fdtd", "palace_fem", "fem_ngsolve", "meep_fdtd"]

        chosen: list[str] = []
        used_paradigms: set[str] = set()
        for name in preferred:
            if name not in self._backends:
                continue
            b = self._backends[name]
            if available_only and not b.is_available():
                continue
            p = b.capabilities().paradigm
            if p not in used_paradigms:
                chosen.append(name)
                used_paradigms.add(p)
            if len(chosen) >= 2:
                break
        return chosen


def run_backend_analytical_gate(
    backend: SolverBackend,
    *,
    tol_fresnel: float = 1e-2,
    tol_salisbury: float = 2e-2,
    **solve_kwargs: Any,
) -> list[GateCheckResult]:
    """Verify a SolverBackend against exact analytical benchmarks in canonical `exp(+j*w*t)`."""
    from metasurface_sim.constants import ETA0
    from metasurface_sim.geometry.cad import DielectricLayerSpec, PatternedPlane, mm, rect
    from metasurface_sim.materials import ConstantDielectric, ResistiveSheet
    from metasurface_sim.solvers.multilayer_green import analytical_fresnel_slab

    results: list[GateCheckResult] = []
    if not backend.is_available():
        return [
            GateCheckResult(
                test_name="availability",
                passed=False,
                max_error=float("inf"),
                tolerance=0.0,
                detail=f"Backend {backend.capabilities().name!r} is not installed/available.",
            )
        ]

    # Gate 1: Homogeneous dielectric slab (er=4.0, tan_d=0.02, h=2.0 mm, no ground)
    freqs = np.array([10.0, 15.0], dtype=float)
    slab = MetasurfaceStack(
        name="gate_fresnel_slab",
        period_x_m=mm(5.0),
        period_y_m=mm(5.0),
        dielectric_layers=[DielectricLayerSpec(ConstantDielectric(name="D", er=4.0, tan_d=0.02), mm(2.0))],
        planes=[],
        has_ground_plane=False,
    )
    res_slab = backend.solve(slab, freqs, theta_deg=0.0, phi_deg=0.0, **solve_kwargs)
    mat_d = slab.dielectric_layers[0].material
    r_an = np.array(
        [analytical_fresnel_slab(float(f), mm(2.0), mat_d.eps_r(float(f)))[2] for f in freqs],
        dtype=np.complex128,
    )
    t_an = np.array(
        [analytical_fresnel_slab(float(f), mm(2.0), mat_d.eps_r(float(f)))[3] for f in freqs],
        dtype=np.complex128,
    )
    err_slab = float(max(np.max(np.abs(res_slab.r_xx - r_an)), np.max(np.abs(res_slab.t_xx - t_an))))
    results.append(
        GateCheckResult(
            test_name="fresnel_slab_complex_rt",
            passed=err_slab <= tol_fresnel,
            max_error=err_slab,
            tolerance=tol_fresnel,
            detail=f"max|Delta(r,t)|={err_slab:.2e}",
        )
    )

    # Gate 2: Quarter-wave Salisbury screen (R_s = ETA0 over d = lambda/4 air -> R = 0 at 10 GHz)
    f_sal = np.array([10.0], dtype=float)
    d_qw = 0.25 * (299792458.0 / 10e9)
    sal = MetasurfaceStack(
        name="gate_salisbury",
        period_x_m=mm(5.0),
        period_y_m=mm(5.0),
        dielectric_layers=[DielectricLayerSpec(ConstantDielectric(name="Air", er=1.0, tan_d=0.0), d_qw)],
        planes=[
            PatternedPlane(
                geometry=rect(0.0, 0.0, mm(5.0), mm(5.0)),
                conductor=ResistiveSheet(name="Rs377", r_sheet_ohm_sq=ETA0),
                thickness_m=1e-6,
            )
        ],
        has_ground_plane=True,
    )
    res_sal = backend.solve(sal, f_sal, theta_deg=0.0, phi_deg=0.0, **solve_kwargs)
    err_sal = float(np.max(np.abs(res_sal.r_xx)))
    results.append(
        GateCheckResult(
            test_name="salisbury_screen_zero_reflection",
            passed=err_sal <= tol_salisbury,
            max_error=err_sal,
            tolerance=tol_salisbury,
            detail=f"|r_xx(10 GHz)|={err_sal:.2e}, A_true={float(res_sal.a_true_x[0]):.4f}",
        )
    )

    # Gate 3: Passivity & reciprocity
    err_pass = max(res_slab.max_passivity_violation, res_sal.max_passivity_violation)
    results.append(
        GateCheckResult(
            test_name="passivity_bound",
            passed=err_pass <= 1e-3,
            max_error=err_pass,
            tolerance=1e-3,
            detail=f"max_passivity_violation={err_pass:.2e}",
        )
    )
    return results


BACKEND_REGISTRY = BackendRegistry()
