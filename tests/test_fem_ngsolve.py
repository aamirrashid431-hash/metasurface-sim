"""3D Volumetric Periodic H(curl) NGSolve FEM tests and 3-way cross-solver validation."""

from __future__ import annotations

import numpy as np
import pytest

from metasurface_sim.geometry.cad import mm
from metasurface_sim.geometry.presets import (
    all_dielectric_grating,
    anisotropic_slab,
    diagonal_cutwire,
    fresnel_slab,
    salisbury_screen,
)
from metasurface_sim.solvers.fem_ngsolve import HAS_NGSOLVE, solve_fem_ngsolve
from metasurface_sim.solvers.multilayer_green import analytical_fresnel_slab
from metasurface_sim.solvers.rcwa import solve_rcwa
from metasurface_sim.solvers.rwg_mom import solve_rwg_mom

pytestmark = pytest.mark.skipif(not HAS_NGSOLVE, reason="NGSolve optional extra not installed")


@pytest.mark.parametrize("theta_deg", [0.0, 30.0])
def test_fem_fresnel_slab_normal_and_oblique(theta_deg: float) -> None:
    """3D periodic H(curl) FEM matches exact analytical Fresnel slab at normal and 30 deg oblique incidence."""
    freq = 10.0
    res = solve_fem_ngsolve(
        fresnel_slab(),
        [freq],
        theta_deg=theta_deg,
        phi_deg=0.0,
        order=2,
        maxh_m=mm(2.2),
        air_height_m=mm(4.5),
    )
    r_te, t_te, r_tm, t_tm = analytical_fresnel_slab(
        freq, mm(3.0), 4.0 + 0.0j, theta_deg=theta_deg, has_ground_plane=False
    )
    assert res.r_xx[0] == pytest.approx(r_tm, abs=5e-3)
    assert res.t_xx[0] == pytest.approx(t_tm, abs=5e-3)
    assert res.r_yy[0] == pytest.approx(r_te, abs=5e-3)
    assert res.t_yy[0] == pytest.approx(t_te, abs=5e-3)
    assert abs(res.a_true_x[0]) < 5e-3


def test_fem_salisbury_screen_and_biaxial_anisotropic_slab() -> None:
    res_sal = solve_fem_ngsolve(salisbury_screen(10.0), [10.0], order=2, maxh_m=mm(2.0), air_height_m=mm(4.0))
    assert res_sal.a_true_x[0] > 0.999
    assert abs(res_sal.r_xx[0]) < 1e-2

    # 3D FEM vs RCWA on biaxial anisotropic slab
    freqs = [10.0]
    res_fem = solve_fem_ngsolve(anisotropic_slab(), freqs, order=2, maxh_m=mm(2.2), air_height_m=mm(4.5))
    res_rcwa = solve_rcwa(anisotropic_slab(), freqs, n_harmonics=2)
    assert res_fem.r_xx[0] == pytest.approx(res_rcwa.r_xx[0], abs=5e-3)
    assert res_fem.r_yy[0] == pytest.approx(res_rcwa.r_yy[0], abs=5e-3)
    assert res_fem.t_xx[0] == pytest.approx(res_rcwa.t_xx[0], abs=5e-3)
    assert res_fem.t_yy[0] == pytest.approx(res_rcwa.t_yy[0], abs=5e-3)


def test_cross_validation_rwg_mom_vs_3d_fem_diagonal_cutwire() -> None:
    """Independent cross-validation: 2D Conformal RWG EFIE-MoM vs 3D Volumetric NGSolve FEM on 45-deg cut-wire."""
    stack = diagonal_cutwire(lossless=True)
    freqs = np.array([10.0, 12.0, 14.0])
    res_mom = solve_rwg_mom(stack, freqs, n_harmonics=8, h_max=mm(0.85))
    res_fem = solve_fem_ngsolve(stack, freqs, order=2, maxh_m=mm(1.3), air_height_m=mm(6.5))

    # Cross-pol amplitude |R_yx| and PCR agree closely between 2D IE-MoM and 3D volumetric FEM
    rmse_ryx = float(np.sqrt(np.mean((np.abs(res_mom.r_yx) - np.abs(res_fem.r_yx)) ** 2)))
    rmse_pcr = float(np.sqrt(np.mean((res_mom.pcr_x - res_fem.pcr_x) ** 2)))
    assert rmse_ryx < 0.03
    assert rmse_pcr < 0.04
    # Both solvers confirm lossless energy conservation (|A_true| ~ 0) despite PCR > 0.9
    assert float(np.max(np.abs(res_mom.a_true_x))) < 2e-3
    assert float(np.max(np.abs(res_fem.a_true_x))) < 5e-3


def test_cross_validation_rcwa_vs_3d_fem_all_dielectric_pillar() -> None:
    """Independent cross-validation: 2D Li-RCWA vs 3D Volumetric NGSolve FEM on 3D silicon pillar array."""
    stack = all_dielectric_grating()
    freqs = np.array([8.0, 10.0, 12.0])
    res_rcwa = solve_rcwa(stack, freqs, n_harmonics=4, grid_n=128)
    res_fem = solve_fem_ngsolve(stack, freqs, order=2, maxh_m=mm(1.6), air_height_m=mm(6.0))

    rmse_r = float(np.sqrt(np.mean((np.abs(res_rcwa.r_xx) - np.abs(res_fem.r_xx)) ** 2)))
    rmse_t = float(np.sqrt(np.mean((np.abs(res_rcwa.t_xx) - np.abs(res_fem.t_xx)) ** 2)))
    assert rmse_r < 0.025
    assert rmse_t < 0.025
    assert float(np.max(np.abs(res_fem.a_true_x))) < 1e-2
