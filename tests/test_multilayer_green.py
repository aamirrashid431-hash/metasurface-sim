"""Unit tests for the exact overflow-safe multilayer periodic spectral dyadic Green's function."""

from __future__ import annotations

import math

import numpy as np
import pytest

from metasurface_sim.constants import C0, ETA0, ghz_to_k0
from metasurface_sim.geometry.cad import DielectricLayerSpec, MetasurfaceStack, mm
from metasurface_sim.materials import PEC, ConstantDielectric
from metasurface_sim.solvers.multilayer_green import (
    analytical_fresnel_slab,
    compute_multilayer_greens,
)


@pytest.mark.parametrize("theta_deg", [0.0, 25.0, 55.0])
@pytest.mark.parametrize("has_ground", [False, True])
def test_oblique_fresnel_slab_exact_match(theta_deg: float, has_ground: bool) -> None:
    freq_ghz = 12.0
    d = mm(2.5)
    diel = ConstantDielectric(name="LossySlab", er=4.3, tan_d=0.02)
    stack = MetasurfaceStack(
        name="slab",
        period_x_m=mm(10.0),
        period_y_m=mm(10.0),
        dielectric_layers=[DielectricLayerSpec(material=diel, thickness_m=d)],
        planes=[],
        has_ground_plane=has_ground,
        ground_conductor=PEC(),
    )

    k0 = ghz_to_k0(freq_ghz)
    kx = np.array([k0 * math.sin(math.radians(theta_deg))])
    ky = np.array([0.0])

    spec = compute_multilayer_greens(stack, freq_ghz, kx, ky, active_interfaces=[1])
    r_te, t_te, r_tm, t_tm = analytical_fresnel_slab(
        freq_ghz, d, diel.eps_r(freq_ghz), theta_deg=theta_deg, has_ground_plane=has_ground
    )

    # At phi=0, x is TM and y is TE
    assert spec.r_bare[0, 0] == pytest.approx(r_tm, abs=1e-12)
    assert spec.r_bare[1, 1] == pytest.approx(r_te, abs=1e-12)
    assert spec.t_bare[0, 0] == pytest.approx(t_tm, abs=1e-12)
    assert spec.t_bare[1, 1] == pytest.approx(t_te, abs=1e-12)
    assert abs(spec.r_bare[0, 1]) < 1e-15


def test_quarter_wave_grounded_amc_and_salisbury_impedance() -> None:
    freq_ghz = 10.0
    lam0 = C0 / (freq_ghz * 1e9)
    stack = MetasurfaceStack(
        name="qw_air",
        period_x_m=mm(6.0),
        period_y_m=mm(6.0),
        dielectric_layers=[
            DielectricLayerSpec(material=ConstantDielectric(name="Air", er=1.0, tan_d=0.0), thickness_m=0.25 * lam0)
        ],
        planes=[],
        has_ground_plane=True,
        ground_conductor=PEC(),
    )
    spec = compute_multilayer_greens(stack, freq_ghz, np.array([0.0]), np.array([0.0]), active_interfaces=[1])
    # Quarter-wave air above PEC is an Artificial Magnetic Conductor: R_bare = +1, Z_eq = eta0
    assert spec.r_bare[0, 0] == pytest.approx(1.0 + 0.0j, abs=1e-12)
    assert spec.e_bare_interfaces[0, 0, 0] == pytest.approx(2.0 + 0.0j, abs=1e-12)
    assert spec.z_dyadic[0, 0, 0, 0, 0] == pytest.approx(ETA0 + 0.0j, rel=1e-12)


def test_multilayer_reciprocity_and_extreme_evanescent_stability() -> None:
    stack = MetasurfaceStack(
        name="three_layer",
        period_x_m=mm(10.0),
        period_y_m=mm(10.0),
        dielectric_layers=[
            DielectricLayerSpec(material=ConstantDielectric(name="L1", er=4.3, tan_d=0.02), thickness_m=mm(2.0)),
            DielectricLayerSpec(material=ConstantDielectric(name="L2", er=2.2, tan_d=0.001), thickness_m=mm(1.5)),
            DielectricLayerSpec(material=ConstantDielectric(name="L3", er=3.5, tan_d=0.01), thickness_m=mm(1.0)),
        ],
        planes=[],
        has_ground_plane=False,
    )

    # Include both propagating and extreme high-order evanescent modes (kt * d ~ 500 -> exp(-500) must not overflow!)
    kx = np.array([0.0, 300.0, 2.0e5])
    ky = np.array([0.0, 450.0, 1.5e5])
    spec = compute_multilayer_greens(stack, 10.0, kx, ky, active_interfaces=[0, 1, 2, 3])

    assert np.all(np.isfinite(spec.z_dyadic))
    assert np.all(np.isfinite(spec.z_to_top))
    assert np.all(np.isfinite(spec.z_to_bot))

    # Reciprocity: Z_pq(k) == Z_qp(k)^T to machine precision across all interfaces and modes
    for p in range(4):
        for q in range(4):
            np.testing.assert_allclose(
                spec.z_dyadic[p, q],
                np.swapaxes(spec.z_dyadic[q, p], -1, -2),
                atol=1e-11,
                rtol=1e-11,
            )

    # Passivity: Re(Z_pp) >= 0 on diagonal blocks
    for p in range(4):
        eig_re = np.linalg.eigvalsh(0.5 * (spec.z_dyadic[p, p] + np.conj(np.swapaxes(spec.z_dyadic[p, p], -1, -2))))
        assert float(np.min(eig_re)) >= -1e-10
