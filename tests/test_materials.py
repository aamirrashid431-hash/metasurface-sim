"""Unit tests for the dispersive, anisotropic, tunable, and lumped EM material library."""

from __future__ import annotations

import math

import pytest

from metasurface_sim.constants import ETA0, MU0, ghz_to_omega
from metasurface_sim.materials import (
    PEC,
    AnisotropicDielectric,
    ConstantDielectric,
    DjordjevicSarkarDielectric,
    DrudeMetal,
    GrapheneKubo,
    InSbModel,
    LossyMetal,
    LumpedLoad,
    ResistiveSheet,
    TabulatedDielectric,
    VO2Model,
    get_standard_conductor,
    get_standard_dielectric,
)


def test_constant_and_djordjevic_sarkar_dielectrics() -> None:
    fr4 = ConstantDielectric(name="FR-4", er=4.3, tan_d=0.025)
    e = fr4.eps_r(10.0)
    assert pytest.approx(e.real, rel=1e-12) == 4.3
    assert pytest.approx(e.imag, rel=1e-12) == -4.3 * 0.025

    ds = DjordjevicSarkarDielectric(name="FR-4 DS", er_ref=4.3, tan_d_ref=0.025, f_ref_ghz=10.0)
    e10 = ds.eps_r(10.0)
    assert pytest.approx(e10.real, rel=1e-9) == 4.3
    assert pytest.approx(e10.imag, rel=1e-9) == -4.3 * 0.025
    # Causal normal dispersion: Re(eps_r) decreases slightly as frequency increases
    assert ds.eps_r(1.0).real > ds.eps_r(10.0).real > ds.eps_r(100.0).real
    assert ds.eps_r(1.0).imag < 0.0 and ds.eps_r(100.0).imag < 0.0


def test_anisotropic_and_tabulated_dielectrics(tmp_path) -> None:
    aniso = AnisotropicDielectric(name="Uniaxial", er_x=3.0, er_y=3.0, er_z=5.0, tan_d_x=0.01, tan_d_y=0.01, tan_d_z=0.02)
    ex, ey, ez = aniso.eps_tensor(10.0)
    assert ex == ey and ez.real == pytest.approx(5.0) and ez.imag < 0.0

    csv_file = tmp_path / "tab.csv"
    csv_file.write_text("# freq_ghz,er,tan_d\n5.0,4.5,0.02\n15.0,4.1,0.03\n", encoding="utf-8")
    tab = TabulatedDielectric.from_csv("TabFR4", csv_file)
    e_mid = tab.eps_r(10.0)
    assert e_mid.real == pytest.approx(4.3)
    assert -e_mid.imag / e_mid.real == pytest.approx(0.025)


def test_lossy_metal_finite_thickness_limits() -> None:
    cu = LossyMetal(name="Copper", conductivity_s_m=5.8e7)
    # Thick limit (t >> delta at 10 GHz, delta ~ 0.66 um): Z_s -> (1+j)*sqrt(w*mu0/(2*sigma))
    w = ghz_to_omega(10.0)
    rs_inf = math.sqrt(w * MU0 / (2.0 * 5.8e7))
    z_thick = cu.surface_impedance(10.0, thickness_m=35e-6)
    assert z_thick.real == pytest.approx(rs_inf, rel=1e-4)
    assert z_thick.imag == pytest.approx(rs_inf, rel=1e-4)

    # Thin limit (t << delta): Z_s -> 1 / (sigma * t)
    z_thin = cu.surface_impedance(0.01, thickness_m=10e-9)
    assert z_thin.real == pytest.approx(1.0 / (5.8e7 * 10e-9), rel=1e-3)


def test_drude_graphene_vo2_insb_passivity_and_tunability() -> None:
    # Drude gold in THz: Re(sigma) > 0, Im(eps_r) < 0, Re(Z_s) > 0
    au = DrudeMetal(name="Gold")
    eps_au = au.bulk_eps_r(1000.0)
    assert eps_au.real < 0.0 and eps_au.imag < 0.0
    assert au.surface_impedance(1000.0, thickness_m=200e-9).real > 0.0

    # Graphene Kubo: higher mu_c -> higher surface conductivity
    g_lo = GrapheneKubo(mu_c_ev=0.2, tau_ps=0.5)
    g_hi = GrapheneKubo(mu_c_ev=0.8, tau_ps=0.5)
    s_lo = g_lo.surface_conductivity(1000.0)
    s_hi = g_hi.surface_conductivity(1000.0)
    assert s_lo.real > 0.0 and s_hi.real > s_lo.real
    # Under exp(+j*w*t), intraband graphene at 1 THz is inductive (Im(sigma) < 0, Im(Z_s) > 0)
    assert s_hi.imag < 0.0
    assert g_hi.surface_impedance(1000.0).imag > 0.0

    # VO2 insulator -> metal transition
    vo2_ins = VO2Model(conductivity_s_m=20.0)
    vo2_met = VO2Model(conductivity_s_m=2.0e5)
    assert abs(vo2_met.surface_impedance(1000.0)) < abs(vo2_ins.surface_impedance(1000.0)) * 1e-2

    # InSb thermal carrier density increases sharply with T
    insb_cold = InSbModel(temperature_k=220.0)
    insb_hot = InSbModel(temperature_k=360.0)
    assert insb_hot.carrier_density_m3() > insb_cold.carrier_density_m3() * 10.0


def test_lumped_loads_and_presets() -> None:
    res = LumpedLoad(topology="series", r_ohm=100.0, l_nh=1.0, c_pf=0.5)
    z = res.impedance(10.0)
    w = ghz_to_omega(10.0)
    assert z.real == pytest.approx(100.0)
    assert z.imag == pytest.approx(w * 1e-9 - 1.0 / (w * 0.5e-12))

    pin_on = LumpedLoad.pin_diode_on()
    pin_off = LumpedLoad.pin_diode_off()
    assert abs(pin_on.impedance(5.0)) < abs(pin_off.impedance(5.0))

    assert PEC().surface_impedance(10.0) == 0.0j
    assert ResistiveSheet(r_sheet_ohm_sq=ETA0).surface_impedance(10.0).real == pytest.approx(ETA0)
    assert get_standard_dielectric("fr4").eps_r(10.0).real == pytest.approx(4.3)
    assert get_standard_conductor("copper").surface_impedance(10.0).real > 0.0
