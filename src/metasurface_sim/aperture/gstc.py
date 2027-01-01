"""Generalized Sheet Transition Conditions (GSTC) susceptibility extraction & synthesis.

Implements exact closed-form normal-incidence GSTC inversion and synthesis under canonical
`exp(+j * omega * t)` convention (Holloway-Kuester / Achouri-Salem-Caloz, IEEE TAP 2015):

  - Symmetric (monoisotropic / Huygens) sheet: extracts (chi_ee, chi_mm) [meters]
      chi_ee = (2 / (j*k0)) * (1 - r - t) / (1 + r + t)
      chi_mm = (2 / (j*k0)) * (1 + r - t) / (1 - r + t)
  - Asymmetric bianisotropic (omega-coupled) sheet from (r_+, t_+, r_-, t_-):
      extracts exact (chi_ee, chi_mm, chi_em, chi_me) with zero-error round-trip synthesis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from metasurface_sim.constants import ghz_to_k0
from metasurface_sim.solvers.rwg_mom import SimulationResult


@dataclass
class GSTCSusceptibilities:
    """Extracted tangential surface susceptibilities (meters) under `exp(+j*w*t)`."""

    freqs_ghz: np.ndarray
    chi_ee: np.ndarray  # Electric surface susceptibility (m), passive Im(chi_ee) <= 0
    chi_mm: np.ndarray  # Magnetic surface susceptibility (m), passive Im(chi_mm) <= 0
    chi_em: np.ndarray  # Magnetoelectric coupling (m), zero for symmetric sheets
    chi_me: np.ndarray  # Electromagneto coupling (m), zero for symmetric sheets
    huygens_balance_error: np.ndarray  # |chi_ee - chi_mm| / (|chi_ee| + |chi_mm| + 1e-18)


def extract_gstc_susceptibilities(
    freqs_ghz: np.ndarray | list[float],
    r_plus: np.ndarray,
    t_plus: np.ndarray,
    *,
    r_minus: np.ndarray | None = None,
    t_minus: np.ndarray | None = None,
) -> GSTCSusceptibilities:
    """Extract exact GSTC surface susceptibilities (chi_ee, chi_mm, chi_em, chi_me) in meters.

    If `r_minus` and `t_minus` are omitted, assumes a symmetric sheet (`r_- = r_+`, `t_- = t_+`)
    with zero bianisotropy (`chi_em = chi_me = 0`).
    """
    freqs = np.asarray(freqs_ghz, dtype=np.float64)
    k0 = np.array([ghz_to_k0(float(f)) for f in freqs], dtype=np.float64)
    rp = np.asarray(r_plus, dtype=np.complex128)
    tp = np.asarray(t_plus, dtype=np.complex128)

    if r_minus is None and t_minus is None:
        # Exact symmetric (non-bianisotropic) closed form
        d_e = 1.0 + rp + tp
        d_m = 1.0 - rp + tp
        chi_ee = (2.0 / (1j * k0)) * (1.0 - rp - tp) / np.where(np.abs(d_e) > 1e-15, d_e, 1e-15)
        chi_mm = (2.0 / (1j * k0)) * (1.0 + rp - tp) / np.where(np.abs(d_m) > 1e-15, d_m, 1e-15)
        z0 = np.zeros_like(chi_ee)
        bal = np.abs(chi_ee - chi_mm) / (np.abs(chi_ee) + np.abs(chi_mm) + 1e-18)
        return GSTCSusceptibilities(
            freqs_ghz=freqs,
            chi_ee=chi_ee,
            chi_mm=chi_mm,
            chi_em=z0,
            chi_me=z0,
            huygens_balance_error=bal,
        )

    rm = rp if r_minus is None else np.asarray(r_minus, dtype=np.complex128)
    tm = tp if t_minus is None else np.asarray(t_minus, dtype=np.complex128)

    # Exact 2x2 bianisotropic GSTC linear system per frequency (Achouri-Caloz under exp(+j*w*t)):
    # Forward (+z -> -z):  E_av+ = (1+rp+tp)/2,  H_av+ = (-1+rp-tp)/2,  dE+ = 1+rp-tp, dH+ = 1-rp-tp
    # Backward (-z -> +z): E_av- = (1+rm+tm)/2,  H_av- = (+1-rm+tm)/2,  dE- = tm-1-rm, dH- = 1-rm-tm?
    # Solve directly in normalized a = (j*k0/2) * chi:
    #   Jump Ampère:  -(H_top - H_bot) = a_ee*(E_top + E_bot) + a_em*(H_top + H_bot)
    #   Jump Faraday: +(E_top - E_bot) = -a_mm*(H_top + H_bot) - a_me*(E_top + E_bot)
    nf = freqs.shape[0]
    chi_ee = np.zeros(nf, dtype=np.complex128)
    chi_mm = np.zeros(nf, dtype=np.complex128)
    chi_em = np.zeros(nf, dtype=np.complex128)
    chi_me = np.zeros(nf, dtype=np.complex128)

    for i in range(nf):
        # Forward illumination (from +z): E_top=1+rp, E_bot=tp, H_top=-1+rp, H_bot=-tp
        et_p, eb_p = 1.0 + rp[i], tp[i]
        ht_p, hb_p = -1.0 + rp[i], -tp[i]
        # Backward illumination (from -z): E_bot=1+rm, E_top=tm, H_bot=+1-rm, H_top=+tm
        et_m, eb_m = tm[i], 1.0 + rm[i]
        ht_m, hb_m = tm[i], 1.0 - rm[i]

        mat_av = np.array(
            [
                [et_p + eb_p, ht_p + hb_p],
                [et_m + eb_m, ht_m + hb_m],
            ],
            dtype=np.complex128,
        )
        rhs_amp = np.array([-(ht_p - hb_p), -(ht_m - hb_m)], dtype=np.complex128)
        rhs_far = np.array([-(et_p - eb_p), -(et_m - eb_m)], dtype=np.complex128)

        sol_amp = np.linalg.solve(mat_av, rhs_amp)  # [a_ee, a_em]
        sol_far = np.linalg.solve(mat_av, rhs_far)  # [a_me, a_mm]
        scale = 2.0 / (1j * k0[i])
        chi_ee[i] = scale * sol_amp[0]
        chi_em[i] = scale * sol_amp[1]
        chi_me[i] = scale * sol_far[0]
        chi_mm[i] = scale * sol_far[1]

    bal = np.abs(chi_ee - chi_mm) / (np.abs(chi_ee) + np.abs(chi_mm) + 1e-18)
    return GSTCSusceptibilities(
        freqs_ghz=freqs,
        chi_ee=chi_ee,
        chi_mm=chi_mm,
        chi_em=chi_em,
        chi_me=chi_me,
        huygens_balance_error=bal,
    )


def extract_gstc_from_result(
    res_top: SimulationResult,
    *,
    res_bottom: SimulationResult | None = None,
    pol: Literal["x", "y"] = "x",
) -> GSTCSusceptibilities:
    """Convenience wrapper extracting GSTC susceptibilities directly from `SimulationResult`."""
    rp = res_top.r_xx if pol == "x" else res_top.r_yy
    tp = res_top.t_xx if pol == "x" else res_top.t_yy
    if res_bottom is None:
        return extract_gstc_susceptibilities(res_top.freqs_ghz, rp, tp)
    rm = res_bottom.r_xx if pol == "x" else res_bottom.r_yy
    tm = res_bottom.t_xx if pol == "x" else res_bottom.t_yy
    return extract_gstc_susceptibilities(res_top.freqs_ghz, rp, tp, r_minus=rm, t_minus=tm)


def synthesize_gstc_rt(
    gstc: GSTCSusceptibilities,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact forward GSTC synthesis: compute (r_plus, t_plus, r_minus, t_minus) from susceptibilities."""
    k0 = np.array([ghz_to_k0(float(f)) for f in gstc.freqs_ghz], dtype=np.float64)
    nf = k0.shape[0]
    rp = np.zeros(nf, dtype=np.complex128)
    tp = np.zeros(nf, dtype=np.complex128)
    rm = np.zeros(nf, dtype=np.complex128)
    tm = np.zeros(nf, dtype=np.complex128)

    for i in range(nf):
        c = 0.5j * k0[i]
        a_ee = c * gstc.chi_ee[i]
        a_mm = c * gstc.chi_mm[i]
        a_em = c * gstc.chi_em[i]
        a_me = c * gstc.chi_me[i]

        # Forward: E_top=1+rp, E_bot=tp, H_top=-1+rp, H_bot=-tp
        # Eq1 (Amp): -(rp - 1 + tp) = a_ee*(1+rp+tp) + a_em*(-1+rp-tp)
        #   => (1 + a_ee + a_em)*rp + (1 + a_ee - a_em)*tp = 1 - a_ee + a_em
        # Eq2 (Far): -(1 + rp - tp) = a_me*(1+rp+tp) + a_mm*(-1+rp-tp)
        #   => (1 + a_me + a_mm)*rp + (-1 + a_me - a_mm)*tp = -1 - a_me + a_mm
        m_fwd = np.array(
            [
                [1.0 + a_ee + a_em, 1.0 + a_ee - a_em],
                [1.0 + a_me + a_mm, -1.0 + a_me - a_mm],
            ],
            dtype=np.complex128,
        )
        b_fwd = np.array([1.0 - a_ee + a_em, -1.0 - a_me + a_mm], dtype=np.complex128)
        rp[i], tp[i] = np.linalg.solve(m_fwd, b_fwd)

        # Backward: E_top=tm, E_bot=1+rm, H_top=tm, H_bot=1-rm
        # Eq1 (Amp): -(tm - 1 + rm) = a_ee*(tm+1+rm) + a_em*(tm+1-rm)
        #   => (1 + a_ee - a_em)*rm + (1 + a_ee + a_em)*tm = 1 - a_ee - a_em
        # Eq2 (Far): -(tm - 1 - rm) = a_me*(tm+1+rm) + a_mm*(tm+1-rm)
        #   => (-1 + a_me - a_mm)*rm + (1 + a_me + a_mm)*tm = 1 - a_me - a_mm
        m_bwd = np.array(
            [
                [1.0 + a_ee - a_em, 1.0 + a_ee + a_em],
                [-1.0 + a_me - a_mm, 1.0 + a_me + a_mm],
            ],
            dtype=np.complex128,
        )
        b_bwd = np.array([1.0 - a_ee - a_em, 1.0 - a_me - a_mm], dtype=np.complex128)
        rm[i], tm[i] = np.linalg.solve(m_bwd, b_bwd)

    return rp, tp, rm, tm
