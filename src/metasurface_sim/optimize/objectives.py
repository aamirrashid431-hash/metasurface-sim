"""Composable physical objective functions for parametric shape & adjoint topology metasurface design."""

from __future__ import annotations

from typing import Callable, Literal

import numpy as np

from metasurface_sim.solvers.rwg_mom import SimulationResult

ObjectiveFn = Callable[[SimulationResult], float]


def broadband_absorption_objective(
    *,
    pol: Literal["x", "y", "both"] = "both",
    target_absorption: float = 1.0,
) -> ObjectiveFn:
    """Return minimization loss L = mean((target - A_true)^2) over the simulated frequency band."""

    def _loss(res: SimulationResult) -> float:
        if pol == "x":
            return float(np.mean((target_absorption - res.a_true_x) ** 2))
        if pol == "y":
            return float(np.mean((target_absorption - res.a_true_y) ** 2))
        return float(
            0.5 * (np.mean((target_absorption - res.a_true_x) ** 2) + np.mean((target_absorption - res.a_true_y) ** 2))
        )

    return _loss


def pcr_objective(
    *,
    pol: Literal["x", "y"] = "x",
    use_efficiency: bool = True,
) -> ObjectiveFn:
    """Return minimization loss maximizing cross-polarization conversion (eta_CPC = |r_cr|^2 or PCR)."""

    def _loss(res: SimulationResult) -> float:
        if use_efficiency:
            val = res.eta_cpc_x if pol == "x" else res.eta_cpc_y
        else:
            val = res.pcr_x if pol == "x" else res.pcr_y
        return float(np.mean((1.0 - val) ** 2))

    return _loss


def phase_amplitude_objective(
    target_complex: complex | np.ndarray,
    *,
    channel: Literal["r_xx", "r_yy", "r_xy", "r_yx", "t_xx", "t_yy"] = "r_xx",
) -> ObjectiveFn:
    """Return minimization loss L = mean(|S_channel(f) - target_complex|^2) for meta-atom phase libraries."""

    def _loss(res: SimulationResult) -> float:
        actual = getattr(res, channel)
        return float(np.mean(np.abs(actual - target_complex) ** 2))

    return _loss
