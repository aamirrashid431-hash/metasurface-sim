"""Unit tests for Shapely parametric CAD and conformal periodic RWG mesher."""

from __future__ import annotations

import math

import numpy as np
import pytest

from metasurface_sim.geometry.cad import (
    LumpedPortSpec,
    PatternedPlane,
    mm,
    rect,
    ring,
    square_ring,
)
from metasurface_sim.geometry.mesher import mesh_patterned_plane
from metasurface_sim.materials import PEC, LumpedLoad


def test_conformal_circular_ring_area_and_edge_lengths() -> None:
    r_out, r_in = mm(3.8), mm(2.6)
    geom = ring(0.0, 0.0, r_outer=r_out, r_inner=r_in, n_seg=48)
    plane = PatternedPlane(geometry=geom, conductor=PEC())
    h_max = mm(1.0)
    mesh = mesh_patterned_plane(plane, mm(10.0), mm(10.0), h_max=h_max)

    assert mesh.num_triangles > 40
    assert mesh.num_edges > 40

    # Conformal mesh area matches Shapely polygon area to machine precision and exact annulus within 1%
    exact_annulus = math.pi * (r_out**2 - r_in**2)
    mesh_area = float(np.sum(mesh.tri_areas))
    assert mesh_area == pytest.approx(geom.area, rel=1e-9)
    assert mesh_area == pytest.approx(exact_annulus, rel=0.01)

    # All RWG edges strictly obey Rivara refinement bound (<= 1.46 * h_max)
    assert float(np.max(mesh.edge_lengths)) <= 1.46 * h_max


def test_periodic_wall_edge_pairing_on_full_sheet() -> None:
    p = mm(6.0)
    plane = PatternedPlane(geometry=rect(0.0, 0.0, p, p), conductor=PEC())
    mesh = mesh_patterned_plane(plane, p, p, h_max=mm(1.5))

    # Full unit cell has periodic edges on BOTH x and y walls
    x_periodic = int(np.sum(mesh.periodic_shift[:, 0] != 0))
    y_periodic = int(np.sum(mesh.periodic_shift[:, 1] != 0))
    assert x_periodic >= 4
    assert y_periodic >= 4
    # On a closed torus (full unit cell), every triangle edge is shared => Ne == 3 * Nt / 2
    assert 2 * mesh.num_edges == 3 * mesh.num_triangles


def test_lumped_port_collinear_edge_binding() -> None:
    w_out, w_in = mm(7.2), mm(5.6)
    arm_mid = 0.25 * (w_out + w_in)
    half_arm = 0.25 * (w_out - w_in) + mm(0.05)
    port = LumpedPortSpec(
        p1=(0.0, arm_mid - half_arm),
        p2=(0.0, arm_mid + half_arm),
        load=LumpedLoad(r_ohm=100.0),
        label="R_top",
    )
    plane = PatternedPlane(
        geometry=square_ring(0.0, 0.0, w_out, w_in),
        conductor=PEC(),
        lumped_ports=[port],
    )
    mesh = mesh_patterned_plane(plane, mm(10.0), mm(10.0), h_max=mm(1.0))

    assert len(mesh.lumped_bindings) == 1
    bound_edges = mesh.lumped_bindings[0].edge_indices
    assert len(bound_edges) >= 1
    # Sum of bound edge lengths across the arm equals arm width (w_out - w_in) / 2
    arm_w = 0.5 * (w_out - w_in)
    total_len = float(np.sum(mesh.edge_lengths[bound_edges]))
    assert total_len == pytest.approx(arm_w, rel=1e-4)
