"""3D Volumetric Periodic H(curl) Finite-Element (FEM) Cross-Validator via NGSolve.

Convention: exp(+j * omega * t)  (100% consistent with RWG EFIE-MoM & RCWA)
  - Uses Nedelec H(curl) elements of configurable polynomial order (default order=2)
    on a true 3D periodic tetrahedral unit-cell mesh built via netgen.occ.
  - Supports isotropic & diagonal-anisotropic dielectric layers, extruded 3D
    DielectricInclusions, imprinted 2D PEC (Dirichlet) and finite-impedance
    (resistive / copper / graphene / VO2 IBC) PatternedPlanes, grounded or
    ungrounded transmissive stacks, and oblique incidence via Bloch-shifted curl.
  - Optional dependency: `pip install metasurface-sim[fem]` (ngsolve >= 6.2).
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient as orient_polygon

from metasurface_sim.constants import ETA0, ghz_to_k0
from metasurface_sim.geometry.cad import MetasurfaceStack
from metasurface_sim.solvers.rwg_mom import SimulationResult, _axial_ratio_db

try:
    import netgen.occ as occ
    import ngsolve as ngs

    HAS_NGSOLVE = True
except ImportError:  # pragma: no cover - optional extra
    occ = None  # type: ignore[assignment]
    ngs = None  # type: ignore[assignment]
    HAS_NGSOLVE = False


def _extract_polygons(geom: BaseGeometry) -> list[Polygon]:
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area > 0 else []
    if isinstance(geom, MultiPolygon):
        return [g for g in geom.geoms if g.area > 0]
    if hasattr(geom, "geoms"):
        out: list[Polygon] = []
        for g in geom.geoms:
            out.extend(_extract_polygons(g))
        return out
    return []


def _ring_to_occ_face(coords: list[tuple[float, float]], z_m: float) -> Any:
    """Convert a closed 2D CCW coordinate ring to a netgen.occ Face at height z_m."""
    pts = list(coords)
    if len(pts) >= 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-12:
        pts = pts[:-1]
    if len(pts) < 3:
        return None
    # Deduplicate any consecutive near-coincident vertices that upset OCC wire builders
    clean: list[tuple[float, float]] = [pts[0]]
    for pt in pts[1:]:
        if math.hypot(pt[0] - clean[-1][0], pt[1] - clean[-1][1]) > 1e-9:
            clean.append(pt)
    if len(clean) >= 2 and math.hypot(clean[0][0] - clean[-1][0], clean[0][1] - clean[-1][1]) <= 1e-9:
        clean.pop()
    if len(clean) < 3:
        return None

    wp = occ.WorkPlane(occ.Axes((0.0, 0.0, z_m), occ.Z, occ.X))
    wp.MoveTo(float(clean[0][0]), float(clean[0][1]))
    for x, y in clean[1:]:
        wp.LineTo(float(x), float(y))
    wp.Close()
    return wp.Face()


def _shapely_to_occ_faces(geom: BaseGeometry, z_m: float, cell_box: Polygon) -> list[Any]:
    """Convert an arbitrary Shapely geometry (with holes) clipped to the unit cell into OCC Faces."""
    clipped = geom.intersection(cell_box)
    polys = _extract_polygons(clipped)
    faces: list[Any] = []
    for raw_poly in polys:
        poly = orient_polygon(raw_poly, sign=1.0)
        ext_face = _ring_to_occ_face(list(poly.exterior.coords), z_m)
        if ext_face is None:
            continue
        for interior in poly.interiors:
            # Orient hole CCW before constructing its face to subtract
            hole_coords = list(reversed(list(interior.coords)))
            hole_face = _ring_to_occ_face(hole_coords, z_m)
            if hole_face is not None:
                ext_face = ext_face - hole_face
        faces.append(ext_face)
    return faces


def _build_3d_periodic_mesh(
    stack: MetasurfaceStack,
    *,
    air_height_m: float,
    maxh_m: float,
) -> tuple[Any, dict[str, tuple[int, int | None]], list[tuple[int, str, bool]], bool]:
    """Build a 3D periodic tetrahedral unit-cell NGSolve Mesh from a MetasurfaceStack.

    Returns
    -------
    mesh : ngsolve.Mesh
    mat_map : dict[mat_name -> (layer_idx, inclusion_idx_or_None)]
        Maps volumetric material tags to stack dielectric layers/inclusions (-1 = air).
    plane_tags : list[(plane_idx, bc_name, is_pec)]
        Surface boundary names for imprinted PatternedPlanes.
    ground_is_pec : bool
        True if grounded with ideal PEC (Dirichlet), False if finite-Z IBC or ungrounded.
    """
    px = stack.period_x_m
    py = stack.period_y_m
    cell_box = stack.unit_cell_box()

    z_ifaces = [0.0]
    for lay in stack.dielectric_layers:
        z_ifaces.append(z_ifaces[-1] + lay.thickness_m)
    z_top_stack = z_ifaces[-1]

    shapes_to_glue: list[Any] = []
    mat_map: dict[str, tuple[int, int | None]] = {}

    # 1. Bottom airbox if ungrounded
    if not stack.has_ground_plane:
        b_bot = occ.Box((-0.5 * px, -0.5 * py, -air_height_m), (0.5 * px, 0.5 * py, 0.0))
        b_bot.mat("air_bot")
        mat_map["air_bot"] = (-1, None)
        shapes_to_glue.append(b_bot)

    # 2. Dielectric layers (with optional extruded 3D DielectricInclusions)
    for l_idx, lay in enumerate(stack.dielectric_layers):
        z0 = z_ifaces[l_idx]
        z1 = z_ifaces[l_idx + 1]
        bg_box = occ.Box((-0.5 * px, -0.5 * py, z0), (0.5 * px, 0.5 * py, z1))
        inc_solids: list[Any] = []
        for i_idx, inc in enumerate(lay.inclusions):
            inc_faces = _shapely_to_occ_faces(inc.geometry, z0, cell_box)
            er_inc = max(1.0, float(inc.material.eps_r(10.0).real))
            local_h = maxh_m / min(2.0, math.sqrt(er_inc) * 0.6) if er_inc > 4.0 else maxh_m
            for k, f_occ in enumerate(inc_faces):
                solid = f_occ.Extrude(occ.Vec(0.0, 0.0, lay.thickness_m))
                solid.maxh = local_h
                tag = f"inc_{l_idx}_{i_idx}_{k}"
                solid.mat(tag)
                mat_map[tag] = (l_idx, i_idx)
                inc_solids.append(solid)
                bg_box = bg_box - solid
        bg_tag = f"layer_{l_idx}"
        bg_box.mat(bg_tag)
        mat_map[bg_tag] = (l_idx, None)
        shapes_to_glue.append(bg_box)
        shapes_to_glue.extend(inc_solids)

    # 3. Top airbox
    b_top = occ.Box((-0.5 * px, -0.5 * py, z_top_stack), (0.5 * px, 0.5 * py, z_top_stack + air_height_m))
    b_top.mat("air_top")
    mat_map["air_top"] = (-1, None)
    shapes_to_glue.append(b_top)

    # 4. Imprint 2D PatternedPlanes as named internal/interface faces
    plane_tags: list[tuple[int, str, bool]] = []
    for p_idx, plane in enumerate(stack.planes):
        iface = stack.resolved_interface_idx(plane)
        z_p = z_ifaces[iface]
        zs_probe = plane.conductor.surface_impedance(10.0, thickness_m=plane.thickness_m)
        is_pec = abs(zs_probe) < 1e-12
        bc_name = f"pec_plane_{p_idx}" if is_pec else f"ibc_plane_{p_idx}"

        # Check if full unit cell sheet (avoid creating redundant overlapping face if full cell)
        clipped = plane.geometry.intersection(cell_box)
        is_full_cell = abs(clipped.area - px * py) < 1e-9 * px * py
        if not is_full_cell:
            p_faces = _shapely_to_occ_faces(plane.geometry, z_p, cell_box)
            for f_occ in p_faces:
                f_occ.name = bc_name
                shapes_to_glue.append(f_occ)
        plane_tags.append((p_idx, bc_name, is_pec))

    geo = occ.Glue(shapes_to_glue)

    # Tag top port, bottom port / ground, and any full-cell interface sheets
    tol = max(1e-9, min(px, py) * 1e-5)
    full_cell_ifaces: dict[int, str] = {}
    for p_idx, bc_name, _ in plane_tags:
        plane = stack.planes[p_idx]
        clipped = plane.geometry.intersection(cell_box)
        if abs(clipped.area - px * py) < 1e-9 * px * py:
            full_cell_ifaces[stack.resolved_interface_idx(plane)] = bc_name

    for f in geo.faces:
        c = f.center
        if abs(c.z - (z_top_stack + air_height_m)) < tol:
            f.name = "port_top"
        elif not stack.has_ground_plane and abs(c.z - (-air_height_m)) < tol:
            f.name = "port_bot"
        elif stack.has_ground_plane and abs(c.z - 0.0) < tol:
            f.name = "ground"
        else:
            for iface_id, bc_name in full_cell_ifaces.items():
                if abs(c.z - z_ifaces[iface_id]) < tol:
                    f.name = bc_name

    # Identify periodic x = +/-Px/2 and y = +/-Py/2 face pairs
    xmin_f = [f for f in geo.faces if abs(f.center.x + 0.5 * px) < tol]
    xmax_f = [f for f in geo.faces if abs(f.center.x - 0.5 * px) < tol]
    ymin_f = [f for f in geo.faces if abs(f.center.y + 0.5 * py) < tol]
    ymax_f = [f for f in geo.faces if abs(f.center.y - 0.5 * py) < tol]

    for f1 in xmin_f:
        for f2 in xmax_f:
            if abs(f1.center.z - f2.center.z) < tol and abs(f1.center.y - f2.center.y) < tol:
                f1.Identify(f2, "per_x", occ.IdentificationType.PERIODIC)
    for f1 in ymin_f:
        for f2 in ymax_f:
            if abs(f1.center.z - f2.center.z) < tol and abs(f1.center.x - f2.center.x) < tol:
                f1.Identify(f2, "per_y", occ.IdentificationType.PERIODIC)

    mesh = ngs.Mesh(occ.OCCGeometry(geo).GenerateMesh(maxh=maxh_m))

    ground_is_pec = False
    if stack.has_ground_plane:
        zg_probe = stack.ground_conductor.surface_impedance(10.0)
        ground_is_pec = abs(zg_probe) < 1e-12

    return mesh, mat_map, plane_tags, ground_is_pec


def solve_fem_ngsolve(
    stack: MetasurfaceStack,
    freqs_ghz: np.ndarray | list[float],
    *,
    theta_deg: float = 0.0,
    phi_deg: float = 0.0,
    order: int = 2,
    maxh_m: float | None = None,
    air_height_m: float | None = None,
) -> SimulationResult:
    """Solve a 3D periodic metasurface using NGSolve volumetric H(curl) Finite Elements.

    Parameters
    ----------
    stack : MetasurfaceStack
        Complete unit-cell specification (dielectric layers, inclusions, patterned planes, ground).
    freqs_ghz : array-like of float
        Frequency sweep in GHz.
    theta_deg, phi_deg : float
        Incidence polar and azimuthal angles in degrees.
    order : int
        Nedelec H(curl) polynomial order (default 2 for rapid accuracy on coarse meshes).
    maxh_m : float | None
        Maximum 3D tetrahedral edge size in meters (default: max(Px, Py) / 6).
    air_height_m : float | None
        Top (and bottom, if ungrounded) free-space airbox height in meters (default: 0.7 * max(Px, Py)).
    """
    if not HAS_NGSOLVE:  # pragma: no cover
        raise ImportError(
            "NGSolve is required for 3D FEM cross-validation. "
            "Install with: pip install metasurface-sim[fem]"
        )

    t_start = time.perf_counter()
    freqs = np.asarray(freqs_ghz, dtype=np.float64)
    n_freqs = freqs.shape[0]
    if n_freqs == 0:
        raise ValueError("freqs_ghz must contain at least one frequency.")
    if not (0.0 <= theta_deg < 89.0):
        raise ValueError(f"theta_deg must be in [0, 89), got {theta_deg}.")

    px = stack.period_x_m
    py = stack.period_y_m
    p_max = max(px, py)
    area_cell = px * py

    air_h = air_height_m if air_height_m is not None else 0.7 * p_max
    maxh = maxh_m if maxh_m is not None else p_max / 6.0

    theta = math.radians(theta_deg)
    phi = math.radians(phi_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    cos_p = math.cos(phi)
    sin_p = math.sin(phi)
    is_normal = abs(theta_deg) < 1e-12

    # Build 3D periodic tetrahedral mesh once for all frequencies
    mesh, mat_map, plane_tags, ground_is_pec = _build_3d_periodic_mesh(
        stack, air_height_m=air_h, maxh_m=maxh
    )

    dirichlet_names: list[str] = []
    if stack.has_ground_plane and ground_is_pec:
        dirichlet_names.append("ground")
    for _, bc_name, is_pec in plane_tags:
        if is_pec:
            dirichlet_names.append(bc_name)
    dirichlet_str = "|".join(dirichlet_names)

    fes = ngs.Periodic(
        ngs.HCurl(mesh, order=order, complex=True, dirichlet=dirichlet_str)
    )
    u, v = fes.TnT()

    # Specular mode unit vectors in 3D
    u0_tm_cf = ngs.CF((cos_p, sin_p, 0.0))
    u0_te_cf = ngs.CF((-sin_p, cos_p, 0.0))

    r_xx = np.zeros(n_freqs, dtype=np.complex128)
    r_xy = np.zeros(n_freqs, dtype=np.complex128)
    r_yx = np.zeros(n_freqs, dtype=np.complex128)
    r_yy = np.zeros(n_freqs, dtype=np.complex128)
    t_xx = np.zeros(n_freqs, dtype=np.complex128)
    t_xy = np.zeros(n_freqs, dtype=np.complex128)
    t_yx = np.zeros(n_freqs, dtype=np.complex128)
    t_yy = np.zeros(n_freqs, dtype=np.complex128)

    for fi in range(n_freqs):
        f_ghz = float(freqs[fi])
        k0 = ghz_to_k0(f_ghz)
        kx0 = k0 * sin_t * cos_p
        ky0 = k0 * sin_t * sin_p
        kz0 = k0 * cos_t

        # Build diagonal permittivity tensor & scalar inverse permeability CFs per material region
        eps_dict: dict[str, Any] = {}
        inv_mu_dict: dict[str, complex] = {}
        for m_name, (l_idx, i_idx) in mat_map.items():
            if l_idx < 0:
                ex, ey, ez = 1.0 + 0.0j, 1.0 + 0.0j, 1.0 + 0.0j
                mu_r = 1.0 + 0.0j
            else:
                lay = stack.dielectric_layers[l_idx]
                mat = lay.material if i_idx is None else lay.inclusions[i_idx].material
                ex, ey, ez = mat.eps_tensor(f_ghz)
                mu_r = mat.mu_r(f_ghz)
            eps_dict[m_name] = ngs.CF(((ex, 0, 0), (0, ey, 0), (0, 0, ez)), dims=(3, 3))
            inv_mu_dict[m_name] = 1.0 / mu_r

        eps_cf = mesh.MaterialCF(eps_dict)
        inv_mu_cf = mesh.MaterialCF(inv_mu_dict)

        # Curl operator (standard for normal incidence; Bloch-shifted curl_k for oblique)
        if is_normal:
            curl_u = ngs.curl(u)
            curl_v = ngs.curl(v)
        else:
            kt_vec = ngs.CF((kx0, ky0, 0.0))
            curl_u = ngs.curl(u) - 1j * ngs.Cross(kt_vec, u)
            curl_v = ngs.curl(v) + 1j * ngs.Cross(kt_vec, v)

        a = ngs.BilinearForm(fes, symmetric=is_normal)
        a += (inv_mu_cf * curl_u * curl_v - (k0 * k0) * (eps_cf * u) * v) * ngs.dx

        # Top port Floquet modal admittance term (TM weight = k0/cos_t, TE weight = k0*cos_t)
        u_tm = u.Trace() * u0_tm_cf
        v_tm = v.Trace() * u0_tm_cf
        u_te = u.Trace() * u0_te_cf
        v_te = v.Trace() * u0_te_cf
        port_term = 1j * (k0 / cos_t) * (u_tm * v_tm) + 1j * (k0 * cos_t) * (u_te * v_te)
        a += port_term * ngs.ds("port_top")
        if not stack.has_ground_plane:
            a += port_term * ngs.ds("port_bot")

        # Finite-conductivity ground IBC (if grounded and non-PEC)
        if stack.has_ground_plane and not ground_is_pec:
            zg = stack.ground_conductor.surface_impedance(f_ghz)
            a += 1j * k0 * (ETA0 / zg) * (u.Trace() * v.Trace()) * ngs.ds("ground")

        # Finite-impedance PatternedPlane IBCs
        for p_idx, bc_name, is_pec in plane_tags:
            if not is_pec:
                plane = stack.planes[p_idx]
                zs = plane.conductor.surface_impedance(f_ghz, thickness_m=plane.thickness_m)
                a += 1j * k0 * (ETA0 / zs) * (u.Trace() * v.Trace()) * ngs.ds(bc_name)

        # Two RHS excitations on port_top:
        # Pol 0 (TM, |E_tot_inc| = 1 => E_tm_inc = cos_t => 2*j*(k0/cos_t)*cos_t = 2*j*k0)
        # Pol 1 (TE, |E_tot_inc| = 1 => E_te_inc = 1     => 2*j*(k0*cos_t)*1     = 2*j*k0*cos_t)
        f_tm = ngs.LinearForm(fes)
        f_tm += (2j * k0) * v_tm * ngs.ds("port_top")
        f_te = ngs.LinearForm(fes)
        f_te += (2j * k0 * cos_t) * v_te * ngs.ds("port_top")

        inv_type = "sparsecholesky" if is_normal else "umfpack"
        with ngs.TaskManager():
            a.Assemble()
            f_tm.Assemble()
            f_te.Assemble()
            a_inv = a.mat.Inverse(fes.FreeDofs(), inverse=inv_type)

            gfu_tm = ngs.GridFunction(fes)
            gfu_tm.vec.data = a_inv * f_tm.vec
            gfu_te = ngs.GridFunction(fes)
            gfu_te.vec.data = a_inv * f_te.vec

        # Extract specular Floquet mode (0,0) by averaging Bloch envelope u on port_top / port_bot
        # De-embed airbox phase exp(+2j * kz0 * air_h)
        deembed = np.exp(2j * kz0 * air_h)

        top_bnd = mesh.Boundaries("port_top")
        e_tm_0 = ngs.Integrate(gfu_tm * u0_tm_cf, mesh, definedon=top_bnd) / area_cell
        e_te_0 = ngs.Integrate(gfu_tm * u0_te_cf, mesh, definedon=top_bnd) / area_cell
        e_tm_1 = ngs.Integrate(gfu_te * u0_tm_cf, mesh, definedon=top_bnd) / area_cell
        e_te_1 = ngs.Integrate(gfu_te * u0_te_cf, mesh, definedon=top_bnd) / area_cell

        r_xx[fi] = ((e_tm_0 - cos_t) / cos_t) * deembed
        r_yx[fi] = e_te_0 * deembed
        r_xy[fi] = (e_tm_1 / cos_t) * deembed
        r_yy[fi] = (e_te_1 - 1.0) * deembed

        if not stack.has_ground_plane:
            bot_bnd = mesh.Boundaries("port_bot")
            et_tm_0 = ngs.Integrate(gfu_tm * u0_tm_cf, mesh, definedon=bot_bnd) / area_cell
            et_te_0 = ngs.Integrate(gfu_tm * u0_te_cf, mesh, definedon=bot_bnd) / area_cell
            et_tm_1 = ngs.Integrate(gfu_te * u0_tm_cf, mesh, definedon=bot_bnd) / area_cell
            et_te_1 = ngs.Integrate(gfu_te * u0_te_cf, mesh, definedon=bot_bnd) / area_cell

            t_xx[fi] = (et_tm_0 / cos_t) * deembed
            t_yx[fi] = et_te_0 * deembed
            t_xy[fi] = (et_tm_1 / cos_t) * deembed
            t_yy[fi] = et_te_1 * deembed

    # Derived observables
    zeros_f = np.zeros(n_freqs, dtype=np.float64)
    abs_rxx2 = np.abs(r_xx) ** 2
    abs_rxy2 = np.abs(r_xy) ** 2
    abs_ryx2 = np.abs(r_yx) ** 2
    abs_ryy2 = np.abs(r_yy) ** 2
    abs_txx2 = np.abs(t_xx) ** 2
    abs_txy2 = np.abs(t_xy) ** 2
    abs_tyx2 = np.abs(t_yx) ** 2
    abs_tyy2 = np.abs(t_yy) ** 2

    a_co_x = 1.0 - abs_rxx2 - abs_txx2
    a_co_y = 1.0 - abs_ryy2 - abs_tyy2
    a_true_x = 1.0 - abs_rxx2 - abs_ryx2 - abs_txx2 - abs_tyx2
    a_true_y = 1.0 - abs_ryy2 - abs_rxy2 - abs_tyy2 - abs_txy2

    pcr_x = np.where(abs_rxx2 + abs_ryx2 > 1e-24, abs_ryx2 / np.maximum(abs_rxx2 + abs_ryx2, 1e-24), 0.0)
    pcr_y = np.where(abs_ryy2 + abs_rxy2 > 1e-24, abs_rxy2 / np.maximum(abs_ryy2 + abs_rxy2, 1e-24), 0.0)
    pcr_t_x = np.where(abs_txx2 + abs_tyx2 > 1e-24, abs_tyx2 / np.maximum(abs_txx2 + abs_tyx2, 1e-24), 0.0)
    pcr_t_y = np.where(abs_tyy2 + abs_txy2 > 1e-24, abs_txy2 / np.maximum(abs_tyy2 + abs_txy2, 1e-24), 0.0)

    t_rr = 0.5 * ((t_xx + t_yy) + 1j * (t_xy - t_yx))
    t_rl = 0.5 * ((t_xx - t_yy) - 1j * (t_xy + t_yx))
    t_lr = 0.5 * ((t_xx - t_yy) + 1j * (t_xy + t_yx))
    t_ll = 0.5 * ((t_xx + t_yy) - 1j * (t_xy - t_yx))

    r_rr = 0.5 * ((r_xx - r_yy) + 1j * (r_xy + r_yx))
    r_rl = 0.5 * ((r_xx + r_yy) - 1j * (r_xy - r_yx))
    r_lr = 0.5 * ((r_xx + r_yy) + 1j * (r_xy - r_yx))
    r_ll = 0.5 * ((r_xx - r_yy) - 1j * (r_xy + r_yx))

    ar_ref_x_db = _axial_ratio_db(r_xx, r_yx)
    ar_ref_y_db = _axial_ratio_db(r_xy, r_yy)
    at_lin_x = abs_tyx2 - abs_txy2
    at_circ = np.abs(t_rl) ** 2 - np.abs(t_lr) ** 2

    r_uu = 0.5 * (r_xx + r_yy + r_xy + r_yx)
    r_vv = 0.5 * (r_xx + r_yy - r_xy - r_yx)
    phase_diff_uv_deg = np.degrees(np.angle(r_uu / np.where(np.abs(r_vv) > 1e-24, r_vv, 1e-24)))

    max_passivity_violation = float(max(0.0, float(np.max(-a_true_x)), float(np.max(-a_true_y))))
    max_reciprocity_error = float(
        max(float(np.max(np.abs(r_xy - r_yx))), float(np.max(np.abs(t_xy - t_yx))))
    )

    return SimulationResult(
        stack_name=stack.name,
        freqs_ghz=freqs,
        theta_deg=theta_deg,
        phi_deg=phi_deg,
        r_xx=r_xx,
        r_xy=r_xy,
        r_yx=r_yx,
        r_yy=r_yy,
        t_xx=t_xx,
        t_xy=t_xy,
        t_yx=t_yx,
        t_yy=t_yy,
        p_grating_ref_x=zeros_f.copy(),
        p_grating_ref_y=zeros_f.copy(),
        p_grating_trans_x=zeros_f.copy(),
        p_grating_trans_y=zeros_f.copy(),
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
        num_edges=int(fes.ndof),
        num_triangles=int(mesh.ne),
        num_modes=1,
        elapsed_s=time.perf_counter() - t_start,
    )
