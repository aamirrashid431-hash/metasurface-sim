"""Gold-standard analytical and published metasurface benchmark presets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from metasurface_sim.constants import C0, ETA0
from metasurface_sim.geometry.cad import (
    DielectricInclusion,
    DielectricLayerSpec,
    LumpedPortSpec,
    MetasurfaceStack,
    PatternedPlane,
    difference,
    l_shape,
    mm,
    rect,
    ring,
    split_ring,
    square_ring,
    um,
    union,
)
from metasurface_sim.materials import (
    PEC,
    AnisotropicDielectric,
    ConstantDielectric,
    GrapheneKubo,
    LossyMetal,
    LumpedLoad,
    ResistiveSheet,
)


@dataclass
class PresetInfo:
    name: str
    title: str
    default_f_min_ghz: float
    default_f_max_ghz: float
    default_n_freqs: int
    builder: Callable[[], MetasurfaceStack]


def bare_pec() -> MetasurfaceStack:
    return MetasurfaceStack(
        name="bare_pec",
        period_x_m=mm(10.0),
        period_y_m=mm(10.0),
        dielectric_layers=[],
        planes=[],
        has_ground_plane=True,
        ground_conductor=PEC(),
        description="Bare PEC mirror (exact analytical |R|=1, A=0).",
    )


def fresnel_slab() -> MetasurfaceStack:
    return MetasurfaceStack(
        name="fresnel_slab",
        period_x_m=mm(10.0),
        period_y_m=mm(10.0),
        dielectric_layers=[
            DielectricLayerSpec(
                material=ConstantDielectric(name="Lossless er=4.0", er=4.0, tan_d=0.0),
                thickness_m=mm(3.0),
            )
        ],
        planes=[],
        has_ground_plane=False,
        description="Ungrounded lossless dielectric slab (exact Airy-Fresnel R and T benchmark).",
    )


def salisbury_screen(f0_ghz: float = 10.0) -> MetasurfaceStack:
    lam0 = C0 / (f0_ghz * 1e9)
    p = mm(6.0)
    full_sheet = rect(0.0, 0.0, p, p)
    return MetasurfaceStack(
        name="salisbury_screen",
        period_x_m=p,
        period_y_m=p,
        dielectric_layers=[
            DielectricLayerSpec(
                material=ConstantDielectric(name="Air", er=1.0, tan_d=0.0),
                thickness_m=0.25 * lam0,
            )
        ],
        planes=[
            PatternedPlane(
                geometry=full_sheet,
                conductor=ResistiveSheet(name="Salisbury 376.73 Ohm/sq", r_sheet_ohm_sq=ETA0),
                label="resistive_sheet",
            )
        ],
        has_ground_plane=True,
        ground_conductor=PEC(),
        description="Salisbury screen: Zs=eta0 sheet lambda/4 above PEC (exact A=1.0 at f0).",
    )


def free_resistive_sheet(r_sheet_ohm_sq: float = 0.5 * ETA0) -> MetasurfaceStack:
    p = mm(6.0)
    full_sheet = rect(0.0, 0.0, p, p)
    return MetasurfaceStack(
        name="free_resistive_sheet",
        period_x_m=p,
        period_y_m=p,
        dielectric_layers=[],
        planes=[
            PatternedPlane(
                geometry=full_sheet,
                conductor=ResistiveSheet(name="Half-eta0 sheet", r_sheet_ohm_sq=r_sheet_ohm_sq),
                label="free_sheet",
            )
        ],
        has_ground_plane=False,
        description="Free-standing resistive sheet Zs=eta0/2 (exact analytical R=-0.5, T=0.5, A=0.50).",
    )


def symmetric_patch() -> MetasurfaceStack:
    return MetasurfaceStack(
        name="symmetric_patch",
        period_x_m=mm(10.0),
        period_y_m=mm(10.0),
        dielectric_layers=[
            DielectricLayerSpec(
                material=ConstantDielectric(name="FR-4", er=4.3, tan_d=0.025),
                thickness_m=mm(1.6),
            )
        ],
        planes=[
            PatternedPlane(
                geometry=rect(0.0, 0.0, mm(6.8), mm(6.8)),
                conductor=LossyMetal(name="Copper", conductivity_s_m=5.8e7),
                thickness_m=um(35.0),
                label="square_patch",
            )
        ],
        has_ground_plane=True,
        ground_conductor=LossyMetal(name="Copper", conductivity_s_m=5.8e7),
        description="C4-symmetric square copper patch absorber on 1.6 mm FR-4 (zero cross-pol).",
    )


def circular_ring() -> MetasurfaceStack:
    return MetasurfaceStack(
        name="circular_ring",
        period_x_m=mm(10.0),
        period_y_m=mm(10.0),
        dielectric_layers=[
            DielectricLayerSpec(
                material=ConstantDielectric(name="FR-4", er=4.3, tan_d=0.025),
                thickness_m=mm(1.6),
            )
        ],
        planes=[
            PatternedPlane(
                geometry=ring(0.0, 0.0, r_outer=mm(3.8), r_inner=mm(2.6), n_seg=32),
                conductor=LossyMetal(name="Copper", conductivity_s_m=5.8e7),
                thickness_m=um(35.0),
                label="circular_ring",
            )
        ],
        has_ground_plane=True,
        ground_conductor=LossyMetal(name="Copper", conductivity_s_m=5.8e7),
        description="Conformal C4 circular ring on FR-4 (zero staircasing, zero cross-pol).",
    )


def diagonal_cutwire(lossless: bool = True) -> MetasurfaceStack:
    sub = (
        ConstantDielectric(name="Lossless Rogers", er=2.65, tan_d=0.0)
        if lossless
        else ConstantDielectric(name="F4B", er=2.65, tan_d=0.002)
    )
    cond = PEC() if lossless else LossyMetal(name="Copper", conductivity_s_m=5.8e7)
    return MetasurfaceStack(
        name="diagonal_cutwire",
        period_x_m=mm(10.0),
        period_y_m=mm(10.0),
        dielectric_layers=[DielectricLayerSpec(material=sub, thickness_m=mm(3.0))],
        planes=[
            PatternedPlane(
                geometry=rect(0.0, 0.0, mm(8.4), mm(1.6), angle_deg=45.0),
                conductor=cond,
                label="diag_cutwire",
            )
        ],
        has_ground_plane=True,
        ground_conductor=cond,
        description="45-deg rotated cut-wire linear polarization converter (lossless PCR>0.8, A_true=0).",
    )


def resistor_loaded_absorber(r_ohm: float = 150.0) -> MetasurfaceStack:
    """Square loop loaded with 4 symmetric lumped SMD resistors at the midpoints of each arm."""
    w_out = mm(7.2)
    w_in = mm(5.6)
    arm_mid = 0.25 * (w_out + w_in)
    half_arm = 0.25 * (w_out - w_in) + mm(0.05)
    load = LumpedLoad(name=f"SMD_{r_ohm:.0f}Ohm", topology="series", r_ohm=r_ohm, l_nh=0.0, c_pf=None)

    ports = [
        LumpedPortSpec(p1=(0.0, arm_mid - half_arm), p2=(0.0, arm_mid + half_arm), load=load, label="R_top"),
        LumpedPortSpec(p1=(0.0, -arm_mid - half_arm), p2=(0.0, -arm_mid + half_arm), load=load, label="R_bot"),
        LumpedPortSpec(p1=(arm_mid - half_arm, 0.0), p2=(arm_mid + half_arm, 0.0), load=load, label="R_right"),
        LumpedPortSpec(p1=(-arm_mid - half_arm, 0.0), p2=(-arm_mid + half_arm, 0.0), load=load, label="R_left"),
    ]
    return MetasurfaceStack(
        name="resistor_loaded_absorber",
        period_x_m=mm(10.0),
        period_y_m=mm(10.0),
        dielectric_layers=[
            DielectricLayerSpec(
                material=ConstantDielectric(name="Lossless Foam", er=1.05, tan_d=0.0),
                thickness_m=mm(3.5),
            )
        ],
        planes=[
            PatternedPlane(
                geometry=square_ring(0.0, 0.0, w_outer=w_out, w_inner=w_in),
                conductor=PEC(),
                lumped_ports=ports,
                label="loaded_loop",
            )
        ],
        has_ground_plane=True,
        ground_conductor=PEC(),
        description="PEC square loop on lossless foam loaded with 4 delta-gap SMD resistors.",
    )


def graphene_thz_absorber(mu_c_ev: float = 0.5, tau_ps: float = 0.5) -> MetasurfaceStack:
    """Tunable monolayer graphene square-patch THz absorber on polyimide spacer."""
    return MetasurfaceStack(
        name="graphene_thz_absorber",
        period_x_m=um(40.0),
        period_y_m=um(40.0),
        dielectric_layers=[
            DielectricLayerSpec(
                material=ConstantDielectric(name="Polyimide", er=3.5, tan_d=0.005),
                thickness_m=um(22.0),
            )
        ],
        planes=[
            PatternedPlane(
                geometry=rect(0.0, 0.0, um(26.0), um(26.0)),
                conductor=GrapheneKubo(mu_c_ev=mu_c_ev, tau_ps=tau_ps, temperature_k=300.0),
                thickness_m=1e-9,
                label="graphene_patch",
            )
        ],
        has_ground_plane=True,
        ground_conductor=LossyMetal(name="Gold", conductivity_s_m=4.56e7),
        description=f"Tunable THz graphene patch absorber (mu_c={mu_c_ev} eV, tau={tau_ps} ps).",
    )


def dual_layer_stack() -> MetasurfaceStack:
    """Two-plane stacked metasurface (buried cross + top square loop) demonstrating multilayer Green's coupling."""
    return MetasurfaceStack(
        name="dual_layer_stack",
        period_x_m=mm(10.0),
        period_y_m=mm(10.0),
        dielectric_layers=[
            DielectricLayerSpec(
                material=ConstantDielectric(name="FR-4 bottom", er=4.3, tan_d=0.02),
                thickness_m=mm(1.2),
            ),
            DielectricLayerSpec(
                material=ConstantDielectric(name="FR-4 top", er=4.3, tan_d=0.02),
                thickness_m=mm(0.8),
            ),
        ],
        planes=[
            PatternedPlane(
                geometry=rect(0.0, 0.0, mm(6.0), mm(6.0)),
                conductor=LossyMetal(name="Copper", conductivity_s_m=5.8e7),
                interface_idx=1,
                label="buried_patch",
            ),
            PatternedPlane(
                geometry=square_ring(0.0, 0.0, w_outer=mm(8.0), w_inner=mm(6.4)),
                conductor=LossyMetal(name="Copper", conductivity_s_m=5.8e7),
                interface_idx=2,
                label="top_ring",
            ),
        ],
        has_ground_plane=True,
        ground_conductor=LossyMetal(name="Copper", conductivity_s_m=5.8e7),
        description="Dual-layer stacked copper metasurface (buried patch + top loop on 2-layer FR-4).",
    )


def zhou_2019_wrcm() -> MetasurfaceStack:
    """Zhou et al. (2019) / Rashid et al. Comment benchmark: diagonal-mirror asymmetric split-ring."""
    # Asymmetric split-ring with gap rotated to 45 deg (breaks x/y mirror planes, keeps diagonal symmetry)
    geom = split_ring(
        0.0,
        0.0,
        w_outer=mm(7.6),
        w_inner=mm(5.6),
        gap_width=mm(1.4),
        gap_side="top",
        angle_deg=45.0,
    )
    return MetasurfaceStack(
        name="zhou_2019_wrcm",
        period_x_m=mm(10.0),
        period_y_m=mm(10.0),
        dielectric_layers=[
            DielectricLayerSpec(
                material=ConstantDielectric(name="FR-4", er=4.3, tan_d=0.025),
                thickness_m=mm(2.0),
            )
        ],
        planes=[
            PatternedPlane(
                geometry=geom,
                conductor=LossyMetal(name="Copper", conductivity_s_m=5.8e7),
                thickness_m=um(35.0),
                label="asymmetric_srr",
            )
        ],
        has_ground_plane=True,
        ground_conductor=LossyMetal(name="Copper", conductivity_s_m=5.8e7),
        description="Diagonal-mirror split-ring polarization converter (A_co >> A_true discrepancy benchmark).",
        doi="10.1016/j.aeue.2019.152950",
    )


def lu_2018_symmetry() -> MetasurfaceStack:
    """Lu et al. (2018) / Rashid et al. Comment benchmark: asymmetric L-shaped resonator on FR-4."""
    arm = l_shape(
        corner_x=mm(-3.2),
        corner_y=mm(-3.2),
        len_x=mm(6.4),
        len_y=mm(6.4),
        width=mm(1.5),
        dir_x=1,
        dir_y=1,
    )
    return MetasurfaceStack(
        name="lu_2018_symmetry",
        period_x_m=mm(10.0),
        period_y_m=mm(10.0),
        dielectric_layers=[
            DielectricLayerSpec(
                material=ConstantDielectric(name="FR-4", er=4.3, tan_d=0.025),
                thickness_m=mm(2.4),
            )
        ],
        planes=[
            PatternedPlane(
                geometry=arm,
                conductor=LossyMetal(name="Copper", conductivity_s_m=5.8e7),
                thickness_m=um(35.0),
                label="l_resonator",
            )
        ],
        has_ground_plane=True,
        ground_conductor=LossyMetal(name="Copper", conductivity_s_m=5.8e7),
        description="Asymmetric L-shaped resonator on FR-4 (strong cross-polarization conversion benchmark).",
        doi="10.1063/1.5030715",
    )


def all_dielectric_grating() -> MetasurfaceStack:
    """Ungrounded 2D silicon all-dielectric Mie-resonator/pillar array (RCWA & 3D FEM benchmark)."""
    return MetasurfaceStack(
        name="all_dielectric_grating",
        period_x_m=mm(10.0),
        period_y_m=mm(10.0),
        dielectric_layers=[
            DielectricLayerSpec(
                material=ConstantDielectric(name="Air", er=1.0, tan_d=0.0),
                thickness_m=mm(3.5),
                inclusions=[
                    DielectricInclusion(
                        geometry=rect(0.0, 0.0, mm(5.0), mm(5.0)),
                        material=ConstantDielectric(name="Silicon", er=11.7, tan_d=0.0),
                        label="si_pillar",
                    )
                ],
            )
        ],
        planes=[],
        has_ground_plane=False,
        description="Ungrounded 2D lossless silicon square pillar array (all-dielectric Mie benchmark).",
    )


def anisotropic_slab() -> MetasurfaceStack:
    """Biaxial diagonal-anisotropic dielectric slab (er_x=2.5, er_y=6.0, er_z=4.0) benchmark."""
    return MetasurfaceStack(
        name="anisotropic_slab",
        period_x_m=mm(10.0),
        period_y_m=mm(10.0),
        dielectric_layers=[
            DielectricLayerSpec(
                material=AnisotropicDielectric(
                    name="BiaxialCrystal",
                    er_x=2.5,
                    er_y=6.0,
                    er_z=4.0,
                    tan_d_x=0.0,
                    tan_d_y=0.0,
                    tan_d_z=0.0,
                ),
                thickness_m=mm(3.0),
            )
        ],
        planes=[],
        has_ground_plane=False,
        description="Ungrounded biaxial anisotropic dielectric slab (birefringent R_xx != R_yy benchmark).",
    )


# =============================================================================
# Verified Published Metasurface Portfolio Benchmarks (Dr. Aamir Rashid, 2019–2026)
# =============================================================================


def rashid_2026_plosone_sixband(er: float = 4.3, tan_d: float = 0.02) -> MetasurfaceStack:
    """Abutarboush, Zarin, Rashid, Awais & Tahir, PLOS ONE 2026 (10.1371/journal.pone.0353606).

    Single-layer C4-symmetric concentric double-ring + 4-stub six-band absorber (p = 30 mm, 2.4 mm FR-4).
    Note: Wood's anomaly / grating-lobe onset occurs at f_g = c/p = 10.0 GHz at normal incidence.
    """
    from shapely.geometry import box

    p = mm(30.0)
    r1_in, r2_in, w, k, s = mm(5.0), mm(10.0), mm(2.0), mm(4.0), mm(1.6)
    inner_ring = ring(0.0, 0.0, r_outer=r1_in + w, r_inner=r1_in, n_seg=48)
    outer_ring = ring(0.0, 0.0, r_outer=r2_in + w, r_inner=r2_in, n_seg=64)
    r_out = r2_in + w
    stubs = [
        box(-0.5 * k, r_out - mm(0.5), 0.5 * k, r_out + s),
        box(-0.5 * k, -(r_out + s), 0.5 * k, -(r_out - mm(0.5))),
        box(r_out - mm(0.5), -0.5 * k, r_out + s, 0.5 * k),
        box(-(r_out + s), -0.5 * k, -(r_out - mm(0.5)), 0.5 * k),
    ]
    cu = LossyMetal(name="Copper", conductivity_s_m=5.8e7)
    return MetasurfaceStack(
        name="rashid_2026_plosone_sixband",
        period_x_m=p,
        period_y_m=p,
        dielectric_layers=[
            DielectricLayerSpec(
                material=ConstantDielectric(name="FR-4", er=er, tan_d=tan_d),
                thickness_m=mm(2.4),
            )
        ],
        planes=[PatternedPlane(geometry=union(inner_ring, outer_ring, *stubs), conductor=cu, thickness_m=um(35.0), label="sixband_rings")],
        has_ground_plane=True,
        ground_conductor=cu,
        ground_thickness_m=um(35.0),
        description="Abutarboush, Rashid et al. (PLOS ONE 2026) C4 six-band absorber (p=30 mm, f_g=10 GHz).",
        doi="10.1371/journal.pone.0353606",
    )


def rashid_2024_symmetry_lu2018(tan_d: float = 0.0) -> MetasurfaceStack:
    """Ullah & Rashid, Symmetry 2024 (10.3390/sym16040445) — Comment on Lu et al. (Symmetry 2018).

    Exact THz asymmetric double-split ring resonator (P=40 um, t1=7 um FR-4, 36 nm metal, 4.0–5.2 THz).
    """
    p = um(40.0)
    L, w1, w2, g, dx = um(36.0), um(2.0), um(4.0), um(2.0), um(11.0)
    base = union(square_ring(0.0, 0.0, w_outer=L, w_inner=L - 2.0 * w1), rect(0.0, 0.0, w2, L))
    cut_r = rect(0.5 * L - 0.5 * w1, dx, w1 * 2.5, g)
    cut_l = rect(-(0.5 * L - 0.5 * w1), -dx, w1 * 2.5, g)
    metal = LossyMetal(name="Gold_4.58e7", conductivity_s_m=4.58e7)
    return MetasurfaceStack(
        name="rashid_2024_symmetry_lu2018",
        period_x_m=p,
        period_y_m=p,
        dielectric_layers=[
            DielectricLayerSpec(
                material=ConstantDielectric(name="FR-4_THz", er=4.3, tan_d=tan_d),
                thickness_m=um(7.0),
            )
        ],
        planes=[PatternedPlane(geometry=difference(base, cut_r, cut_l), conductor=metal, thickness_m=um(0.036), label="thz_dsrr")],
        has_ground_plane=True,
        ground_conductor=metal,
        ground_thickness_m=um(0.036),
        description="Ullah & Rashid (Symmetry 2024) exact THz Lu-2018 DSRR Comment benchmark (4.48 & 4.76 THz).",
        doi="10.3390/sym16040445",
    )


def rashid_2023_plosone_triple_arrow() -> MetasurfaceStack:
    """Rashid, Murtaza, Zaidi, Zaki & Tahir, PLOS ONE 2023 (10.1371/journal.pone.0280469).

    Single-layer wideband triple-arrow reflective cross-polarization converter (8–18.5 GHz, p=5 mm).
    """
    import math
    from shapely import affinity
    from shapely.geometry import Polygon

    def _arrow(a_len: float, b_w: float, c_arm: float):
        tip_xy = 0.5 * a_len / math.sqrt(2.0) + 0.5 * c_arm
        head_tl = Polygon([(-tip_xy, tip_xy), (-tip_xy + c_arm, tip_xy), (-tip_xy, tip_xy - c_arm)])
        head_br = Polygon([(tip_xy, -tip_xy), (tip_xy - c_arm, -tip_xy), (tip_xy, -tip_xy + c_arm)])
        shaft = rect(0.0, 0.0, a_len + 0.2 * c_arm, b_w, angle_deg=-45.0)
        return union(head_tl, head_br, shaft)

    p, a, b, c = mm(5.0), mm(3.9), mm(0.4), mm(1.242)
    alpha, beta = 0.515, mm(1.5)
    main_a = _arrow(a, b, c)
    side_a = _arrow(a * alpha, b * alpha, c * alpha)
    dxy = beta / math.sqrt(2.0)
    geom = union(main_a, affinity.translate(side_a, xoff=dxy, yoff=dxy), affinity.translate(side_a, xoff=-dxy, yoff=-dxy))
    cu = LossyMetal(name="Copper", conductivity_s_m=5.8e7)
    return MetasurfaceStack(
        name="rashid_2023_plosone_triple_arrow",
        period_x_m=p,
        period_y_m=p,
        dielectric_layers=[
            DielectricLayerSpec(
                material=ConstantDielectric(name="FR-4", er=4.4, tan_d=0.025),
                thickness_m=mm(2.4),
            )
        ],
        planes=[PatternedPlane(geometry=geom, conductor=cu, thickness_m=um(35.0), label="triple_arrow")],
        has_ground_plane=True,
        ground_conductor=cu,
        description="Rashid et al. (PLOS ONE 2023) wideband triple-arrow linear cross-pol converter (8–18.5 GHz).",
        doi="10.1371/journal.pone.0280469",
    )


def rashid_2022_scirep_antiref_supercell(r_out_mm: float = 4.05) -> MetasurfaceStack:
    """Amin, Fida, Rashid, Siddiqui & Tahir, Nature Scientific Reports 2022 (10.1038/s41598-022-24691-8).

    Anti-reflecting 2x2 mirror-symmetric chiral split-ring supercell Ku-band absorber (2p = 22 mm, 1.6 mm FR-4).
    """
    import math

    p = mm(11.0)
    half = 0.5 * p
    r_out = mm(r_out_mm)
    R1, R2, G, C = mm(0.96), mm(0.40), mm(1.00), mm(2.05)

    def _cell(cx: float, cy: float, angs: tuple[float, float]):
        r_outer_in = r_out - R1
        r_inner_out = r_outer_in - G
        r_inner_in = r_inner_out - R2
        outer = ring(cx, cy, r_outer=r_out, r_inner=r_outer_in, n_seg=48)
        inner = ring(cx, cy, r_outer=r_inner_out, r_inner=r_inner_in, n_seg=36)
        r_mid = 0.5 * (r_out + r_outer_in)
        cuts = [
            rect(cx + r_mid * math.cos(math.radians(a)), cy + r_mid * math.sin(math.radians(a)), R1 * 2.5, C, angle_deg=a)
            for a in angs
        ]
        return union(difference(outer, *cuts), inner)

    geom = union(
        _cell(-half, +half, (90.0, 180.0)),
        _cell(+half, +half, (90.0, 0.0)),
        _cell(-half, -half, (270.0, 180.0)),
        _cell(+half, -half, (270.0, 0.0)),
    )
    cu = LossyMetal(name="Copper", conductivity_s_m=5.8e7)
    return MetasurfaceStack(
        name="rashid_2022_scirep_antiref_supercell",
        period_x_m=2.0 * p,
        period_y_m=2.0 * p,
        dielectric_layers=[
            DielectricLayerSpec(
                material=ConstantDielectric(name="FR-4", er=4.4, tan_d=0.02),
                thickness_m=mm(1.6),
            )
        ],
        planes=[PatternedPlane(geometry=geom, conductor=cu, thickness_m=um(35.0), label="supercell_4srr")],
        has_ground_plane=True,
        ground_conductor=cu,
        description="Amin, Rashid et al. (Sci. Rep. 2022) Ku-band 2x2 anti-reflecting chiral supercell absorber.",
        doi="10.1038/s41598-022-24691-8",
    )


def rashid_2021_wrcm_zhou2019() -> MetasurfaceStack:
    """Zafar, Masud, Rashid, Murtaza & Ullah, WRCM 2021 (10.1080/17455030.2020.1869350).

    Exact Zhou et al. double differently-sized L-shaped copper resonator Comment benchmark (p=8 mm, 11–23 GHz).
    """
    p, L, w, sf = mm(8.0), mm(3.7), mm(0.7), 0.85
    g1, g3 = mm(0.35), mm(0.24)
    l_bl = l_shape(-0.5 * p + g1, -0.5 * p + g1, L, L, w, dir_x=1, dir_y=1)
    l_ur = l_shape(0.5 * p - g3 - L * sf, 0.5 * p - g3 - L * sf, L * sf, L * sf, w * sf, dir_x=1, dir_y=1)
    cu = LossyMetal(name="Copper", conductivity_s_m=5.8e7)
    return MetasurfaceStack(
        name="rashid_2021_wrcm_zhou2019",
        period_x_m=p,
        period_y_m=p,
        dielectric_layers=[
            DielectricLayerSpec(
                material=ConstantDielectric(name="FR-4", er=4.2, tan_d=0.02),
                thickness_m=mm(2.0),
            )
        ],
        planes=[PatternedPlane(geometry=union(l_bl, l_ur), conductor=cu, thickness_m=um(18.0), label="double_L")],
        has_ground_plane=True,
        ground_conductor=cu,
        ground_thickness_m=um(18.0),
        description="Zafar, Rashid et al. (WRCM 2021) exact Zhou-2019 double-L Comment benchmark (11–23 GHz).",
        doi="10.1080/17455030.2020.1869350",
    )


def rashid_2021_motl_chiral_vslot() -> MetasurfaceStack:
    """Ullah & Rashid, MOTL 2021 (10.1002/mop.32564).

    Bi-layer ungrounded 90-deg twisted V-slot chiral metasurface for broadband asymmetric transmission (8.48–10.16 GHz).
    Ideal benchmark for `solve_aperture_mfie` and synchronized periodic-wall `solve_rwg_mom`.
    """
    import math
    from shapely import affinity
    from shapely.geometry import Polygon, box

    p, w = mm(7.0), mm(0.4)
    cell = box(-0.5 * p, -0.5 * p, 0.5 * p, 0.5 * p)
    v_off = w * math.sqrt(2.0) / 2.0
    v_slot = Polygon([
        (-0.5 * p - mm(0.5), 0.5 * p + mm(0.5) + v_off),
        (0.0, v_off),
        (0.5 * p + mm(0.5), 0.5 * p + mm(0.5) + v_off),
        (0.5 * p + mm(0.5), 0.5 * p + mm(0.5) - v_off),
        (0.0, -v_off),
        (-0.5 * p - mm(0.5), 0.5 * p + mm(0.5) - v_off),
    ])
    top_metal = cell.difference(v_slot)
    bot_metal = affinity.rotate(top_metal, -90.0, origin=(0.0, 0.0))
    cu = LossyMetal(name="Copper", conductivity_s_m=5.8e7)
    return MetasurfaceStack(
        name="rashid_2021_motl_chiral_vslot",
        period_x_m=p,
        period_y_m=p,
        dielectric_layers=[
            DielectricLayerSpec(
                material=ConstantDielectric(name="Rogers_RT5870", er=2.33, tan_d=0.0005),
                thickness_m=mm(0.79),
            )
        ],
        planes=[
            PatternedPlane(geometry=bot_metal, conductor=cu, thickness_m=um(35.0), interface_idx=0, label="bot_vslot"),
            PatternedPlane(geometry=top_metal, conductor=cu, thickness_m=um(35.0), interface_idx=1, label="top_vslot"),
        ],
        has_ground_plane=False,
        description="Ullah & Rashid (MOTL 2021) bi-layer twisted V-slot chiral AT metasurface (8.48–10.16 GHz).",
        doi="10.1002/mop.32564",
    )


def rashid_2020_motl_coupled_d() -> MetasurfaceStack:
    """Murtaza, Rashid & Tahir, MOTL 2020 (10.1002/mop.32748).

    Coupled cut D-shaped SRR dual-mode HWP (cross-pol) and QWP (circular-pol) metasurface (5–20 GHz).
    """
    from shapely import affinity
    from metasurface_sim.geometry.cad import circle

    p = mm(9.0)
    r1, r2, w1, w2, w3 = mm(4.0), mm(1.45), mm(2.36), mm(0.70), mm(2.00)
    outer_ring = ring(0.0, 0.0, r_outer=r1, r_inner=r1 - r2, n_seg=64)
    bars = circle(0.0, 0.0, r1, n_seg=64).intersection(rect(0.0, 0.0, 2.0 * r1, w1))
    geom_0 = difference(union(outer_ring, bars), rect(0.0, 0.0, 2.2 * r1, w2), rect(0.0, 0.0, w3, w1 + mm(0.02)))
    geom = affinity.rotate(geom_0, 45.0, origin=(0.0, 0.0))
    cu = LossyMetal(name="Copper", conductivity_s_m=5.8e7)
    return MetasurfaceStack(
        name="rashid_2020_motl_coupled_d",
        period_x_m=p,
        period_y_m=p,
        dielectric_layers=[
            DielectricLayerSpec(
                material=ConstantDielectric(name="FR-4", er=4.4, tan_d=0.02),
                thickness_m=mm(2.0),
            )
        ],
        planes=[PatternedPlane(geometry=geom, conductor=cu, thickness_m=um(35.0), label="coupled_d")],
        has_ground_plane=True,
        ground_conductor=cu,
        description="Murtaza, Rashid & Tahir (MOTL 2020) coupled-D dual-mode HWP/QWP polarizer (5–20 GHz).",
        doi="10.1002/mop.32748",
    )


def rashid_2021_icmac_lumped_absorber(r_ohm: float = 100.0) -> MetasurfaceStack:
    """Sitara, Rashid & Tahir, IEEE ICMAC 2021 (10.1109/ICMAC54080.2021.9678249).

    Multi-band square-and-circular loop absorber loaded with 2 delta-gap lumped resistors (p=10 mm, 2–30 GHz).
    """
    from shapely.geometry import box

    p, a, w, w_frame, w2 = mm(10.0), mm(9.0), mm(0.6), mm(0.25), mm(0.9)
    r_diam, l2, l3 = mm(6.0), mm(1.05), mm(2.15)
    outer_sq = square_ring(0.0, 0.0, w_outer=a, w_inner=a - 2.0 * w_frame)
    circ_ring = ring(0.0, 0.0, r_outer=0.5 * r_diam + 0.5 * w, r_inner=0.5 * r_diam - 0.5 * w, n_seg=48)
    y_top, y_bot = 0.5 * a - w_frame, -(0.5 * a - w_frame)
    fingers = []
    for sx in (-1.0, 1.0):
        fingers.append(box(sx * mm(3.2) - 0.5 * w, y_top - l3, sx * mm(3.2) + 0.5 * w, y_top + mm(0.05)))
        fingers.append(box(sx * mm(3.2) - 0.5 * w, y_bot - mm(0.05), sx * mm(3.2) + 0.5 * w, y_bot + l3))
        fingers.append(box(sx * mm(2.15) - 0.5 * w, y_top - l2, sx * mm(2.15) + 0.5 * w, y_top + mm(0.05)))
        fingers.append(box(sx * mm(2.15) - 0.5 * w, y_bot - mm(0.05), sx * mm(2.15) + 0.5 * w, y_bot + l2))
    stub_top = box(-0.5 * w2, mm(3.55), 0.5 * w2, y_top + mm(0.05))
    stub_bot = box(-0.5 * w2, y_bot - mm(0.05), 0.5 * w2, -mm(3.55))
    center_bar = box(-0.5 * w2, -mm(2.45), 0.5 * w2, mm(2.45))
    load = LumpedLoad(name=f"R_{r_ohm:.0f}Ohm", topology="series", r_ohm=r_ohm)
    ports = [
        LumpedPortSpec(p1=(-0.5 * w2 - mm(0.05), mm(0.9)), p2=(0.5 * w2 + mm(0.05), mm(0.9)), load=load, label="R_top"),
        LumpedPortSpec(p1=(-0.5 * w2 - mm(0.05), -mm(0.9)), p2=(0.5 * w2 + mm(0.05), -mm(0.9)), load=load, label="R_bot"),
    ]
    cu = LossyMetal(name="Copper", conductivity_s_m=5.8e7)
    return MetasurfaceStack(
        name="rashid_2021_icmac_lumped_absorber",
        period_x_m=p,
        period_y_m=p,
        dielectric_layers=[
            DielectricLayerSpec(
                material=ConstantDielectric(name="FR-4", er=4.3, tan_d=0.02),
                thickness_m=mm(1.3),
            )
        ],
        planes=[
            PatternedPlane(
                geometry=union(outer_sq, circ_ring, stub_top, stub_bot, center_bar, *fingers),
                conductor=cu,
                thickness_m=um(17.0),
                lumped_ports=ports,
                label="lumped_loop",
            )
        ],
        has_ground_plane=True,
        ground_conductor=cu,
        ground_thickness_m=um(17.0),
        description="Sitara, Rashid & Tahir (IEEE ICMAC 2021) multi-band lumped-element absorber (2–30 GHz).",
        doi="10.1109/ICMAC54080.2021.9678249",
    )


def rashid_2019_eucap_srr_x(c_mm: float = 0.45) -> MetasurfaceStack:
    """Murtaza, Rashid, Ullah, Tahir & Zaidi, IEEE EuCAP 2019.

    Rectangular split-ring + asymmetric X broadband CPC metasurface on RT5880 (16–32 GHz, a=5 mm).
    Uses Fig. 1(b) drawn strip width c = 0.45 mm (paper text printed c = 1 mm).
    """
    p, b, c, d = mm(5.0), mm(4.0), mm(c_mm), mm(0.75)
    m1, n1, m2, n2 = mm(0.75), mm(0.50), mm(1.02), mm(0.90)
    outer = square_ring(0.0, 0.0, w_outer=b, w_inner=b - 2.0 * c)
    srr = difference(outer, rect(0.0, 0.5 * b - 0.5 * c, d, c * 2.5), rect(-(0.5 * b - 0.5 * c), 0.0, c * 2.5, d))
    bar_a = rect(0.0, 0.0, n1 + 2.0 * n2, m1, angle_deg=-45.0)
    bar_b = rect(0.0, 0.0, m1 + 2.0 * m2, n1, angle_deg=45.0)
    cu = LossyMetal(name="Copper", conductivity_s_m=5.8e7)
    return MetasurfaceStack(
        name="rashid_2019_eucap_srr_x",
        period_x_m=p,
        period_y_m=p,
        dielectric_layers=[
            DielectricLayerSpec(
                material=ConstantDielectric(name="Rogers_RT5880", er=2.2, tan_d=0.004),
                thickness_m=mm(1.57),
            )
        ],
        planes=[PatternedPlane(geometry=union(srr, bar_a, bar_b), conductor=cu, thickness_m=um(35.0), label="srr_x")],
        has_ground_plane=True,
        ground_conductor=cu,
        description="Murtaza, Rashid et al. (IEEE EuCAP 2019) SRR + asymmetric-X broadband CPC (16–32 GHz).",
    )


PRESET_REGISTRY: dict[str, PresetInfo] = {
    "bare_pec": PresetInfo("bare_pec", "Bare PEC Mirror", 5.0, 15.0, 11, bare_pec),
    "fresnel_slab": PresetInfo("fresnel_slab", "Lossless Fresnel Dielectric Slab", 5.0, 20.0, 16, fresnel_slab),
    "anisotropic_slab": PresetInfo("anisotropic_slab", "Biaxial Anisotropic Dielectric Slab", 6.0, 16.0, 11, anisotropic_slab),
    "all_dielectric_grating": PresetInfo("all_dielectric_grating", "All-Dielectric Silicon Pillar Array", 6.0, 16.0, 11, all_dielectric_grating),
    "salisbury_screen": PresetInfo("salisbury_screen", "Salisbury Screen (10 GHz)", 6.0, 14.0, 17, salisbury_screen),
    "free_resistive_sheet": PresetInfo("free_resistive_sheet", "Free-Standing Resistive Sheet (eta0/2)", 5.0, 15.0, 11, free_resistive_sheet),
    "symmetric_patch": PresetInfo("symmetric_patch", "C4 Symmetric Copper Patch on FR-4", 6.0, 14.0, 33, symmetric_patch),
    "circular_ring": PresetInfo("circular_ring", "Conformal Circular Ring on FR-4", 6.0, 16.0, 31, circular_ring),
    "diagonal_cutwire": PresetInfo("diagonal_cutwire", "45-deg Lossless Cut-Wire Polarizer", 6.0, 18.0, 37, diagonal_cutwire),
    "resistor_loaded_absorber": PresetInfo("resistor_loaded_absorber", "SMD Resistor-Loaded Square Loop", 4.0, 16.0, 37, resistor_loaded_absorber),
    "graphene_thz_absorber": PresetInfo("graphene_thz_absorber", "Tunable Graphene THz Patch Absorber", 500.0, 2500.0, 41, graphene_thz_absorber),
    "dual_layer_stack": PresetInfo("dual_layer_stack", "Dual-Layer Stacked Copper Metasurface", 5.0, 16.0, 34, dual_layer_stack),
    "zhou_2019_wrcm": PresetInfo("zhou_2019_wrcm", "Zhou 2019 Diagonal Split-Ring Demo Benchmark", 5.0, 16.0, 45, zhou_2019_wrcm),
    "lu_2018_symmetry": PresetInfo("lu_2018_symmetry", "Lu 2018 L-Shaped Cross-Pol Demo Benchmark", 5.0, 16.0, 45, lu_2018_symmetry),
    # Exact Published Portfolio Benchmarks (Dr. Aamir Rashid, 2019–2026)
    "rashid_2026_plosone_sixband": PresetInfo("rashid_2026_plosone_sixband", "Abutarboush & Rashid (PLOS ONE 2026) Six-Band Absorber", 2.0, 20.0, 91, rashid_2026_plosone_sixband),
    "rashid_2024_symmetry_lu2018": PresetInfo("rashid_2024_symmetry_lu2018", "Ullah & Rashid (Symmetry 2024) THz Lu-2018 DSRR Comment", 4000.0, 5200.0, 61, rashid_2024_symmetry_lu2018),
    "rashid_2023_plosone_triple_arrow": PresetInfo("rashid_2023_plosone_triple_arrow", "Rashid et al. (PLOS ONE 2023) Triple-Arrow Wideband CPC", 6.0, 20.0, 71, rashid_2023_plosone_triple_arrow),
    "rashid_2022_scirep_antiref_supercell": PresetInfo("rashid_2022_scirep_antiref_supercell", "Amin & Rashid (Sci. Rep. 2022) Ku-Band Anti-Ref Supercell", 11.0, 16.0, 51, rashid_2022_scirep_antiref_supercell),
    "rashid_2021_wrcm_zhou2019": PresetInfo("rashid_2021_wrcm_zhou2019", "Zafar & Rashid (WRCM 2021) Zhou-2019 Double-L Comment", 5.0, 30.0, 101, rashid_2021_wrcm_zhou2019),
    "rashid_2021_motl_chiral_vslot": PresetInfo("rashid_2021_motl_chiral_vslot", "Ullah & Rashid (MOTL 2021) Bi-Layer Chiral V-Slot AT", 5.0, 16.0, 56, rashid_2021_motl_chiral_vslot),
    "rashid_2020_motl_coupled_d": PresetInfo("rashid_2020_motl_coupled_d", "Murtaza, Rashid & Tahir (MOTL 2020) Coupled-D HWP/QWP", 5.0, 20.0, 76, rashid_2020_motl_coupled_d),
    "rashid_2021_icmac_lumped_absorber": PresetInfo("rashid_2021_icmac_lumped_absorber", "Sitara, Rashid & Tahir (ICMAC 2021) Lumped Multi-Band Absorber", 2.0, 30.0, 71, rashid_2021_icmac_lumped_absorber),
    "rashid_2019_eucap_srr_x": PresetInfo("rashid_2019_eucap_srr_x", "Murtaza & Rashid (EuCAP 2019) SRR + Asymmetric-X CPC", 16.0, 32.0, 81, rashid_2019_eucap_srr_x),
}


def get_preset(name: str) -> PresetInfo:
    key = name.strip().lower()
    if key not in PRESET_REGISTRY:
        raise ValueError(f"Unknown preset {name!r}. Available: {', '.join(sorted(PRESET_REGISTRY))}")
    return PRESET_REGISTRY[key]


def default_freq_grid(preset_name: str) -> np.ndarray:
    info = get_preset(preset_name)
    return np.linspace(info.default_f_min_ghz, info.default_f_max_ghz, info.default_n_freqs)
