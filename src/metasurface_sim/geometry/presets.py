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
    "zhou_2019_wrcm": PresetInfo("zhou_2019_wrcm", "Zhou 2019 Diagonal Split-Ring Benchmark", 5.0, 16.0, 45, zhou_2019_wrcm),
    "lu_2018_symmetry": PresetInfo("lu_2018_symmetry", "Lu 2018 L-Shaped Cross-Pol Benchmark", 5.0, 16.0, 45, lu_2018_symmetry),
}


def get_preset(name: str) -> PresetInfo:
    key = name.strip().lower()
    if key not in PRESET_REGISTRY:
        raise ValueError(f"Unknown preset {name!r}. Available: {', '.join(sorted(PRESET_REGISTRY))}")
    return PRESET_REGISTRY[key]


def default_freq_grid(preset_name: str) -> np.ndarray:
    info = get_preset(preset_name)
    return np.linspace(info.default_f_min_ghz, info.default_f_max_ghz, info.default_n_freqs)
