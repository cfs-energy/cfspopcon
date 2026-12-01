"""Calculate the threshold values for the power crossing the separatrix."""

import math
import warnings
from typing import cast

from scipy import constants

from ...algorithm_class import Algorithm, declare_algorithm
from ...unit_handling import ureg, wraps_ufunc

_DEUTERIUM_MASS_NUMBER = 2.0
_VERTICAL_TARGET_FACTOR_BT = 1.93
_VERTICAL_TARGET_FACTOR_BT_S = 1.81
_VERTICAL_TARGET_FACTOR_BT_IP = 1.73
_VERTICAL_TARGET_FACTOR_BPOL = 1.67
_VERTICAL_TARGET_FACTOR_PSEP = 2.17


def _lh_divertor_factor(use_vertical_target: bool, vertical_target_factor: float) -> float:
    """Return the fit's vertical-target factor, or 1 for a horizontal target."""
    if use_vertical_target:
        return vertical_target_factor
    return 1.0


@declare_algorithm(return_keys=["minimum_electron_density_for_LH"])
@wraps_ufunc(
    return_units=dict(minimum_electron_density_for_LH=ureg.n19),
    input_units=dict(
        plasma_current=ureg.MA,
        magnetic_field_on_axis=ureg.T,
        minor_radius=ureg.m,
        major_radius=ureg.m,
    ),
)
def calc_minimum_electron_density_for_LH(
    plasma_current: float,
    magnetic_field_on_axis: float,
    minor_radius: float,
    major_radius: float,
) -> float:
    """Calculate the density at which the L-H threshold power is minimum.

    Equation 3 of :cite:`Ryter_2014`.

    Args:
        plasma_current: [MA] :term:`glossary link<plasma_current>`
        magnetic_field_on_axis: [T] :term:`glossary link<magnetic_field_on_axis>`
        minor_radius: [m] :term:`glossary link<minor_radius>`
        major_radius: [m] :term:`glossary link<major_radius>`

    Returns:
        :term:`minimum_electron_density_for_LH` [1e19 m^-3]
    """
    return float(
        0.7 * (plasma_current**0.34) * (magnetic_field_on_axis**0.62) * (minor_radius**-0.95) * ((major_radius / minor_radius) ** 0.4)
    )


@declare_algorithm(return_keys=["P_LH_thresh"])
@wraps_ufunc(
    return_units=dict(P_LH_thresh=ureg.MW),
    input_units=dict(
        plasma_current=ureg.MA,
        magnetic_field_on_axis=ureg.T,
        minor_radius=ureg.m,
        major_radius=ureg.m,
        surface_area=ureg.m**2,
        average_ion_mass=ureg.amu,
        average_electron_density=ureg.n19,
        confinement_threshold_scalar=ureg.dimensionless,
    ),
)
def calc_LH_transition_threshold_power_itpa08(
    plasma_current: float,
    magnetic_field_on_axis: float,
    minor_radius: float,
    major_radius: float,
    surface_area: float,
    average_ion_mass: float,
    average_electron_density: float,
    confinement_threshold_scalar: float = 1.0,
) -> float:
    """Calculate the ITPA 2008 L-H threshold power.

    Martin, Nuclear Fusion 2008, with the mass correction :cite:`martin_power_2008`,
    and the Ryter 2014 low-density branch :cite:`Ryter_2014`.

    Args:
        plasma_current: [MA] :term:`glossary link<plasma_current>`
        magnetic_field_on_axis: [T] :term:`glossary link<magnetic_field_on_axis>`
        minor_radius: [m] :term:`glossary link<minor_radius>`
        major_radius: [m] :term:`glossary link<major_radius>`
        surface_area: [m^2] :term:`glossary link<surface_area>`
        average_ion_mass: [amu] :term:`glossary link<average_ion_mass>`
        average_electron_density: [1e19 m^-3] :term:`glossary link<average_electron_density>`
        confinement_threshold_scalar: [~] :term:`glossary link<confinement_threshold_scalar>`

    Returns:
         :term:`P_LH_thresh` [MW]
    """

    def _calc_Martin_LH_threshold(electron_density: float) -> float:
        return float(0.0488 * ((electron_density / 10.0) ** 0.717) * (magnetic_field_on_axis**0.803) * (surface_area**0.941)) * (
            _DEUTERIUM_MASS_NUMBER / average_ion_mass
        )

    ne_min = calc_minimum_electron_density_for_LH.unitless_func(
        plasma_current=plasma_current,
        magnetic_field_on_axis=magnetic_field_on_axis,
        minor_radius=minor_radius,
        major_radius=major_radius,
    )

    if average_electron_density < ne_min:
        P_LH_thresh = _calc_Martin_LH_threshold(electron_density=ne_min)
        return float(P_LH_thresh * (ne_min / average_electron_density) ** 2.0) * confinement_threshold_scalar
    else:
        P_LH_thresh = _calc_Martin_LH_threshold(electron_density=average_electron_density)
        return P_LH_thresh * confinement_threshold_scalar


@declare_algorithm(return_keys=["P_LH_thresh"])
def calc_LH_transition_threshold_power(
    plasma_current: float,
    magnetic_field_on_axis: float,
    minor_radius: float,
    major_radius: float,
    surface_area: float,
    average_ion_mass: float,
    average_electron_density: float,
    confinement_threshold_scalar: float = 1.0,
) -> float:
    """Calculate the threshold power (crossing the separatrix) to transition into H-mode.

    Deprecated. Use :func:`calc_LH_transition_threshold_power_itpa08` for this Martin 2008
    scaling, or another L-H threshold algorithm. :cite:`martin_power_2008` :cite:`Ryter_2014`.

    Args:
        plasma_current: [MA] :term:`glossary link<plasma_current>`
        magnetic_field_on_axis: [T] :term:`glossary link<magnetic_field_on_axis>`
        minor_radius: [m] :term:`glossary link<minor_radius>`
        major_radius: [m] :term:`glossary link<major_radius>`
        surface_area: [m^2] :term:`glossary link<surface_area>`
        average_ion_mass: [amu] :term:`glossary link<average_ion_mass>`
        average_electron_density: [1e19 m^-3] :term:`glossary link<average_electron_density>`
        confinement_threshold_scalar: [~] :term:`glossary link<confinement_threshold_scalar>`

    Returns:
         :term:`P_LH_thresh` [MW]
    """
    # The ConfinementPowerScaling enum will also be removed.
    warnings.warn(
        "calc_LH_transition_threshold_power is deprecated. Use calc_LH_transition_threshold_power_itpa08 or another L-H threshold algorithm.",
        DeprecationWarning,
        stacklevel=2,
    )
    return cast(
        "float",
        calc_LH_transition_threshold_power_itpa08(
            plasma_current=plasma_current,
            magnetic_field_on_axis=magnetic_field_on_axis,
            minor_radius=minor_radius,
            major_radius=major_radius,
            surface_area=surface_area,
            average_ion_mass=average_ion_mass,
            average_electron_density=average_electron_density,
            confinement_threshold_scalar=confinement_threshold_scalar,
        ),
    )


@declare_algorithm(return_keys=["P_LH_thresh"])
@wraps_ufunc(
    return_units=dict(P_LH_thresh=ureg.MW),
    input_units=dict(
        magnetic_field_on_axis=ureg.T,
        surface_area=ureg.m**2,
        average_ion_mass=ureg.amu,
        average_electron_density=ureg.n19,
        LH_use_vertical_target_scaling=None,
        confinement_threshold_scalar=ureg.dimensionless,
    ),
)
def calc_LH_transition_threshold_power_tc26_Bt(
    magnetic_field_on_axis: float,
    surface_area: float,
    average_ion_mass: float,
    average_electron_density: float,
    LH_use_vertical_target_scaling: bool = False,
    confinement_threshold_scalar: float = 1.0,
) -> float:
    """Calculate the L-H threshold from the TC-26 toroidal-field scaling.

    Equation (5) and the TC-26 (:math:`B_t`) row of Table 4 in :cite:`delabie_lh_threshold_2026`.
    The fit is for the high-density branch, above :term:`minimum_electron_density_for_LH`.
    The default uses the horizontal-target factor of 1. :term:`LH_use_vertical_target_scaling` applies the vertical-target factor 1.93.

    Args:
        magnetic_field_on_axis: [T] :term:`glossary link<magnetic_field_on_axis>`
        surface_area: [m^2] :term:`glossary link<surface_area>`
        average_ion_mass: [amu] :term:`glossary link<average_ion_mass>`
        average_electron_density: [1e19 m^-3] :term:`glossary link<average_electron_density>`
        LH_use_vertical_target_scaling: :term:`glossary link<LH_use_vertical_target_scaling>`
        confinement_threshold_scalar: [~] :term:`glossary link<confinement_threshold_scalar>`

    Returns:
        :term:`P_LH_thresh` [MW]
    """
    electron_density_1e20 = average_electron_density / 10.0
    threshold_power = (
        0.0441
        * surface_area
        * (magnetic_field_on_axis**0.580)
        * (electron_density_1e20**1.08)
        * ((_DEUTERIUM_MASS_NUMBER / average_ion_mass) ** 0.975)
        * _lh_divertor_factor(LH_use_vertical_target_scaling, _VERTICAL_TARGET_FACTOR_BT)
    )
    return float(threshold_power * confinement_threshold_scalar)


@declare_algorithm(return_keys=["P_LH_thresh"])
@wraps_ufunc(
    return_units=dict(P_LH_thresh=ureg.MW),
    input_units=dict(
        magnetic_field_on_axis=ureg.T,
        surface_area=ureg.m**2,
        average_ion_mass=ureg.amu,
        average_electron_density=ureg.n19,
        LH_use_vertical_target_scaling=None,
        confinement_threshold_scalar=ureg.dimensionless,
    ),
)
def calc_LH_transition_threshold_power_tc26_Bt_S(
    magnetic_field_on_axis: float,
    surface_area: float,
    average_ion_mass: float,
    average_electron_density: float,
    LH_use_vertical_target_scaling: bool = False,
    confinement_threshold_scalar: float = 1.0,
) -> float:
    """Calculate the L-H threshold from the TC-26 toroidal-field and surface-area scaling.

    TC-26 (:math:`B_t`, :math:`S`) row of Table 4 in :cite:`delabie_lh_threshold_2026`.
    The fit is for the high-density branch, above :term:`minimum_electron_density_for_LH`.
    The default uses the horizontal-target factor of 1. :term:`LH_use_vertical_target_scaling` applies the vertical-target factor 1.81.

    Args:
        magnetic_field_on_axis: [T] :term:`glossary link<magnetic_field_on_axis>`
        surface_area: [m^2] :term:`glossary link<surface_area>`
        average_ion_mass: [amu] :term:`glossary link<average_ion_mass>`
        average_electron_density: [1e19 m^-3] :term:`glossary link<average_electron_density>`
        LH_use_vertical_target_scaling: :term:`glossary link<LH_use_vertical_target_scaling>`
        confinement_threshold_scalar: [~] :term:`glossary link<confinement_threshold_scalar>`

    Returns:
        :term:`P_LH_thresh` [MW]
    """
    electron_density_1e20 = average_electron_density / 10.0
    threshold_power = (
        0.0300
        * (surface_area**1.14)
        * (magnetic_field_on_axis**0.566)
        * (electron_density_1e20**1.27)
        * ((_DEUTERIUM_MASS_NUMBER / average_ion_mass) ** 0.996)
        * _lh_divertor_factor(LH_use_vertical_target_scaling, _VERTICAL_TARGET_FACTOR_BT_S)
    )
    return float(threshold_power * confinement_threshold_scalar)


@declare_algorithm(return_keys=["P_LH_thresh"])
@wraps_ufunc(
    return_units=dict(P_LH_thresh=ureg.MW),
    input_units=dict(
        plasma_current=ureg.MA,
        magnetic_field_on_axis=ureg.T,
        surface_area=ureg.m**2,
        average_ion_mass=ureg.amu,
        average_electron_density=ureg.n19,
        LH_use_vertical_target_scaling=None,
        confinement_threshold_scalar=ureg.dimensionless,
    ),
)
def calc_LH_transition_threshold_power_tc26_Bt_Ip(
    plasma_current: float,
    magnetic_field_on_axis: float,
    surface_area: float,
    average_ion_mass: float,
    average_electron_density: float,
    LH_use_vertical_target_scaling: bool = False,
    confinement_threshold_scalar: float = 1.0,
) -> float:
    """Calculate the L-H threshold from the TC-26 toroidal-field and plasma-current scaling.

    TC-26 (:math:`B_t`, :math:`I_p`) row of Table 4 in :cite:`delabie_lh_threshold_2026`.
    Plasma current is in MA, as in the published fit. The fit is for the high-density branch,
    above :term:`minimum_electron_density_for_LH`. The default uses the horizontal-target factor of 1.
    :term:`LH_use_vertical_target_scaling` applies the vertical-target factor 1.73.

    Args:
        plasma_current: [MA] :term:`glossary link<plasma_current>`
        magnetic_field_on_axis: [T] :term:`glossary link<magnetic_field_on_axis>`
        surface_area: [m^2] :term:`glossary link<surface_area>`
        average_ion_mass: [amu] :term:`glossary link<average_ion_mass>`
        average_electron_density: [1e19 m^-3] :term:`glossary link<average_electron_density>`
        LH_use_vertical_target_scaling: :term:`glossary link<LH_use_vertical_target_scaling>`
        confinement_threshold_scalar: [~] :term:`glossary link<confinement_threshold_scalar>`

    Returns:
        :term:`P_LH_thresh` [MW]
    """
    electron_density_1e20 = average_electron_density / 10.0
    threshold_power = (
        0.0585
        * surface_area
        * (magnetic_field_on_axis**0.390)
        * (plasma_current**0.233)
        * (electron_density_1e20**1.22)
        * ((_DEUTERIUM_MASS_NUMBER / average_ion_mass) ** 1.01)
        * _lh_divertor_factor(LH_use_vertical_target_scaling, _VERTICAL_TARGET_FACTOR_BT_IP)
    )
    return float(threshold_power * confinement_threshold_scalar)


@declare_algorithm(return_keys=["P_LH_thresh"])
@wraps_ufunc(
    return_units=dict(P_LH_thresh=ureg.MW),
    input_units=dict(
        plasma_current=ureg.A,
        major_radius=ureg.m,
        surface_area=ureg.m**2,
        average_ion_mass=ureg.amu,
        average_electron_density=ureg.n19,
        LH_use_vertical_target_scaling=None,
        confinement_threshold_scalar=ureg.dimensionless,
    ),
)
def calc_LH_transition_threshold_power_tc26_Bpol(
    plasma_current: float,
    major_radius: float,
    surface_area: float,
    average_ion_mass: float,
    average_electron_density: float,
    LH_use_vertical_target_scaling: bool = False,
    confinement_threshold_scalar: float = 1.0,
) -> float:
    r"""Calculate the L-H threshold from the TC-26 poloidal-field scaling.

    TC-26 (:math:`B_{pol}`) row of Table 4 in :cite:`delabie_lh_threshold_2026`, with
    :math:`B_{pol} = 2\pi\mu_0 I_p R / S`. The fit is for the high-density branch, above
    :term:`minimum_electron_density_for_LH`. The default uses the horizontal-target factor of 1.
    :term:`LH_use_vertical_target_scaling` applies the vertical-target factor 1.67.

    Args:
        plasma_current: [A] :term:`glossary link<plasma_current>`
        major_radius: [m] :term:`glossary link<major_radius>`
        surface_area: [m^2] :term:`glossary link<surface_area>`
        average_ion_mass: [amu] :term:`glossary link<average_ion_mass>`
        average_electron_density: [1e19 m^-3] :term:`glossary link<average_electron_density>`
        LH_use_vertical_target_scaling: :term:`glossary link<LH_use_vertical_target_scaling>`
        confinement_threshold_scalar: [~] :term:`glossary link<confinement_threshold_scalar>`

    Returns:
        :term:`P_LH_thresh` [MW]
    """
    poloidal_field = 2.0 * math.pi * constants.mu_0 * plasma_current * major_radius / surface_area
    electron_density_1e20 = average_electron_density / 10.0
    threshold_power = (
        0.166
        * surface_area
        * (poloidal_field**0.631)
        * (electron_density_1e20**1.07)
        * ((_DEUTERIUM_MASS_NUMBER / average_ion_mass) ** 1.01)
        * _lh_divertor_factor(LH_use_vertical_target_scaling, _VERTICAL_TARGET_FACTOR_BPOL)
    )
    return float(threshold_power * confinement_threshold_scalar)


@declare_algorithm(return_keys=["P_LH_thresh"])
@wraps_ufunc(
    return_units=dict(P_LH_thresh=ureg.MW),
    input_units=dict(
        magnetic_field_on_axis=ureg.T,
        surface_area=ureg.m**2,
        average_ion_mass=ureg.amu,
        average_electron_density=ureg.n19,
        LH_use_vertical_target_scaling=None,
        confinement_threshold_scalar=ureg.dimensionless,
    ),
)
def calc_LH_transition_threshold_power_tc26_Psep(
    magnetic_field_on_axis: float,
    surface_area: float,
    average_ion_mass: float,
    average_electron_density: float,
    LH_use_vertical_target_scaling: bool = False,
    confinement_threshold_scalar: float = 1.0,
) -> float:
    """Calculate the separatrix power at the L-H transition from the TC-26 Psep scaling.

    Equation (6) of :cite:`delabie_lh_threshold_2026`. The fitted quantity is
    :math:`P_{sep} = P_{L-H} - P_{rad,core}`, not the loss power used by the other TC-26 fits.
    The fit is for the high-density branch, above :term:`minimum_electron_density_for_LH`.
    The default uses the horizontal-target factor of 1. :term:`LH_use_vertical_target_scaling` applies the vertical-target factor 2.17.

    Args:
        magnetic_field_on_axis: [T] :term:`glossary link<magnetic_field_on_axis>`
        surface_area: [m^2] :term:`glossary link<surface_area>`
        average_ion_mass: [amu] :term:`glossary link<average_ion_mass>`
        average_electron_density: [1e19 m^-3] :term:`glossary link<average_electron_density>`
        LH_use_vertical_target_scaling: :term:`glossary link<LH_use_vertical_target_scaling>`
        confinement_threshold_scalar: [~] :term:`glossary link<confinement_threshold_scalar>`

    Returns:
        :term:`P_LH_thresh` [MW]
    """
    electron_density_1e20 = average_electron_density / 10.0
    threshold_power = (
        0.030
        * surface_area
        * (magnetic_field_on_axis**0.73)
        * (electron_density_1e20**1.07)
        * ((_DEUTERIUM_MASS_NUMBER / average_ion_mass) ** 0.97)
        * _lh_divertor_factor(LH_use_vertical_target_scaling, _VERTICAL_TARGET_FACTOR_PSEP)
    )
    return float(threshold_power * confinement_threshold_scalar)


calc_ratio_P_LH = Algorithm.from_single_function(
    func=lambda power_crossing_separatrix, P_LH_thresh: power_crossing_separatrix / P_LH_thresh,
    return_keys=["ratio_of_P_SOL_to_P_LH"],
    name="calc_ratio_P_LH",
)


@declare_algorithm(return_keys=["P_LI_thresh"])
@wraps_ufunc(
    return_units=dict(P_LI_thresh=ureg.MW),
    input_units=dict(
        magnetic_field_on_axis=ureg.T,
        surface_area=ureg.m**2,
        average_electron_density=ureg.n19,
        confinement_threshold_scalar=ureg.dimensionless,
    ),
)
def calc_LI_transition_threshold_power_aug(
    magnetic_field_on_axis: float,
    surface_area: float,
    average_electron_density: float,
    confinement_threshold_scalar: float = 1.0,
) -> float:
    """Calculate the I-mode threshold from the ASDEX Upgrade scaling.

    Inspired by :cite:`ryter_i-mode_2016` and :cite:`Happel_2017`.

    Args:
        magnetic_field_on_axis: [T] :term:`glossary link<magnetic_field_on_axis>`
        surface_area: [m^2] :term:`glossary link<surface_area>`
        average_electron_density: [1e19 m^-3] :term:`glossary link<average_electron_density>`
        confinement_threshold_scalar: [~] :term:`glossary link<confinement_threshold_scalar>`

    Returns:
        :term:`P_LI_thresh` [MW]
    """
    threshold_power = 0.14 * (average_electron_density / 10.0) * (magnetic_field_on_axis / 2.4) ** 0.39 * surface_area
    return float(threshold_power * confinement_threshold_scalar)


@declare_algorithm(return_keys=["P_LI_thresh"])
@wraps_ufunc(
    return_units=dict(P_LI_thresh=ureg.MW),
    input_units=dict(
        magnetic_field_on_axis=ureg.T,
        surface_area=ureg.m**2,
        average_electron_density=ureg.n19,
        confinement_threshold_scalar=ureg.dimensionless,
    ),
)
def calc_LI_transition_threshold_power_hubbard_nf17(
    magnetic_field_on_axis: float,
    surface_area: float,
    average_electron_density: float,
    confinement_threshold_scalar: float = 1.0,
) -> float:
    """Calculate the I-mode threshold from Hubbard, Nuclear Fusion 2017.

    Figure 6 of :cite:`hubbard_threshold_2017`.

    Args:
        magnetic_field_on_axis: [T] :term:`glossary link<magnetic_field_on_axis>`
        surface_area: [m^2] :term:`glossary link<surface_area>`
        average_electron_density: [1e19 m^-3] :term:`glossary link<average_electron_density>`
        confinement_threshold_scalar: [~] :term:`glossary link<confinement_threshold_scalar>`

    Returns:
        :term:`P_LI_thresh` [MW]
    """
    threshold_power = 0.162 * (average_electron_density / 10.0) * (magnetic_field_on_axis**0.262) * surface_area
    return float(threshold_power * confinement_threshold_scalar)


@declare_algorithm(return_keys=["P_LI_thresh"])
@wraps_ufunc(
    return_units=dict(P_LI_thresh=ureg.MW),
    input_units=dict(
        plasma_current=ureg.MA,
        average_electron_density=ureg.n19,
        confinement_threshold_scalar=ureg.dimensionless,
    ),
)
def calc_LI_transition_threshold_power_hubbard_nf12(
    plasma_current: float,
    average_electron_density: float,
    confinement_threshold_scalar: float = 1.0,
) -> float:
    """Calculate the I-mode threshold from Hubbard, Nuclear Fusion 2012.

    Figure 5 of :cite:`hubbard_threshold_2012`.

    Args:
        plasma_current: [MA] :term:`glossary link<plasma_current>`
        average_electron_density: [1e19 m^-3] :term:`glossary link<average_electron_density>`
        confinement_threshold_scalar: [~] :term:`glossary link<confinement_threshold_scalar>`

    Returns:
        :term:`P_LI_thresh` [MW]
    """
    threshold_power = 2.11 * (plasma_current**0.94) * ((average_electron_density / 10.0) ** 0.65)
    return float(threshold_power * confinement_threshold_scalar)


@declare_algorithm(return_keys=["P_LI_thresh"])
def calc_LI_transition_threshold_power(
    magnetic_field_on_axis: float,
    surface_area: float,
    average_electron_density: float,
    confinement_threshold_scalar: float = 1.0,
) -> float:
    """Calculate the threshold power (crossing the separatrix) to transition into I-mode.

    Deprecated. Use :func:`calc_LI_transition_threshold_power_hubbard_nf17` for this scaling,
    which was the previous default, or :func:`calc_LI_transition_threshold_power_aug` or
    :func:`calc_LI_transition_threshold_power_hubbard_nf12`.

    Args:
        magnetic_field_on_axis: [T] :term:`glossary link<magnetic_field_on_axis>`
        surface_area: [m^2] :term:`glossary link<surface_area>`
        average_electron_density: [1e19 m^-3] :term:`glossary link<average_electron_density>`
        confinement_threshold_scalar: [~] :term:`glossary link<confinement_threshold_scalar>`

    Returns:
        :term:`P_LI_thresh` [MW]
    """
    # The ConfinementPowerScaling enum will also be removed.
    warnings.warn(
        "calc_LI_transition_threshold_power is deprecated. Use calc_LI_transition_threshold_power_hubbard_nf17 or another I-mode threshold algorithm.",
        DeprecationWarning,
        stacklevel=2,
    )
    return cast(
        "float",
        calc_LI_transition_threshold_power_hubbard_nf17(
            magnetic_field_on_axis=magnetic_field_on_axis,
            surface_area=surface_area,
            average_electron_density=average_electron_density,
            confinement_threshold_scalar=confinement_threshold_scalar,
        ),
    )


calc_ratio_P_LI = Algorithm.from_single_function(
    func=lambda power_crossing_separatrix, P_LI_thresh: power_crossing_separatrix / P_LI_thresh,
    return_keys=["ratio_of_P_SOL_to_P_LI"],
    name="calc_ratio_P_LI",
)
