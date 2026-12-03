"""L-H threshold scalings, including the Delabie 2026 TC-26 fits."""

import inspect

import numpy as np
import pytest

from cfspopcon.formulas.separatrix_conditions.threshold_power import (
    calc_LH_transition_threshold_power,
    calc_LH_transition_threshold_power_itpa08,
    calc_LH_transition_threshold_power_tc26_Bpol,
    calc_LH_transition_threshold_power_tc26_Bt,
    calc_LH_transition_threshold_power_tc26_Bt_Ip,
    calc_LH_transition_threshold_power_tc26_Bt_S,
    calc_LH_transition_threshold_power_tc26_Psep,
    calc_LI_transition_threshold_power,
    calc_LI_transition_threshold_power_aug,
    calc_LI_transition_threshold_power_hubbard_nf12,
    calc_LI_transition_threshold_power_hubbard_nf17,
    calc_minimum_electron_density_for_LH,
)
from cfspopcon.unit_handling import magnitude_in_units, ureg

# Delabie et al., Nucl. Fusion 66 (2026) 036016, Table 5. Rounded coefficients agree to within 2.5%.
DelabieTable5_ITER_5e19 = dict(
    average_electron_density=5.0 * ureg.n19,
    magnetic_field_on_axis=5.3 * ureg.T,
    plasma_current=15.0 * ureg.MA,
    major_radius=6.2 * ureg.m,
    surface_area=680.0 * ureg.m**2,
    average_ion_mass=2.0 * ureg.amu,
)
DelabieTable5_ITER_1e20 = dict(
    average_electron_density=10.0 * ureg.n19,
    magnetic_field_on_axis=5.3 * ureg.T,
    plasma_current=15.0 * ureg.MA,
    major_radius=6.2 * ureg.m,
    surface_area=680.0 * ureg.m**2,
    average_ion_mass=2.0 * ureg.amu,
)
DelabieTable5_SPARC_2e20 = dict(
    average_electron_density=20.0 * ureg.n19,
    magnetic_field_on_axis=12.2 * ureg.T,
    surface_area=58.0 * ureg.m**2,
    average_ion_mass=2.5 * ureg.amu,
)


def _threshold_mw(scaling, **point) -> float:
    accepted = set(inspect.signature(scaling).parameters)
    power = scaling(**{key: value for key, value in point.items() if key in accepted})
    return magnitude_in_units(power, ureg.MW)


def test_minimum_electron_density_for_lh() -> None:
    """Ryter 2014 equation 3 at Ip = 1 MA, Bt = 2.5 T, a = 0.5 m, R = 1.65 m."""
    density = calc_minimum_electron_density_for_LH(
        plasma_current=1.0 * ureg.MA,
        magnetic_field_on_axis=2.5 * ureg.T,
        minor_radius=0.5 * ureg.m,
        major_radius=1.65 * ureg.m,
    )
    np.testing.assert_allclose(magnitude_in_units(density, ureg.n19), 3.847732903970052)


def test_martin_low_density_branch() -> None:
    """Below n_e,min the threshold is P(n_e,min) * (n_e,min / n_e)^2."""
    point = dict(
        plasma_current=1.0 * ureg.MA,
        magnetic_field_on_axis=2.5 * ureg.T,
        minor_radius=0.5 * ureg.m,
        major_radius=1.65 * ureg.m,
        surface_area=40.0 * ureg.m**2,
        average_ion_mass=2.0 * ureg.amu,
    )
    ne_min = calc_minimum_electron_density_for_LH(
        plasma_current=point["plasma_current"],
        magnetic_field_on_axis=point["magnetic_field_on_axis"],
        minor_radius=point["minor_radius"],
        major_radius=point["major_radius"],
    )
    at_minimum = calc_LH_transition_threshold_power_itpa08(**point, average_electron_density=ne_min)
    above = calc_LH_transition_threshold_power_itpa08(**point, average_electron_density=2.0 * ne_min)
    below = calc_LH_transition_threshold_power_itpa08(**point, average_electron_density=0.5 * ne_min, confinement_threshold_scalar=1.5)

    np.testing.assert_allclose(magnitude_in_units(at_minimum, ureg.MW), 1.6523271023723443)
    np.testing.assert_allclose(magnitude_in_units(above, ureg.MW), 2.7160298167402797)
    np.testing.assert_allclose(magnitude_in_units(below, ureg.MW), magnitude_in_units(at_minimum, ureg.MW) * 4.0 * 1.5)


def test_martin_lh_threshold_is_deprecated() -> None:
    """Calling the Martin entry point warns that it, and the confinement-scaling enum, are going away."""
    point = dict(
        plasma_current=1.0 * ureg.MA,
        magnetic_field_on_axis=2.5 * ureg.T,
        minor_radius=0.5 * ureg.m,
        major_radius=1.65 * ureg.m,
        surface_area=40.0 * ureg.m**2,
        average_ion_mass=2.0 * ureg.amu,
        average_electron_density=4.0 * ureg.n19,
    )
    with pytest.warns(DeprecationWarning, match="calc_LH_transition_threshold_power is deprecated"):
        deprecated = calc_LH_transition_threshold_power(**point)
    direct = calc_LH_transition_threshold_power_itpa08(**point)
    np.testing.assert_allclose(magnitude_in_units(deprecated, ureg.MW), magnitude_in_units(direct, ureg.MW))


def test_imode_algorithms_and_deprecated_default() -> None:
    """Each I-mode fit is its own algorithm. The old name uses Hubbard NF 2017."""
    shared = dict(magnetic_field_on_axis=2.4 * ureg.T, surface_area=50.0 * ureg.m**2, average_electron_density=10.0 * ureg.n19)
    np.testing.assert_allclose(_threshold_mw(calc_LI_transition_threshold_power_aug, **shared), 7.0)
    np.testing.assert_allclose(_threshold_mw(calc_LI_transition_threshold_power_hubbard_nf17, **shared), 10.188268087990835)
    np.testing.assert_allclose(
        _threshold_mw(
            calc_LI_transition_threshold_power_hubbard_nf12, plasma_current=1.0 * ureg.MA, average_electron_density=10.0 * ureg.n19
        ),
        2.11,
    )
    with pytest.warns(DeprecationWarning, match="calc_LI_transition_threshold_power is deprecated"):
        deprecated = calc_LI_transition_threshold_power(**shared)
    np.testing.assert_allclose(
        magnitude_in_units(deprecated, ureg.MW),
        _threshold_mw(calc_LI_transition_threshold_power_hubbard_nf17, **shared),
    )


@pytest.mark.parametrize(
    ("point", "expected_mw"),
    [
        pytest.param(
            DelabieTable5_ITER_5e19,
            {
                calc_LH_transition_threshold_power_tc26_Bt: 38.1,
                calc_LH_transition_threshold_power_tc26_Bt_S: 54.6,
                calc_LH_transition_threshold_power_tc26_Bt_Ip: 61.0,
                calc_LH_transition_threshold_power_tc26_Bpol: 56.0,
                calc_LH_transition_threshold_power_tc26_Psep: 33.3,
            },
            id="DelabieTable5_ITER_5e19",
        ),
        pytest.param(
            DelabieTable5_ITER_1e20,
            {
                calc_LH_transition_threshold_power_tc26_Bt: 80.3,
                calc_LH_transition_threshold_power_tc26_Bt_S: 132.0,
                calc_LH_transition_threshold_power_tc26_Bt_Ip: 142.0,
                calc_LH_transition_threshold_power_tc26_Bpol: 117.0,
                calc_LH_transition_threshold_power_tc26_Psep: 70.0,
            },
            id="DelabieTable5_ITER_1e20",
        ),
        pytest.param(
            DelabieTable5_SPARC_2e20,
            {
                calc_LH_transition_threshold_power_tc26_Bt: 18.8,
                calc_LH_transition_threshold_power_tc26_Psep: 18.6,
            },
            id="DelabieTable5_SPARC_2e20",
        ),
    ],
)
def test_tc26_matches_delabie_table_5(point: dict, expected_mw: dict) -> None:
    """ITER and SPARC points from Delabie Table 5, which use the horizontal-target factor."""
    for scaling, table_mw in expected_mw.items():
        np.testing.assert_allclose(_threshold_mw(scaling, **point), table_mw, rtol=0.025)


def test_vertical_target_flag_and_scalar_multiply_threshold() -> None:
    """The vertical-target flag multiplies by the fit's factor, and the confinement scalar multiplies too."""
    horizontal = _threshold_mw(calc_LH_transition_threshold_power_tc26_Bt, **DelabieTable5_ITER_5e19)
    vertical = _threshold_mw(
        calc_LH_transition_threshold_power_tc26_Bt,
        LH_use_vertical_target_scaling=True,
        **DelabieTable5_ITER_5e19,
    )
    scaled = _threshold_mw(
        calc_LH_transition_threshold_power_tc26_Bt,
        LH_use_vertical_target_scaling=True,
        confinement_threshold_scalar=1.1,
        **DelabieTable5_ITER_5e19,
    )
    np.testing.assert_allclose(vertical, horizontal * 1.93)
    np.testing.assert_allclose(scaled, vertical * 1.1)
