"""Checks for impurity radiated-power fits and atomic-number lookup."""

import numpy as np
import pytest
from numpy.polynomial.polynomial import polyval

from cfspopcon.formulas.atomic_data import AtomicData
from cfspopcon.formulas.radiated_power.impurity_radiated_power.mavrin_coronal import (
    calc_impurity_radiated_power_mavrin_coronal,
)
from cfspopcon.formulas.radiated_power.impurity_radiated_power.mavrin_noncoronal import (
    calc_impurity_radiated_power_mavrin_noncoronal,
)
from cfspopcon.formulas.radiated_power.impurity_radiated_power.post_and_jensen import (
    calc_impurity_radiated_power_post_and_jensen,
)
from cfspopcon.named_options import AtomicSpecies
from cfspopcon.unit_handling import magnitude, ureg

_RHO = np.linspace(0.0, 1.0, 11)


@pytest.fixture(scope="module")
def atomic_data(repository_directory):
    """Radas atomic data shipped with the repository."""
    return AtomicData(repository_directory / "radas_dir")


def _flat_power(func, species: AtomicSpecies, electron_density: float, electron_temp: float = 5.0) -> float:
    """Volume-integrated power for a flat profile, in MW. Temperature is in keV.

    ``electron_density`` is in the units the unitless function expects: m^-3 for the Mavrin fits
    and 1e19 m^-3 for Post and Jensen.
    """
    profile_density = np.full_like(_RHO, electron_density)
    profile_temp = np.full_like(_RHO, electron_temp)
    return float(func.unitless_func(_RHO, profile_temp, profile_density, 1.0e-2, species, 1.0))


def test_atomic_number_is_nuclear_charge_and_isotopes_stay_distinct():
    """Hydrogen, deuterium, and tritium share Z = 1 and stay separate members."""
    assert AtomicSpecies.Deuterium is not AtomicSpecies.Hydrogen
    assert AtomicSpecies.Tritium is not AtomicSpecies.Deuterium
    assert AtomicSpecies.Hydrogen.atomic_number == 1
    assert AtomicSpecies.Deuterium.atomic_number == 1
    assert AtomicSpecies.Tritium.atomic_number == 1
    assert AtomicSpecies.Carbon.atomic_number == 6
    assert AtomicSpecies.Tungsten.atomic_number == 74


def test_mavrin_coronal_uses_temperature_for_lz_and_density_for_the_rate():
    """Coronal Mavrin power scales with n_e squared and follows the carbon fit, not the oxygen fit."""
    carbon_at_reference_density = _flat_power(calc_impurity_radiated_power_mavrin_coronal, AtomicSpecies.Carbon, electron_density=1.0e19)
    carbon_at_double_density = _flat_power(calc_impurity_radiated_power_mavrin_coronal, AtomicSpecies.Carbon, electron_density=2.0e19)
    assert carbon_at_double_density / carbon_at_reference_density == pytest.approx(4.0)

    at_5kev = _flat_power(calc_impurity_radiated_power_mavrin_coronal, AtomicSpecies.Carbon, electron_density=1.0e19, electron_temp=5.0)
    at_10kev = _flat_power(calc_impurity_radiated_power_mavrin_coronal, AtomicSpecies.Carbon, electron_density=1.0e19, electron_temp=10.0)
    assert at_10kev / at_5kev != pytest.approx(4.0, rel=0.05)

    oxygen = _flat_power(calc_impurity_radiated_power_mavrin_coronal, AtomicSpecies.Oxygen, electron_density=1.0e19)
    assert carbon_at_reference_density != pytest.approx(oxygen, rel=1.0e-3)


def test_mavrin_coronal_upper_edge_uses_the_polynomial_at_100_keV():
    """Temperatures above 100 keV use the helium polynomial at 100 keV, not L_z = 1."""
    electron_density = 1.0e19
    at_edge = _flat_power(
        calc_impurity_radiated_power_mavrin_coronal,
        AtomicSpecies.Helium,
        electron_density=electron_density,
        electron_temp=100.0,
    )
    with pytest.warns(UserWarning, match="0.1-100keV"):
        above = _flat_power(
            calc_impurity_radiated_power_mavrin_coronal,
            AtomicSpecies.Helium,
            electron_density=electron_density,
            electron_temp=150.0,
        )

    helium_coefficients = np.array([-3.5551e01, 3.1469e-01, 1.0156e-01, -9.3730e-02, 2.5020e-02])
    lz_at_100_keV = 10.0 ** polyval(np.log10(100.0), helium_coefficients)
    expected_power = lz_at_100_keV * electron_density**2 * 1.0e-2 / 1.0e6
    assert at_edge == pytest.approx(expected_power)
    assert above == pytest.approx(at_edge)


# Agreement checks against Radas. Tungsten is omitted: the Mavrin 2018 polynomial
# and the shipped Radas curve differ by about a factor of two, and that offset is unresolved.
_CORONAL_SPECIES_AGAINST_RADAS = [
    (AtomicSpecies.Helium, 0.015),
    (AtomicSpecies.Lithium, 0.01),
    (AtomicSpecies.Beryllium, 0.01),
    (AtomicSpecies.Carbon, 0.01),
    (AtomicSpecies.Nitrogen, 0.005),
    (AtomicSpecies.Oxygen, 0.015),
    (AtomicSpecies.Neon, 0.005),
    (AtomicSpecies.Argon, 0.04),
    (AtomicSpecies.Krypton, 0.04),
    (AtomicSpecies.Xenon, 0.04),
]


@pytest.mark.parametrize(("species", "relative_tolerance"), _CORONAL_SPECIES_AGAINST_RADAS)
@pytest.mark.parametrize("electron_temp", [1.0, 5.0])
def test_mavrin_coronal_matches_radas(species, relative_tolerance, electron_temp, atomic_data):
    """Mavrin 2018 L_z agrees with the Radas coronal curve at 1e20 m^-3."""
    electron_density = 1.0e20
    mavrin_power = _flat_power(
        calc_impurity_radiated_power_mavrin_coronal,
        species,
        electron_density=electron_density,
        electron_temp=electron_temp,
    )
    # Flat profile, unit volume, and the concentration used by _flat_power.
    mavrin_lz = mavrin_power * 1.0e6 / (1.0e-2 * electron_density**2)
    radas_lz = atomic_data.get_coronal_Lz_interpolator(species).eval(
        electron_density=electron_density * ureg.m**-3,
        electron_temp=electron_temp * ureg.keV,
        allow_extrap=False,
    )
    assert mavrin_lz == pytest.approx(magnitude(radas_lz.to(ureg.W * ureg.m**3)), rel=relative_tolerance)


def test_mavrin_noncoronal_uses_ev_and_the_residence_parameter():
    """Carbon at 5 keV, 1e20 m^-3, and n_e tau = 0.5e20 ms/m^3.

    The 2017 fit is a polynomial in log10(T_e / eV) and log10(n_e tau / 1e19 m^-3 s).
    The expected power is L_z * n_e^2 * c * V for the flat profile used here, with the
    L_z this fit returns at that point.
    """
    te_eV = np.full_like(_RHO, 5.0e3)
    reference_density = np.full_like(_RHO, 1.0e20)
    residence_time = 0.5e-3
    reference = calc_impurity_radiated_power_mavrin_noncoronal.unitless_func(
        _RHO, te_eV, reference_density, residence_time, 1.0, AtomicSpecies.Carbon, 1.0
    )
    doubled_density = calc_impurity_radiated_power_mavrin_noncoronal.unitless_func(
        _RHO, te_eV, reference_density * 2.0, residence_time / 2.0, 1.0, AtomicSpecies.Carbon, 1.0
    )

    assert doubled_density / reference == pytest.approx(4.0)
    lz = reference * 1.0e6 / (1.0e20**2)
    assert lz == pytest.approx(2.664e-33, rel=1.0e-2)


_NONCORONAL_SPECIES_AGAINST_RADAS = [
    AtomicSpecies.Helium,
    AtomicSpecies.Lithium,
    AtomicSpecies.Beryllium,
    AtomicSpecies.Carbon,
    AtomicSpecies.Nitrogen,
    AtomicSpecies.Oxygen,
    AtomicSpecies.Neon,
    AtomicSpecies.Argon,
]


@pytest.mark.parametrize("species", _NONCORONAL_SPECIES_AGAINST_RADAS)
@pytest.mark.parametrize("electron_temp", [1.0, 5.0])
def test_mavrin_noncoronal_matches_radas(species, electron_temp, atomic_data):
    """Mavrin 2017 L_z agrees with Radas at 1e20 m^-3 and n_e tau = 0.5e20 ms/m^3."""
    electron_density = 1.0e20
    residence_time = 0.5e-3
    power = calc_impurity_radiated_power_mavrin_noncoronal.unitless_func(
        _RHO,
        np.full_like(_RHO, electron_temp * 1.0e3),
        np.full_like(_RHO, electron_density),
        residence_time,
        1.0,
        species,
        1.0,
    )
    mavrin_lz = float(power) * 1.0e6 / electron_density**2
    radas_lz = atomic_data.get_noncoronal_Lz_interpolator(species, 0.5 * ureg.n20 * ureg.ms).eval(
        electron_density=electron_density * ureg.m**-3,
        electron_temp=electron_temp * ureg.keV,
        allow_extrap=False,
    )
    assert mavrin_lz == pytest.approx(magnitude(radas_lz.to(ureg.W * ureg.m**3)), rel=0.03)


def test_post_and_jensen_selects_the_named_species():
    """Post and Jensen power for carbon scales with n_e squared and differs from oxygen."""
    carbon = _flat_power(calc_impurity_radiated_power_post_and_jensen, AtomicSpecies.Carbon, electron_density=1.0)
    carbon_doubled = _flat_power(calc_impurity_radiated_power_post_and_jensen, AtomicSpecies.Carbon, electron_density=2.0)
    oxygen = _flat_power(calc_impurity_radiated_power_post_and_jensen, AtomicSpecies.Oxygen, electron_density=1.0)

    assert np.isfinite(carbon)
    assert carbon_doubled / carbon == pytest.approx(4.0)
    assert carbon != pytest.approx(oxygen, rel=1.0e-3)


# Post and Jensen is an older coronal fit. Boron, argon, and tungsten depart from Radas
# by more than the low-Z species. Tungsten's difference is the largest, so it is omitted.
_POST_JENSEN_SPECIES_AGAINST_RADAS = [
    (AtomicSpecies.Helium, 0.15),
    (AtomicSpecies.Beryllium, 0.04),
    (AtomicSpecies.Boron, 0.5),
    (AtomicSpecies.Carbon, 0.08),
    (AtomicSpecies.Oxygen, 0.12),
    (AtomicSpecies.Argon, 0.28),
]


@pytest.mark.parametrize(("species", "relative_tolerance"), _POST_JENSEN_SPECIES_AGAINST_RADAS)
@pytest.mark.parametrize("electron_temp", [1.0, 5.0])
def test_post_and_jensen_matches_radas(species, relative_tolerance, electron_temp, atomic_data):
    """Post and Jensen L_z agrees with the Radas coronal curve at 1e20 m^-3."""
    electron_density = 1.0e20
    post_jensen_power = _flat_power(
        calc_impurity_radiated_power_post_and_jensen,
        species,
        electron_density=electron_density / 1.0e19,
        electron_temp=electron_temp,
    )
    post_jensen_lz = post_jensen_power * 1.0e6 / (1.0e-2 * electron_density**2)
    radas_lz = atomic_data.get_coronal_Lz_interpolator(species).eval(
        electron_density=electron_density * ureg.m**-3,
        electron_temp=electron_temp * ureg.keV,
        allow_extrap=False,
    )
    assert post_jensen_lz == pytest.approx(magnitude(radas_lz.to(ureg.W * ureg.m**3)), rel=relative_tolerance)
