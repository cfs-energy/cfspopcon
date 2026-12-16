"""Core radiation with a hydrogen minority in impurity_concentration."""

import numpy as np
import pytest
import xarray as xr

from cfspopcon.formulas.atomic_data import AtomicData
from cfspopcon.formulas.radiated_power import calc_impurity_radiated_power_radas
from cfspopcon.formulas.radiated_power.intrinsic_radiated_power_from_core import calc_intrinsic_radiated_power_from_core
from cfspopcon.named_options import AtomicSpecies, RadiationMethod
from cfspopcon.unit_handling import magnitude_in_units, ureg


@pytest.fixture(scope="module")
def atomic_data():
    """Atomic data from the repository's radas_dir."""
    return AtomicData()


@pytest.fixture(scope="module")
def rho():
    """Normalised radius grid."""
    return xr.DataArray(np.linspace(0.0, 1.0, 51), dims="dim_rho")


def profile(rho, centre, edge, units):
    """Parabolic profile on rho."""
    return xr.DataArray((edge + (centre - edge) * (1.0 - rho.values**2)), dims="dim_rho") * ureg(units)


def concentration(**species):
    """Impurity concentrations keyed by AtomicSpecies name."""
    return xr.DataArray(
        list(species.values()),
        coords=dict(dim_species=[AtomicSpecies[name] for name in species]),
    )


def core_radiation(atomic_data, rho, impurity_concentration):
    """P_radiation for fixed profiles and geometry."""
    return calc_intrinsic_radiated_power_from_core(
        rho=rho,
        electron_density_profile=profile(rho, 2.0e20, 0.5e20, "m^-3"),
        electron_temp_profile=profile(rho, 20.0, 0.1, "keV"),
        z_effective=1.5,
        plasma_volume=20.0 * ureg.m**3,
        major_radius=1.85 * ureg.m,
        minor_radius=0.57 * ureg.m,
        magnetic_field_on_axis=12.0 * ureg.T,
        separatrix_elongation=1.9,
        radiated_power_method=RadiationMethod.Radas,
        radiated_power_scalar=1.0,
        impurity_concentration=impurity_concentration,
        atomic_data=xr.DataArray(atomic_data),
    )


@pytest.mark.parametrize("isotope", ["Hydrogen", "Deuterium", "Tritium"])
def test_hydrogen_minority_radiates_like_the_fuel(atomic_data, rho, isotope):
    """A hydrogen minority (e.g. for RF heating) in impurity_concentration radiates like the fuel: the n_e^2 Z=1 term."""
    without = core_radiation(atomic_data, rho, concentration(Neon=1e-3))
    with_isotope = core_radiation(atomic_data, rho, concentration(Neon=1e-3, **{isotope: 0.05}))

    assert float(magnitude_in_units(with_isotope, ureg.MW)) == pytest.approx(float(magnitude_in_units(without, ureg.MW)), rel=1e-12)


def impurity_Lz_power(atomic_data, rho, impurity_concentration):
    """Summed radas L_z power of the given species, on the profiles core_radiation uses."""
    return calc_impurity_radiated_power_radas(
        rho=rho,
        electron_temp_profile=profile(rho, 20.0, 0.1, "keV"),
        electron_density_profile=profile(rho, 2.0e20, 0.5e20, "m^-3"),
        impurity_concentration=impurity_concentration,
        plasma_volume=20.0 * ureg.m**3,
        atomic_data=atomic_data,
    ).sum("dim_species")


def test_excluded_hydrogen_minority_term_is_not_negligible(atomic_data, rho):
    """The L_z a 5% hydrogen minority would add is a few percent of the rest, so the test above is not vacuous."""
    rest = core_radiation(atomic_data, rho, concentration(Neon=0.0))
    minority_Lz = impurity_Lz_power(atomic_data, rho, concentration(Hydrogen=0.05))

    assert 0.02 < float(magnitude_in_units(minority_Lz / rest, ureg.dimensionless)) < 0.03


@pytest.mark.parametrize(("species", "fraction"), [("Neon", 1e-3), ("Helium", 0.05), ("Tungsten", 1e-5)])
def test_other_impurities_still_radiate_their_full_Lz(atomic_data, rho, species, fraction):
    """Only hydrogen isotopes are excluded: another species beside a hydrogen minority adds exactly its own L_z power."""
    no_impurity = core_radiation(atomic_data, rho, concentration(Neon=0.0))
    with_minority = core_radiation(atomic_data, rho, concentration(**{species: fraction}, Hydrogen=0.05))
    species_Lz = impurity_Lz_power(atomic_data, rho, concentration(**{species: fraction}))

    added = float(magnitude_in_units(with_minority - no_impurity, ureg.MW))
    assert added == pytest.approx(float(magnitude_in_units(species_Lz, ureg.MW)), rel=1e-9)
    assert added > 0.0
