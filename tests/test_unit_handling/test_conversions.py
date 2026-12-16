import numpy as np
import pytest
import xarray as xr

from cfspopcon.unit_handling import Quantity, convert_to_default_units, dimensionless_magnitude, scalar_in_units, ureg


def test_conversion_of_dimensionless():
    val = Quantity(2.0, ureg.percent)

    assert np.isclose(dimensionless_magnitude(val), 2e-2)
    assert np.isclose(convert_to_default_units(val, key="beta_total"), 2e-2)


def test_scalar_in_units():
    assert np.isclose(scalar_in_units(Quantity(2.0, ureg.MeV), ureg.keV), 2000.0)
    assert np.isclose(scalar_in_units(Quantity(np.array([2.0]), ureg.MeV), ureg.keV), 2000.0)
    assert np.isclose(scalar_in_units(xr.DataArray(2.0).pint.quantify(ureg.MeV), ureg.keV), 2000.0)
    assert isinstance(scalar_in_units(Quantity(2.0, ureg.MeV), ureg.keV), float)


def test_scalar_in_units_rejects_arrays():
    with pytest.raises(ValueError, match="size 1"):
        scalar_in_units(Quantity(np.ones(3), ureg.keV), ureg.keV)
