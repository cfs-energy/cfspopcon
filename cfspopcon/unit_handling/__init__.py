"""Uses pint and xarray to enable unit-handling over multi-dimensional arrays."""

import xarray as xr
from pint import DimensionalityError, UndefinedUnitError, UnitStrippedWarning

from .decorator import wraps_ufunc
from .default_units import (
    convert_to_default_units,
    default_unit,
    extend_default_units_map,
    magnitude_in_default_units,
    read_default_units_from_file,
    set_default_units,
)
from .setup_unit_handling import (
    Quantity,
    Unit,
    convert_units,
    dimensionless_magnitude,
    get_units,
    magnitude,
    magnitude_in_units,
    scalar_in_units,
    ureg,
)

Unitfull = Quantity | xr.DataArray

__all__ = [
    "DimensionalityError",
    "Quantity",
    "UndefinedUnitError",
    "Unit",
    "UnitStrippedWarning",
    "Unitfull",
    "convert_to_default_units",
    "convert_units",
    "default_unit",
    "dimensionless_magnitude",
    "extend_default_units_map",
    "get_units",
    "magnitude",
    "magnitude_in_default_units",
    "magnitude_in_units",
    "read_default_units_from_file",
    "scalar_in_units",
    "set_default_units",
    "ureg",
    "wraps_ufunc",
]
