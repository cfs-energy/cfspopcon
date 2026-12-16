"""Set up the pint library for unit handling."""

import warnings
from collections.abc import Callable
from functools import wraps
from typing import Any, overload

import numpy as np
import numpy.typing as npt
import pint
import pint_xarray  # type:ignore[import-untyped]
import xarray as xr

ureg = pint_xarray.setup_registry(
    pint.UnitRegistry(
        force_ndarray_like=True,
    )
)

Quantity = ureg.Quantity
Unit = ureg.Unit

# Define custom units for density as n_19 or n_20 (used in several formulas)
# Format is "canonical_name = definition = unit_symbol = alias1 = alias2" where unit_symbol and aliases are optional
ureg.define("_1e19_per_cubic_metre = 1e19 m^-3 = 1e19 m^-3 = n19")
ureg.define("_1e20_per_cubic_metre = 1e20 m^-3 = 1e20 m^-3 = n20")

# Needed for serialization/deserialization
pint.set_application_registry(ureg)  # type:ignore[no-untyped-call]


def suppress_downcast_warning[**Params, Ret](func: Callable[Params, Ret]) -> Callable[Params, Ret]:
    """Suppresses a common warning about downcasting quantities to arrays."""

    @wraps(func)
    def wrapper(*args: Params.args, **kwargs: Params.kwargs) -> Ret:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The unit of the quantity is stripped when downcasting to ndarray.")
            return func(*args, **kwargs)

    return wrapper


@overload
def convert_units(array: xr.DataArray, units: str | pint.Unit) -> xr.DataArray: ...


@overload
def convert_units(array: pint.Quantity, units: str | pint.Unit) -> pint.Quantity: ...


def convert_units(array: xr.DataArray | pint.Quantity, units: Any) -> xr.DataArray | pint.Quantity:
    """Convert an array to specified units, handling both Quantities and xr.DataArrays."""
    if units is None:
        # Replace None with ureg.dimensionless.
        # Otherwise, convert_units(Quantity([1.0], ""), None) will fail with an AttributeError
        units = ureg.dimensionless

    if isinstance(array, xr.DataArray):
        if not hasattr(array.pint, "units") or array.pint.units is None:
            array = array.pint.quantify(ureg.dimensionless)

        return array.pint.to(units)
    elif isinstance(array, Quantity):
        return array.to(units)  # type:ignore[no-any-return]
    elif isinstance(array, float) and Quantity(1.0, units).check("[]"):
        return (array * ureg.dimensionless).to(units)
    else:
        raise NotImplementedError(f"No implementation for 'convert_units' with an array of type {type(array)} ({array})")


@overload
def magnitude(array: xr.DataArray) -> xr.DataArray: ...


@overload
def magnitude(array: pint.Quantity) -> npt.NDArray[np.float32] | float: ...


@suppress_downcast_warning
def magnitude(array: xr.DataArray | pint.Quantity) -> xr.DataArray | npt.NDArray[np.float32] | float:
    """Return the magnitude of an array, handling both Quantities and xr.DataArrays."""
    if isinstance(array, xr.DataArray):
        return array.pint.dequantify()
    elif isinstance(array, Quantity):
        return array.magnitude
    else:
        raise NotImplementedError(f"No implementation for 'magnitude' with an array of type {type(array)} ({array})")


def get_units(array: xr.DataArray | pint.Quantity) -> Any:
    """Returns the unit of an array, handling both Quantities and xr.DataArrays."""
    if isinstance(array, xr.DataArray):
        return array.pint.units
    elif isinstance(array, Quantity):
        return array.units
    else:
        raise NotImplementedError(f"No implementation for 'get_units' with an array of type {type(array)} ({array})")


@overload
def magnitude_in_units(array: xr.DataArray, units: Any) -> xr.DataArray: ...


@overload
def magnitude_in_units(array: pint.Quantity, units: Any) -> npt.NDArray[np.float32] | float: ...


def magnitude_in_units(array: xr.DataArray | pint.Quantity, units: Any) -> xr.DataArray | npt.NDArray[np.float32] | float:
    """Convert the array to the specified units and then return the magnitude."""
    return magnitude(convert_units(array, units))


def scalar_in_units(value: Quantity | xr.DataArray, units: Any) -> float:
    """Convert a scalar quantity to the given units and return its magnitude as a float."""
    return float(np.asarray(magnitude_in_units(value, units)).item())


@overload
def dimensionless_magnitude(array: xr.DataArray) -> xr.DataArray: ...


@overload
def dimensionless_magnitude(array: pint.Quantity) -> npt.NDArray[np.float32] | float: ...


def dimensionless_magnitude(array: xr.DataArray | pint.Quantity) -> xr.DataArray | npt.NDArray[np.float32] | float:
    """Converts the array to dimensionless and returns the magnitude."""
    return magnitude_in_units(array, ureg.dimensionless)
