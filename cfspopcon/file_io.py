"""Functions for saving results to file and loading those files."""

import json
import warnings
from enum import Enum
from pathlib import Path
from typing import (
    Any,
    Literal,
)

import numpy as np
import xarray as xr

from .helpers import convert_named_options
from .shaping_and_selection.point_selection import find_values_at_nearest_point
from .unit_handling import convert_to_default_units, set_default_units

ignored_keys = [
    "radas_dir",
    "atomic_data",
]


def sanitize_variable(val: xr.DataArray, key: str, coord: bool = False) -> xr.DataArray | str:
    """Strip units and Enum values from a variable so that it can be stored in a NetCDF file.

    If you set coord=True and you pass in a scalar val, val is wrapped in a length-1 array to
    circumvent an xarray issue regarding single-value coordinates.
    See https://github.com/pydata/xarray/issues/1709.
    """
    try:
        val = convert_to_default_units(val, key).pint.dequantify()
    except KeyError:
        pass

    def get_name(val: Enum | str) -> str:
        if isinstance(val, Enum):
            return val.name
        else:
            return val

    if val.dtype == object:
        try:
            if val.size == 1:
                if not coord:
                    val = get_name(val.item())  # type:ignore[assignment]
                else:
                    val = xr.DataArray([get_name(val.item())])
            else:
                val = xr.DataArray([get_name(v) for v in val.values], dims=val.dims)
        except AttributeError:
            warnings.warn(f"Cannot handle {key}. Dropping variable.", stacklevel=3)
            return "UNHANDLED"

    return val


def write_dataset_to_netcdf(
    dataset: xr.Dataset, filepath: Path, netcdf_writer: Literal["netcdf4", "scipy", "h5netcdf"] = "netcdf4"
) -> None:
    """Write a dataset to a NetCDF file."""
    serialized_dataset = dataset.copy()
    for key in ignored_keys:
        assert isinstance(key, str)  # for type-checking
        # errors="ignore" prevents drop_vars from raising a ValueError if key
        # is not in serialized_dataset. This is necessary for writing a dataset
        # that has previously been read from file (i.e. round-trip file I/O)
        serialized_dataset = serialized_dataset.drop_vars(key, errors="ignore")

    for key in serialized_dataset.keys():  # type:ignore[assignment]
        assert isinstance(key, str)
        serialized_dataset[key] = sanitize_variable(dataset[key], key)

    for key in serialized_dataset.coords:  # type:ignore[assignment]
        assert isinstance(key, str)
        serialized_dataset[key] = sanitize_variable(dataset[key], key, coord=True)

    serialized_dataset.to_netcdf(filepath, engine=netcdf_writer)


def promote_variable(val: xr.DataArray, key: str) -> Any:
    """Add back in units and Enum values that were removed by sanitize_variable."""
    try:
        val = set_default_units(val, key)
    except KeyError:
        pass

    # scipy i/o yields objects for strings while netcdf4 yields np.str_
    if val.dtype == object or val.dtype.type == np.str_:
        if val.size == 1:
            return convert_named_options(key, val.item())
        else:
            return [convert_named_options(key, v) for v in val.values]

    return val


def read_dataset_from_netcdf(filepath: Path) -> xr.Dataset:
    """Open a dataset from a NetCDF file."""
    dataset = xr.open_dataset(filepath)

    for key in dataset.keys():
        assert isinstance(key, str)
        dataset[key] = promote_variable(dataset[key], key)

    for key in dataset.coords:
        if key == "dim_species":
            dataset[key] = promote_variable(dataset[key], key="impurity")
        else:
            assert isinstance(key, str)
            dataset[key] = promote_variable(dataset[key], key)

    return dataset


def _round_float(value: float) -> float:
    """Round to 6 significant figures.

    A value whose 6-figure form has no digit after the decimal point (for example 732029.47,
    which formats as ``732029.``) keeps one more figure, so the stored value is 732029.5 rather
    than the integer 732029.
    """
    formatted = f"{value:#.6g}"
    if formatted.endswith("."):
        formatted = f"{value:#.7g}"
    return float(formatted)


def _round_for_json(value: Any) -> Any:
    """Round floats in a JSON-shaped tree so tiny numerical noise does not rewrite point files."""
    if isinstance(value, dict):
        return {key: _round_for_json(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_round_for_json(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, str | int):
        return value
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        return _round_float(float(value))
    return value


def write_point_to_file(dataset: xr.Dataset, point_key: str, point_params: dict, output_dir: Path) -> None:
    """Write the analysis values at the named points to a json file."""
    point = find_values_at_nearest_point(dataset, point_params)

    for key in point.keys():
        if key in ignored_keys:
            assert isinstance(key, str)
            point = point.drop_vars(key, errors="ignore")

    for key in point.keys():
        assert isinstance(key, str)
        point[key] = sanitize_variable(point[key], key)

    for key in point.coords:
        assert isinstance(key, str)
        point[key] = sanitize_variable(point[key], key)

    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / f"{point_key}.json", "w") as file:
        json.dump(_round_for_json(point.to_dict()), file, indent=4, sort_keys=True)
