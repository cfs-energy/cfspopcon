"""Methods to run analyses configured via input files."""

from numbers import Number
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
import yaml
from pint import PintError

from .algorithm_class import Algorithm, CompositeAlgorithm, register_plugin, registry
from .helpers import convert_named_options
from .unit_handling import Quantity, default_unit, magnitude_in_units, set_default_units

_TRUE = {"true"}
_FALSE = {"false"}


def read_case(
    case: str | Path, kwargs: dict[str, str] | None = None
) -> tuple[dict[str, Any], CompositeAlgorithm | Algorithm, dict[str, Any], dict[str, Path]]:
    """Read a yaml file corresponding to a given case.

    case should be passed either as a complete filepath to an input.yaml file or to
    the parent folder of an input.yaml file.

    kwargs can be an arbitrary dictionary of key-value pairs that overwrite the config values.
    """
    case = Path(case)

    if not case.exists():
        raise FileNotFoundError(f"Could not find {case}.")

    if case.is_dir():
        case_dir = case
        input_file = case_dir / "input.yaml"
    else:
        case_dir = case.parent
        input_file = case

    with open(input_file) as file:
        repr_d = yaml.load(file, Loader=yaml.FullLoader)

    if kwargs is not None:
        repr_d.update(kwargs)

    return process_input_dictionary(repr_d, case_dir)


def process_input_dictionary(
    repr_d: dict[str, Any], case_dir: Path
) -> tuple[dict[str, Any], CompositeAlgorithm | Algorithm, dict[str, Any], dict[str, Path]]:
    """Convert an input dictionary into an processed dictionary, a CompositeAlgorithm and dictionaries defining points and plots.

    Several processing steps are applied, including;
        * The `plugins` entry is consumed: each plugin it lists is registered, so that later entries may name its algorithms and variables.
        * The `algorithms` entry is converted into a `cfspopcon.CompositeAlgorithm`. This basically gives the list of operations that we want to perform on the input data.
        * The `points` entry is stored in a separate dictionary. This gives a set of key-value pairs of 'optimal' points (for instance, giving the point with the maximum fusion power gain).
        * The `grids` entry is converted into an `xr.DataArray` storing a `np.linspace` or `np.logspace` of values which we scan over. We usually scan over `average_electron_density` and `average_electron_temp`, but there's nothing preventing you from scanning over other numerical input variables or having more than 2 dimensions which you scan over (n.b. this can get expensive!).
        * Each input variable is checked to see if its name matches one of the enumerators in `cfspopcon.named_options`. These are used to store switch values, such as `cfspopcon.named_options.ReactionType.DT` which indicates that we're interested in the DT fusion reaction.
        * Each input variable is converted into its default units. Default units are retrieved via the `cfspopcon.unit_handling.default_unit` function. This will set, for instance, the `average_electron_temp` values to have units of `keV`. A string may be a magnitude in those units, or a quantity string or fraction converted into them. A variable with null default units keeps a bare number.

    Args:
        repr_d: Dictionary to process
        case_dir: Relative paths specified in repr_d are interpreted as relative to this directory
    """
    process_plugins(repr_d)

    algorithms = repr_d.pop("algorithms", dict())
    algorithm_list: list[Algorithm | CompositeAlgorithm] = [registry[algorithm] for algorithm in algorithms]

    if len(algorithm_list) > 1:
        algorithm = CompositeAlgorithm(algorithm_list)
    elif len(algorithm_list) == 1:
        algorithm = algorithm_list[0]  # type:ignore[assignment]
    elif len(algorithm_list) == 0:
        algorithm = Algorithm.empty()  # type:ignore[assignment]

    points = repr_d.pop("points", dict())
    plots = repr_d.pop("plots", dict())

    process_grid_values(repr_d)
    process_named_options(repr_d)
    process_paths(repr_d, case_dir)
    process_paths(plots, case_dir)
    process_units(repr_d)

    return repr_d, algorithm, points, plots


def process_plugins(repr_d: dict[str, Any]) -> None:
    """Register the plugins the input file lists, so that it can name their algorithms.

    The plugins are registered in the order given, before the ``algorithms`` names are resolved and
    before the remaining keys have their units looked up, since a plugin supplies both. Note that
    registration imports the packages named: a case file from an untrusted source runs its plugins'
    module-level code.

    Args:
        repr_d: the input dictionary; the ``plugins`` entry is removed from it.

    Raises:
        ModuleNotFoundError: if a listed plugin is not importable.
    """
    plugins = repr_d.pop("plugins", [])
    if isinstance(plugins, str):
        # A single name, or one passed through read_case's kwargs override, which are always strings.
        plugins = [plugins]

    for plugin in plugins:
        try:
            register_plugin(plugin)
        except ModuleNotFoundError as exc:
            if exc.name != plugin:
                # A missing import inside the plugin is the plugin's fault, not the input file's.
                raise
            raise ModuleNotFoundError(
                f"Could not import '{plugin}', listed in the 'plugins' section of the input file. A plugin "
                "must be an importable package; note that the import name may differ from the name of the "
                "distribution providing it.",
                name=plugin,
            ) from exc


def process_grid_values(repr_d: dict[str, Any]) -> None:
    """Replace each grid spec with a DataArray of scan values.

    ``min`` and ``max`` may be magnitudes or quantity strings. They are converted to
    magnitudes in the variable's default units before ``linspace`` or ``logspace``.
    The array stays plain floats; units are attached later.

    Args:
        repr_d: input dictionary; the ``grid`` entry is removed and each scanned
            variable is written back in its place.

    Raises:
        ValueError: if a bound or ``num`` is not numeric after parsing.
        NotImplementedError: if ``spacing`` is neither ``linear`` nor ``log``.
    """
    grid_values = repr_d.pop("grid", dict())
    for key, grid_spec in grid_values.items():
        grid_spacing = grid_spec.get("spacing", "linear")
        lower = _grid_bound(grid_spec["min"], key, "min")
        upper = _grid_bound(grid_spec["max"], key, "max")
        count = _grid_count(grid_spec["num"], key)

        if grid_spacing == "linear":
            grid_vals = np.linspace(lower, upper, num=count)
        elif grid_spacing == "log":
            grid_vals = np.logspace(np.log10(lower), np.log10(upper), num=count)
        else:
            raise NotImplementedError(f"No implementation for grid with {grid_spec['spacing']} spacing.")

        repr_d[key] = xr.DataArray(grid_vals, coords={f"dim_{key}": grid_vals})


def process_named_options(repr_d: dict[str, Any]):  # type:ignore[no-untyped-def]
    """Process named options (enums), handling also list arguments."""
    for key, val in repr_d.items():
        if isinstance(val, list | tuple):
            repr_d[key] = [convert_named_options(key=key, val=v) for v in val]
        else:
            repr_d[key] = convert_named_options(key=key, val=val)


def process_paths(repr_d: dict[str, Any], case_dir: Path):  # type:ignore[no-untyped-def]
    """Process path tags, up to a maximum of one tag per input variable.

    Allowed tags are:
    * CASE_DIR: the folder that the input.yaml file is located in
    * WORKING_DIR: the current working directory that the script is being run from
    """
    path_mappings = dict(
        CASE_DIR=case_dir,
        WORKING_DIR=Path("."),
    )
    if repr_d is None:
        return

    for key, val in repr_d.items():
        if isinstance(val, str):
            for replace_key, replace_path in path_mappings.items():
                if replace_key in val:
                    path_val = Path(val.replace(replace_key, str(replace_path.absolute()))).absolute()
                    repr_d[key] = path_val
                    break


def process_units(repr_d: dict[str, Any]) -> None:
    """Attach each variable's default units.

    A string may be a magnitude in those units, or a quantity string or fraction
    converted into them. Bools and strings pint cannot parse are left alone. A
    variable whose default units are null keeps the coerced value, so a number
    does not need a unit.

    Args:
        repr_d: input dictionary updated in place.
    """
    for key, val in repr_d.items():
        unit = default_unit(key)
        prepared = _prepare_case_value(val, unit)
        if unit is not None and _is_unit_magnitude(prepared):
            repr_d[key] = set_default_units(key=key, value=prepared)
        else:
            repr_d[key] = prepared


def _coerce_literal(value: str) -> Any:
    """Turn a case-file string into a bool or number when it is one.

    Args:
        value: one scalar from a case file or a ``read_case`` string override.

    Returns:
        ``True`` or ``False``, an int when the text has neither ``"."`` nor ``"e"``,
        a float when it does, or the original string.
    """
    lowered = value.strip().lower()
    if lowered in _TRUE:
        return True
    if lowered in _FALSE:
        return False
    try:
        number = float(value)
    except ValueError:
        return value
    if any(marker in value.lower() for marker in (".", "e")):
        return number
    return int(number)


def _coerce_literals(value: Any) -> Any:
    """Coerce strings inside a scalar or list, leaving other objects untouched.

    Args:
        value: a case-file value, which may contain strings nested in a list.

    Returns:
        The value with bool and numeric strings replaced.
    """
    if isinstance(value, list):
        return [_coerce_literals(item) for item in value]
    if isinstance(value, str):
        return _coerce_literal(value)
    return value


def _prepare_case_value(value: Any, unit: str | None) -> Any:
    """Coerce literals and parse quantity strings into magnitudes.

    A ``None`` unit means the value is not a quantity, so a number or a leftover
    string is returned as-is. An empty unit is dimensionless and is still parsed.
    A string pint cannot parse is returned unchanged. A parsed quantity whose
    dimensions disagree with ``unit`` still raises.

    Args:
        value: a case-file value.
        unit: the variable's default unit, or ``None`` when it is not a quantity.

    Returns:
        A magnitude in ``unit``, or a bool, string, or other non-quantity.
    """
    value = _coerce_literals(value)
    if unit is None:
        return value
    if isinstance(value, str):
        return _quantity_magnitude(value, unit)
    if isinstance(value, list):
        return [_prepare_case_value(item, unit) for item in value]
    return value


def _quantity_magnitude(value: str, unit: str) -> Any:
    """Parse a quantity string into a Python float in ``unit``.

    Args:
        value: the case-file text, such as ``"1.85 m"`` or ``"4/3"``.
        unit: the variable's default unit.

    Returns:
        The magnitude in ``unit``, or ``value`` when pint cannot parse it.
    """
    try:
        quantity = Quantity(value)
    except (PintError, ValueError, TypeError):
        return value
    return _as_float_magnitude(magnitude_in_units(quantity, unit))


def _as_float_magnitude(value: Any) -> float:
    """Unwrap a size-1 numeric magnitude to a Python float.

    Args:
        value: a magnitude from :func:`magnitude_in_units`.

    Returns:
        The magnitude as a Python float.

    Raises:
        TypeError: if ``value`` is not numeric.
    """
    number = _real_number(value)
    if number is None:
        raise TypeError(f"Expected a numeric magnitude, got {value!r}.")
    return float(number)


def _real_number(value: Any) -> int | float | None:
    """Return a Python int or float, or ``None`` when ``value`` is not one.

    Args:
        value: a prepared case-file scalar.

    Returns:
        The number, or ``None`` for bools, strings, and other non-numbers.
    """
    if isinstance(value, np.ndarray):
        if value.size != 1 or not np.issubdtype(value.dtype, np.number):
            return None
        value = value.reshape(-1)[0].item()
    elif isinstance(value, np.generic) and isinstance(value, np.number):
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return value


def _is_unit_magnitude(value: Any) -> bool:
    """Whether ``set_default_units`` should attach units to ``value``.

    Args:
        value: a prepared case-file value.

    Returns:
        ``True`` for numbers, lists of numbers, and DataArrays. Bools and leftover
        strings stay as they are.
    """
    if isinstance(value, bool):
        return False
    if isinstance(value, xr.DataArray):
        return True
    if isinstance(value, list):
        return len(value) > 0 and all(_is_unit_magnitude(item) for item in value)
    return isinstance(value, Number)


def _grid_bound(raw: Any, key: str, bound: str) -> int | float:
    """Parse one grid bound into a magnitude in the variable's default units.

    Args:
        raw: the ``min`` or ``max`` written in the case file.
        key: the variable being scanned.
        bound: ``"min"`` or ``"max"``, used in the error.

    Returns:
        The bound as a Python int or float.

    Raises:
        ValueError: if the bound is still not numeric after parsing.
    """
    number = _real_number(_prepare_case_value(raw, default_unit(key)))
    if number is None:
        raise ValueError(f"Grid bound {bound!r} of {key!r} is {raw!r}, which is not a number in its default units.")
    return number


def _grid_count(raw: Any, key: str) -> int:
    """Parse a grid ``num`` into an int.

    Args:
        raw: the ``num`` written in the case file. A string such as ``"40"`` is an int.
        key: the variable being scanned.

    Returns:
        The number of grid points.

    Raises:
        ValueError: if ``raw`` is not an integer after literal coercion.
    """
    number = _real_number(_coerce_literals(raw))
    if isinstance(number, float) and number.is_integer():
        number = int(number)
    if not isinstance(number, int):
        raise ValueError(f"Grid 'num' of {key!r} is {raw!r}, which is not an integer.")
    return number
