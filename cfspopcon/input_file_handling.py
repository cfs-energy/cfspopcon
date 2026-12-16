"""Methods to run analyses configured via input files."""

import re
import warnings
from datetime import date
from numbers import Number
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
import yaml
from pint import DimensionalityError

from .algorithm_class import Algorithm, CompositeAlgorithm, register_plugin, registry
from .helpers import convert_named_options
from .unit_handling import Quantity, default_unit, get_units, magnitude_in_units, set_default_units, ureg

# The spellings yaml reads as a bool, so an override matches the same text in the file
_BOOLS = {"true": True, "yes": True, "on": True, "false": False, "no": False, "off": False}
# Null-unit variables whose values are text even when they look like a number
_TEXT_VARIABLES = {"radas_dir", "radas_version"}
# pint reads a unit on its own as one of that unit, so a quantity must start with a number
_STARTS_WITH_NUMBER = re.compile(r"[\s(+-]*(\.?\d|(inf|nan)\b)", re.IGNORECASE)
# Read without pint, which would make it dimensionless instead of in the default units
_PLAIN_FRACTION = re.compile(r"\s*([+-]?[\d.]+(?:e[+-]?\d+)?)\s*/\s*([+-]?[\d.]+(?:e[+-]?\d+)?)\s*", re.IGNORECASE)
# pint deletes commas and multiplies by any later number, so "1,850 m", "1 850 m", "3 1/2 m" and "5 m 3" would be misread.
# Only a power of ten ("3.3 10^19 m^-3") or a reciprocal unit ("3.3 1/m") may follow a number or unit.
_AMBIGUOUS_NUMBER = re.compile(
    r""",
    | [\w%)]\.?\s+ (?! 10\s*(\^|\*\*) | 1e[+-]?\d | 1\s*/[\s(]*[^\d\s.(] ) \.?\d
    | \.\d*\.                        # 1.2.3
    | [\w%)]\.?\s*\(\s*[\d.]+\s*\)  # 1.8(5)
    """,
    re.VERBOSE | re.IGNORECASE,
)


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
        * Each input variable is converted into its default units. Default units are retrieved via the `cfspopcon.unit_handling.default_unit` function. This will set, for instance, the `average_electron_temp` values to have units of `keV`. A string may be a number or fraction in those units, or a quantity string converted into them. A variable with null default units keeps a bare number.

    Args:
        repr_d: Dictionary to process
        case_dir: Relative paths specified in repr_d are interpreted as relative to this directory

    Warns:
        UserWarning: if some inputs declare their units and others rely on the default units.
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

    as_written = dict(repr_d)
    process_grid_values(repr_d)
    process_named_options(repr_d)
    process_paths(repr_d, case_dir)
    process_paths(plots, case_dir)
    process_units(repr_d)
    _warn_if_units_are_mixed(as_written)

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
        ValueError: if a bound or ``num`` is not numeric after parsing, or if a scanned variable also has a value.
        DimensionalityError: if a bound has the wrong dimensions.
        NotImplementedError: if ``spacing`` is neither ``linear`` nor ``log``.
    """
    grid_values = repr_d.pop("grid", dict())
    for key, grid_spec in grid_values.items():
        if key in repr_d:
            raise ValueError(f"{key!r} is set to {repr_d[key]!r}, but the case also scans over it in 'grid'. Use only one of them.")
        grid_spacing = grid_spec.get("spacing", "linear")
        unit = default_unit(key) or "dimensionless"
        lower, upper = (_read_value(key, grid_spec[bound], unit) for bound in ("min", "max"))
        if np.ndim(lower) or np.ndim(upper):
            raise ValueError(f"The grid 'min' and 'max' of {key!r} must each be one number.")
        count = _grid_count(grid_spec["num"], key)

        if grid_spacing == "linear":
            grid_vals = np.linspace(lower, upper, num=count)
        elif grid_spacing == "log":
            grid_vals = np.logspace(np.log10(lower), np.log10(upper), num=count)
        else:
            raise NotImplementedError(f"No implementation for grid with {grid_spec['spacing']} spacing.")

        repr_d[key] = xr.DataArray(grid_vals, coords={f"dim_{key}": grid_vals})


def process_named_options(repr_d: dict[str, Any]):  # type:ignore[no-untyped-def]
    """Process named options (enums), handling also list arguments and quantity strings in a mapping of species."""
    for key, val in repr_d.items():
        if isinstance(val, dict):
            unit = default_unit(key)
            magnitudes = {name: _read_value(f"{key}[{name}]", item, unit) for name, item in val.items()}
            repr_d[key] = convert_named_options(key=key, val=magnitudes)
        elif isinstance(val, list | tuple):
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

    A string may be a number or fraction in those units, or a quantity string
    converted into them. A variable whose default units are null keeps the coerced
    value, so a number does not need a unit.

    Args:
        repr_d: input dictionary updated in place.

    Raises:
        ValueError: if a variable with default units is given a value which is not numeric,
            or a text variable is given a value which yaml does not read as text.
        DimensionalityError: if a value has the wrong dimensions.
    """
    for key, val in repr_d.items():
        if key in _TEXT_VARIABLES:
            # yaml reads an unquoted 2026.10 as 2026.1, which cannot be undone here
            if isinstance(val, Number | date):
                raise ValueError(f"{key!r} is {val!r}, which is not text. Put quotes around it in the case file.")
            continue
        unit = default_unit(key)
        value = _read_value(key, val, unit)
        repr_d[key] = value if unit is None else set_default_units(key=key, value=value)


def _read_value(name: str, written: Any, unit: str | None) -> Any:
    """Read a case-file value as magnitudes in ``unit``.

    Args:
        name: the name to give in an error.
        written: the value in the case file.
        unit: the variable's default unit, or ``None`` when it is not a quantity.

    Returns:
        The magnitudes, or the value with its bools and numbers parsed when ``unit`` is ``None``.

    Raises:
        ValueError: if ``unit`` is given and the value is not numeric.
        DimensionalityError: if the value has the wrong dimensions.
    """
    if unit is None:
        return _parse_literals(written)
    try:
        return _magnitudes(_parse_quantities(written), unit)
    except DimensionalityError as exc:
        # pint names only the units
        raise DimensionalityError(exc.units1, exc.units2, exc.dim1, exc.dim2, extra_msg=f": {name!r} is {written!r}") from exc
    except ValueError as exc:
        raise ValueError(f"{name!r} is {written!r}, which is not a number or quantity (default units {_short_unit(unit)}): {exc}") from exc


def read_quantity(name: str, written: Any, unit: str, compatible_with: Any) -> Quantity:
    """Read one value which may declare its own units, such as a limit of a point.

    Args:
        name: the name to give in an error.
        written: a number in ``unit``, or text such as ``"25 MW"``.
        unit: the units of a number written without any.
        compatible_with: units which the quantity must be convertible to.

    Returns:
        The quantity, in the units it was written in.

    Raises:
        ValueError: if the value is not numeric.
        DimensionalityError: if the value has the wrong dimensions.
    """
    try:
        value = _parse_quantities(written)
        if not isinstance(value, Quantity) and not _is_numeric(value):
            raise ValueError(f"cannot read {value!r} as a number")
    except ValueError as exc:
        raise ValueError(f"{name!r} is {written!r}, which is not a number or quantity: {exc}") from exc

    quantity = value if isinstance(value, Quantity) else Quantity(value, unit)
    target = ureg.Unit(compatible_with)
    if not quantity.is_compatible_with(target):
        raise DimensionalityError(
            quantity.units, target, quantity.dimensionality, target.dimensionality, extra_msg=f": {name!r} is {written!r}"
        )
    return quantity


def _magnitudes(value: Any, unit: str) -> Any:
    """Convert quantities to magnitudes in ``unit``, rejecting anything which is not numeric.

    Args:
        value: a parsed value.
        unit: the variable's default unit.

    Returns:
        The magnitudes. A bare number is already in ``unit``.

    Raises:
        ValueError: if any element is not a number.
    """
    if isinstance(value, list):
        return [_magnitudes(item, unit) for item in value]
    if isinstance(value, xr.DataArray | Quantity):
        return value if get_units(value) is None else magnitude_in_units(value, unit)
    if not _is_numeric(value):
        raise ValueError(f"cannot read {value!r} as a number")
    return value


def _short_unit(unit: str) -> str:
    """Return a unit as a user would write it, such as ``keV``."""
    return f"{ureg.Unit(unit):~}" or unit


def _warn_if_units_are_mixed(as_written: dict[str, Any]) -> None:
    """Warn if some inputs declare their units while others rely on the default units.

    Dimensionless variables never count: a bare number and a percentage are both complete.

    Args:
        as_written: the input dictionary before its values and ``grid`` were converted.
    """
    grid = as_written.get("grid", dict())
    inputs = {key: val for key, val in as_written.items() if key != "grid"}
    inputs |= {key: [spec["min"], spec["max"]] for key, spec in grid.items()}

    declared, assumed = [], []
    for key, val in inputs.items():
        unit = default_unit(key)
        if unit is None or ureg.Unit(unit) == ureg.dimensionless:
            continue
        declarations = _declares_units(_parse_quantities(val))
        if True in declarations:
            declared.append(repr(key))
        if False in declarations:
            assumed.append(f"{key!r} ({_short_unit(unit)})")

    if declared and assumed:
        warnings.warn(
            f"Units are declared for {', '.join(declared)}, but default units are assumed for {', '.join(assumed)}. "
            "Declare units for every input which has them, or for none.",
            stacklevel=3,
        )


def _declares_units(value: Any) -> set[bool]:
    """Find whether the numbers in a parsed value have units, which may differ within a list."""
    if isinstance(value, list):
        return {declares for item in value for declares in _declares_units(item)}
    return {isinstance(value, xr.DataArray | Quantity) and get_units(value) is not None}


def _parse_literals(value: Any) -> Any:
    """Turn text into a bool or number when it is one, including inside a list.

    Python reads ``"2026_12"`` as 202612, so text with an underscore is left as text.

    Args:
        value: a case-file value or a ``read_case`` string override.

    Returns:
        The value with such text replaced.
    """
    if isinstance(value, list | tuple):
        return [_parse_literals(item) for item in value]
    if not isinstance(value, str) or "_" in value:
        return value
    if (lowered := value.strip().lower()) in _BOOLS:
        return _BOOLS[lowered]
    for number_type in (int, float):
        try:
            return number_type(value)
        except ValueError:
            continue
    return value


def _parse_quantities(value: Any) -> Any:
    """Turn text into numbers, fractions and quantities, including inside a list.

    Args:
        value: a case-file value.

    Returns:
        The value with its text replaced.

    Raises:
        ValueError: if pint cannot read some text, or would misread it.
    """
    value = _parse_literals(value)
    if isinstance(value, list):
        return [_parse_quantities(item) for item in value]
    if not isinstance(value, str):
        return value
    if not _STARTS_WITH_NUMBER.match(value):
        raise ValueError("it does not start with a number")
    if _AMBIGUOUS_NUMBER.search(value):
        raise ValueError("write it as one number, without commas or spaces, then its unit")
    try:
        if fraction := _PLAIN_FRACTION.fullmatch(value):
            return float(fraction[1]) / float(fraction[2])
        quantity = Quantity(value)
        return Quantity(float(quantity.magnitude), quantity.units)
    # pint rejects malformed text with a mix of error types
    except Exception as exc:
        raise ValueError(str(exc)) from exc


def _is_numeric(value: Any) -> bool:
    """Whether ``value`` is a number, or a list, range or array holding only numbers.

    Args:
        value: a prepared case-file value.

    Returns:
        ``True`` if every element is a number. A bool is not a number.
    """
    if isinstance(value, np.ndarray):
        return all(_is_numeric(item) for item in value.flat)
    if isinstance(value, list | range):
        return all(_is_numeric(item) for item in value)
    return isinstance(value, Number) and not isinstance(value, bool)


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
    number = _parse_literals(raw)
    if isinstance(number, bool) or not isinstance(number, int | float) or number % 1 != 0:
        raise ValueError(f"Grid 'num' of {key!r} is {raw!r}, which is not an integer.")
    return int(number)
