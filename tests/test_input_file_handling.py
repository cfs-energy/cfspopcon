import warnings
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from cfspopcon.algorithm_class import Algorithm, CompositeAlgorithm
from cfspopcon.input_file_handling import process_input_dictionary, read_case
from cfspopcon.named_options import AtomicSpecies
from cfspopcon.unit_handling import DimensionalityError, Quantity, default_unit, get_units, magnitude, magnitude_in_units, set_default_units


@pytest.fixture
def test_dict():
    return dict(Q=1.0)


@pytest.fixture
def case_dir():
    return Path(".").absolute()


def test_blank_dictionary(test_dict, case_dir):
    process_input_dictionary(test_dict, case_dir)


def test_blank_file(test_dict, tmp_path):
    with open(tmp_path / "input.yaml", "w") as file:
        yaml.dump(test_dict, file)

    read_case(tmp_path)


def test_blank_file_with_another_suffix(test_dict, tmp_path):
    with open(tmp_path / "another.filetype", "w") as file:
        yaml.dump(test_dict, file)

    read_case(tmp_path / "another.filetype")


def test_algorithm_read_single_from_input_file(case_dir):
    test_dict = dict(algorithms=["read_atomic_data"])

    repr_d, algorithm, points, plots = process_input_dictionary(test_dict, case_dir)

    assert isinstance(algorithm, Algorithm)


def test_algorithm_read_multiple_from_input_file(case_dir):
    test_dict = dict(algorithms=["read_atomic_data", "set_up_impurity_concentration_array"])

    repr_d, algorithm, points, plots = process_input_dictionary(test_dict, case_dir)

    assert isinstance(algorithm, CompositeAlgorithm)


def test_read_example_input_file():
    example_case = Path(__file__).parents[1] / "example_cases" / "SPARC_PRD" / "input.yaml"

    read_case(example_case)


def _read(values, case_dir):
    read, _, _, _ = process_input_dictionary(values, case_dir)
    return read


def _assert_same_quantity(actual, expected):
    assert get_units(actual) == get_units(expected)
    np.testing.assert_allclose(np.asarray(magnitude(actual), dtype=float), np.asarray(magnitude(expected), dtype=float))


def test_quantity_string_matches_bare_magnitude_and_adds(case_dir):
    """A length written with a unit equals the bare magnitude and adds to another length."""
    from_text = _read({"major_radius": "1.85 m"}, case_dir)["major_radius"]
    from_number = _read({"major_radius": 1.85}, case_dir)["major_radius"]

    assert np.issubdtype(np.asarray(magnitude(from_text)).dtype, np.number)
    _assert_same_quantity(from_text, from_number)
    added = from_text + Quantity(0.15, "meter")
    np.testing.assert_allclose(np.asarray(magnitude(added), dtype=float), 2.0)


def test_string_override_is_a_magnitude_not_text(tmp_path):
    """A ``-d`` style string is parsed as a magnitude in the default unit."""
    (tmp_path / "input.yaml").write_text("major_radius: 1.0\n")

    read, _, _, _ = read_case(tmp_path, kwargs={"major_radius": "1.85"})
    bare = _read({"major_radius": 1.85}, tmp_path)["major_radius"]

    assert np.issubdtype(np.asarray(magnitude(read["major_radius"])).dtype, np.number)
    _assert_same_quantity(read["major_radius"], bare)


@pytest.mark.parametrize(
    ("key", "text", "bare"),
    [
        ("plasma_current", "1.0 MA", 1.0e6),
        ("separatrix_electron_density", "3.3e19/m^3", 3.3),
        ("reference_ne_tau", "0.5 ms n20", 5e16),
        ("power_crossing_separatrix", "5.5MW", 5.5),
        ("target_electron_temp", "2.34eV", 2.34),
        ("target_angle_of_incidence", "3 degree", 3),
        ("average_ion_mass", "2.0 amu", 2.0),
        ("fraction_of_P_SOL_to_divertor", "4/3", 4 / 3),
        ("fraction_of_P_SOL_to_divertor", "2/3", 2 / 3),
        ("major_radius", "4/3", 4 / 3),
        ("major_radius", "4/3 m", 4 / 3),
        ("major_radius", ".5 m", 0.5),
        ("major_radius", "(1 + 0.5) m", 1.5),
        ("major_radius", "-1.85 m", -1.85),
        ("major_radius", "inf m", float("inf")),
    ],
)
def test_quantity_strings_match_bare_magnitudes(case_dir, key, text, bare):
    from_text = _read({key: text}, case_dir)[key]
    from_number = _read({key: bare}, case_dir)[key]
    _assert_same_quantity(from_text, from_number)


def test_quantity_string_list_matches_bare_magnitudes(case_dir):
    from_text = _read({"major_radius": ["1.85 m", "2.0 m"]}, case_dir)["major_radius"]
    from_number = _read({"major_radius": [1.85, 2.0]}, case_dir)["major_radius"]
    _assert_same_quantity(from_text, from_number)


@pytest.mark.parametrize(
    "values",
    [
        {"major_radius": "5.5MW"},
        {"major_radius": "50%"},
        {"major_radius": ["1.85 m", "5.5MW"]},
        {"major_radius": Quantity(1.0, "s")},
        {"grid": {"major_radius": {"min": "5.5MW", "max": "2.0 m", "num": 3}}},
    ],
    ids=repr,
)
def test_wrong_dimensions_raise_and_name_the_variable(case_dir, values):
    with pytest.raises(DimensionalityError, match="'major_radius' is"):
        _read(values, case_dir)


@pytest.mark.parametrize(
    ("spacing", "key", "text_min", "text_max", "bare_min", "bare_max"),
    [
        ("linear", "major_radius", "0.4 m", "1.2 m", 0.4, 1.2),
        ("log", "average_electron_density", "1e19/m^3", "1e20/m^3", 1.0, 10.0),
    ],
)
def test_grid_quantity_strings_match_bare_magnitudes(case_dir, spacing, key, text_min, text_max, bare_min, bare_max):
    from_text = _read(
        {"grid": {key: {"min": text_min, "max": text_max, "num": "5", "spacing": spacing}}},
        case_dir,
    )[key]
    from_number = _read(
        {"grid": {key: {"min": bare_min, "max": bare_max, "num": 5, "spacing": spacing}}},
        case_dir,
    )[key]

    assert isinstance(from_text, xr.DataArray)
    _assert_same_quantity(from_text, from_number)


def test_null_unit_number_is_kept(case_dir):
    """A number on a null-unit variable is returned unchanged and does not raise."""
    assert _read({"atomic_data": 3}, case_dir)["atomic_data"] == 3
    assert _read({"atomic_data": 1.5}, case_dir)["atomic_data"] == 1.5
    assert _read({"atomic_data": [1.0, 0.05]}, case_dir)["atomic_data"] == [1.0, 0.05]

    coerced_int = _read({"atomic_data": "40"}, case_dir)["atomic_data"]
    assert coerced_int == 40
    assert isinstance(coerced_int, int)

    coerced_float = _read({"atomic_data": "1.0"}, case_dir)["atomic_data"]
    assert coerced_float == 1.0
    assert isinstance(coerced_float, float)

    assert _read({"atomic_data": "inf"}, case_dir)["atomic_data"] == float("inf")

    assert _read({"atomic_data": " true "}, case_dir)["atomic_data"] is True
    assert _read({"atomic_data": "FALSE"}, case_dir)["atomic_data"] is False


@pytest.mark.parametrize(
    "value",
    [
        "SPARC",
        "1.85 foo",
        "",
        "1,85",
        "1,85 m",
        "1,850 m",
        "1/0",
        "(1 m",
        "m",
        "-m",
        "(m)",
        "nanometer",
        "n20",
        "true",
        True,
        None,
        ["1.85 m", "2 foo"],
        ["1,85 m", "2 m"],
        [1.0, True],
        [1.0, None],
        np.array([True]),
        np.array(["1.85 m"]),
    ],
    ids=repr,
)
def test_non_numeric_value_on_a_variable_with_units_raises(case_dir, value):
    with pytest.raises(ValueError, match="'major_radius' is"):
        _read({"major_radius": value}, case_dir)


@pytest.mark.parametrize(
    ("key", "text"),
    [
        ("atomic_data", "SPARC"),
        ("atomic_data", "2026_12"),
        ("radas_dir", "2026_12"),
        ("radas_dir", "12345"),
        ("radas_dir", "nan"),
        ("radas_version", "2026.12"),
    ],
)
def test_text_is_kept_on_a_null_unit_variable(case_dir, key, text):
    assert _read({key: text}, case_dir)[key] == text


@pytest.mark.parametrize(
    ("values", "declared", "assumed"),
    [
        ({"major_radius": "1.85 m", "minor_radius": 0.5}, "major_radius", "minor_radius"),
        ({"major_radius": "1.85 m", "minor_radius": "0.5"}, "major_radius", "minor_radius"),
        ({"major_radius": "1.85 m", "minor_radius": "1/2"}, "major_radius", "minor_radius"),
        ({"major_radius": ["1.85 m", 2.0]}, "major_radius", "major_radius"),
        ({"major_radius": "1.85 m", "target_angle_of_incidence": 3}, "major_radius", "target_angle_of_incidence"),
        ({"major_radius": Quantity(1.85, "m"), "minor_radius": 0.5}, "major_radius", "minor_radius"),
        ({"major_radius": "1.85 m", "grid": {"minor_radius": {"min": 0.4, "max": 0.6, "num": 3}}}, "major_radius", "minor_radius"),
        ({"major_radius": 1.85, "grid": {"minor_radius": {"min": "0.4 m", "max": "0.6 m", "num": 3}}}, "minor_radius", "major_radius"),
    ],
    ids=repr,
)
def test_mixing_declared_and_default_units_warns(case_dir, values, declared, assumed):
    with pytest.warns(UserWarning, match=rf"declared for '{declared}', but default units are assumed for '{assumed}' \("):
        _read(values, case_dir)


@pytest.mark.parametrize(
    "values",
    [
        {"major_radius": 1.85, "minor_radius": "0.5", "grid": {"average_electron_temp": {"min": 5, "max": 20, "num": 3}}},
        {"major_radius": "1.85 m", "grid": {"average_electron_temp": {"min": "5 keV", "max": "20 keV", "num": 3}}},
        {"major_radius": "1.85 m", "elongation_psi95": 1.6, "fraction_of_P_SOL_to_divertor": "2/3"},
        {"major_radius": 1.85, "fraction_of_P_SOL_to_divertor": "60%", "impurity_concentration": {"Tungsten": "0.1 percent"}},
        {"major_radius": "1.85 m", "atomic_data": 3, "core_impurity_species": "Nitrogen", "impurity_concentration": {"Tungsten": 1.5e-5}},
    ],
    ids=["all default", "all declared", "dimensionless", "dimensionless percentage", "null units"],
)
def test_consistent_units_do_not_warn(case_dir, values):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _read(values, case_dir)


def test_override_without_units_warns_when_the_case_declares_them(tmp_path):
    (tmp_path / "input.yaml").write_text("major_radius: 1.85 m\nminor_radius: 0.5 m\n")

    with pytest.warns(UserWarning, match="default units are assumed for 'minor_radius'"):
        read_case(tmp_path, kwargs={"minor_radius": "0.6"})


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (np.array([1.0, 2.0]), [1.0, 2.0]),
        (np.array(1.85), 1.85),
        (range(1, 3), [1.0, 2.0]),
        ([], []),
        (Quantity(185.0, "cm"), 1.85),
        (Quantity(np.array([185.0, 200.0]), "cm"), [1.85, 2.0]),
    ],
    ids=repr,
)
def test_python_values_are_put_in_default_units(case_dir, value, expected):
    """Callers of ``process_input_dictionary`` may pass arrays and quantities, which yaml cannot hold."""
    _assert_same_quantity(_read({"major_radius": value}, case_dir)["major_radius"], Quantity(np.array(expected), "meter"))


@pytest.mark.parametrize("key", ["impurity_concentration", "intrinsic_impurity_concentration"])
def test_quantity_strings_in_impurity_concentration_match_bare_magnitudes(case_dir, key):
    from_text = _read({key: {"Tungsten": "0.1 percent", "Helium": "1/50", "Oxygen": "3e-3", "Xenon": 1e-5}}, case_dir)[key]
    from_number = _read({key: {"Tungsten": 1e-3, "Helium": 0.02, "Oxygen": 3e-3, "Xenon": 1e-5}}, case_dir)[key]

    assert from_text.dim_species.equals(from_number.dim_species)
    _assert_same_quantity(from_text, from_number)


def test_arrays_in_impurity_concentration_are_kept(case_dir):
    scan = xr.DataArray([1e-5, 2e-5], dims="scan")
    read = _read({"impurity_concentration": {"Tungsten": scan, "Helium": 0.02}}, case_dir)["impurity_concentration"]
    np.testing.assert_allclose(magnitude(read).sel(dim_species=AtomicSpecies.Tungsten), scan)


@pytest.mark.parametrize("value", ["lots", "percent", "0,1 percent", True, None], ids=repr)
def test_bad_impurity_concentration_names_the_species(case_dir, value):
    with pytest.raises(ValueError, match=r"'impurity_concentration\[Tungsten\]' is"):
        _read({"impurity_concentration": {"Tungsten": value}}, case_dir)


def test_impurity_concentration_with_wrong_dimensions_names_the_species(case_dir):
    with pytest.raises(DimensionalityError, match=r"'impurity_concentration\[Tungsten\]' is"):
        _read({"impurity_concentration": {"Tungsten": "1 m"}}, case_dir)


@pytest.mark.parametrize("bound", ["not-a-length", "m", "1,5 m", "1/0"])
def test_bad_grid_bound_names_the_variable(case_dir, bound):
    with pytest.raises(ValueError, match="major_radius"):
        _read({"grid": {"major_radius": {"min": bound, "max": 1.2, "num": 3}}}, case_dir)


def test_bad_grid_count_names_the_variable(case_dir):
    with pytest.raises(ValueError, match="major_radius"):
        _read({"grid": {"major_radius": {"min": 0.4, "max": 1.2, "num": "many"}}}, case_dir)


def test_paths_and_named_options_are_unchanged(case_dir):
    read = _read(
        {"radas_dir": "WORKING_DIR/radas_dir", "core_impurity_species": "Nitrogen"},
        case_dir,
    )
    assert isinstance(read["radas_dir"], Path)
    assert read["radas_dir"].name == "radas_dir"
    assert read["core_impurity_species"] is AtomicSpecies.Nitrogen


def test_set_default_units_still_rejects_a_null_unit_number():
    """NetCDF reload still treats stored values as magnitudes and rejects a null unit."""
    with pytest.raises(RuntimeError, match="numeric types should carry units"):
        set_default_units(1.0, "atomic_data")


@pytest.mark.parametrize(
    ("key", "text", "expected"),
    [
        ("troyon_max_beta", "0.03 dimensionless", 3.0),
        ("troyon_max_beta", "5 MW/(100 MW)", 5.0),
        ("average_electron_density", "3.3 10^19 m^-3", 3.3),
        ("average_electron_density", "3.3 10**19 m^-3", 3.3),
        ("average_electron_density", "3.3 1e19 m^-3", 3.3),
        ("average_electron_density", "3.3e19 1/m^3", 3.3),
        ("average_electron_density", "3.3e19 1 / meter ** 3", 3.3),
        ("average_electron_density", "3.3e19 1/(m^2 m)", 3.3),
        ("major_radius", "1.85 (m)", 1.85),
        ("major_radius", "1.85 m^ 1", 1.85),
        ("major_radius", "1.85 m^2 1/m", 1.85),
        ("major_radius", "(1.5 + 0.35) m", 1.85),
    ],
)
def test_declared_units_are_converted(case_dir, key, text, expected):
    assert magnitude_in_units(_read({key: text}, case_dir)[key], default_unit(key)) == pytest.approx(expected)


@pytest.mark.parametrize(
    "text",
    [
        "1 850 m",
        "1.85  000",
        "3 1/2 m",
        "3 1/(2) m",
        "1.8 5 m",
        "1. 85 m",
        "1 .85 m",
        "1..85 m",
        "1.2.3 m",
        "1.8(5) m",
        "5 m 3",
        "5 m .3",
        "5 m (3)",
        "1 / m ** -1 2",
    ],
)
def test_misreadable_text_raises(case_dir, text):
    with pytest.raises(ValueError, match="'major_radius'"):
        _read({"major_radius": text}, case_dir)


@pytest.mark.parametrize(("text", "reason"), [("10 kev", "'kev' is not defined"), ("10 keV m3", "'m3' is not defined")])
def test_unknown_unit_is_named(case_dir, text, reason):
    with pytest.raises(ValueError, match=rf"'average_electron_temp'.*default units keV.*{reason}"):
        _read({"average_electron_temp": text}, case_dir)


@pytest.mark.parametrize(("text", "expected"), [("no", False), ("off", False), ("yes", True), ("False", False)])
def test_bool_override_matches_yaml(tmp_path, text, expected):
    (tmp_path / "input.yaml").write_text("major_radius: 1.85")
    repr_d, *_ = read_case(tmp_path, {"two_point_model_error_nonconverged_error": text})
    assert repr_d["two_point_model_error_nonconverged_error"] is expected


def test_adjacent_numbers_raise_on_a_dimensionless_variable(case_dir):
    with pytest.raises(ValueError, match="'elongation_psi95'.*as one number"):
        _read({"elongation_psi95": "1.8 5"}, case_dir)


@pytest.mark.parametrize("key", ["radas_dir", "radas_version"])
@pytest.mark.parametrize("written", ["2026.10", "12345", "2026-10-12", "no"])
def test_unquoted_text_variable_asks_for_quotes(tmp_path, key, written):
    (tmp_path / "input.yaml").write_text(f"{key}: {written}")
    with pytest.raises(ValueError, match=f"{key!r} is .*quotes"):
        read_case(tmp_path)

    (tmp_path / "input.yaml").write_text(f"{key}: '{written}'")
    assert read_case(tmp_path)[0][key] == written


def test_overriding_a_scanned_variable_raises(tmp_path):
    (tmp_path / "input.yaml").write_text("minor_radius: 0.5\ngrid: {major_radius: {min: 1, max: 2, num: 3}}")
    with pytest.raises(ValueError, match="'major_radius' is set to '1.9'.*'grid'"):
        read_case(tmp_path, {"major_radius": "1.9", "minor_radius": "0.6"})

    repr_d, *_ = read_case(tmp_path, {"minor_radius": "0.6"})
    assert magnitude(repr_d["minor_radius"]) == pytest.approx(0.6)


def test_value_for_a_scanned_variable_raises(case_dir):
    with pytest.raises(ValueError, match="'major_radius' is set to 1.85.*'grid'"):
        _read({"major_radius": 1.85, "grid": {"major_radius": {"min": 1, "max": 2, "num": 3}}}, case_dir)


@pytest.mark.parametrize("key", ["impurity_concentration", "intrinsic_impurity_concentration"])
@pytest.mark.parametrize("value", [1e-5, "1e-5", [1e-5]], ids=repr)
def test_impurity_concentration_without_species_raises(case_dir, key, value):
    with pytest.raises(ValueError, match=f"'{key}' is .*each species"):
        _read({key: value}, case_dir)
