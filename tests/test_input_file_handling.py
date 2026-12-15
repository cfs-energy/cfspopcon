from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from cfspopcon.algorithm_class import Algorithm, CompositeAlgorithm
from cfspopcon.input_file_handling import process_input_dictionary, read_case
from cfspopcon.named_options import AtomicSpecies
from cfspopcon.unit_handling import DimensionalityError, Quantity, get_units, magnitude, set_default_units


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


def test_mismatched_quantity_string_raises(case_dir):
    with pytest.raises(DimensionalityError):
        _read({"major_radius": "5.5MW"}, case_dir)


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


def test_unparseable_string_stays_a_string(case_dir):
    assert _read({"major_radius": "SPARC"}, case_dir)["major_radius"] == "SPARC"


def test_bad_grid_bound_names_the_variable(case_dir):
    with pytest.raises(ValueError, match="major_radius"):
        _read({"grid": {"major_radius": {"min": "not-a-length", "max": 1.2, "num": 3}}}, case_dir)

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
