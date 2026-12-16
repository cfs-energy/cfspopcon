import numpy as np
import pytest
import xarray as xr

from cfspopcon.shaping_and_selection.point_selection import build_mask_from_dict, find_coords_of_maximum, find_values_at_nearest_point
from cfspopcon.unit_handling import DimensionalityError, magnitude_in_units, ureg


def test_find_coords(ds):
    coords = find_coords_of_maximum(ds.z3)
    assert np.isclose(ds.z3.max(), ds.isel(coords).z3)

    coords = find_coords_of_maximum(ds.z3, keep_dims="x")
    assert np.allclose(ds.z3.max(dim="y"), ds.isel(coords).z3)

    coords = find_coords_of_maximum(ds.z3, keep_dims="y")
    assert np.allclose(ds.z3.max(dim="x"), ds.isel(coords).z3)

    mask = (ds.y < 1.0) & (ds.x < 5.0)

    coords = find_coords_of_maximum(ds.z3, mask=mask)
    # z3 is x + y, so must be close to but less than 1 + 5
    assert np.isclose(ds.isel(coords).z3, 6.0, atol=0.1)


@pytest.fixture
def scan():
    major_radius = np.linspace(1.0, 2.0, num=5)
    coords = {"dim_major_radius": major_radius}
    return xr.Dataset(
        {
            "P_fusion": xr.DataArray(major_radius * 100, coords=coords) * ureg.MW,
            "greenwald_fraction": xr.DataArray(major_radius / 2, coords=coords) * ureg.dimensionless,
        }
    )


@pytest.mark.parametrize(
    ("variable", "limits", "expected"),
    [
        ("P_fusion", {"min": 110, "max": 160, "units": "MW"}, [125, 150]),
        ("P_fusion", {"min": "110", "max": "160", "units": "MW"}, [125, 150]),
        ("P_fusion", {"min": "110 MW", "max": "160000 kW"}, [125, 150]),
        ("P_fusion", {"min": "110000 kW", "max": 160, "units": "MW"}, [125, 150]),
        ("P_fusion", {"min": "160 MW"}, [175, 200]),
        ("P_fusion", {"max": "110 MW"}, [100]),
        ("greenwald_fraction", {"max": 0.7}, [100, 125]),
        ("greenwald_fraction", {"max": "70%"}, [100, 125]),
        ("greenwald_fraction", {"max": "7/10"}, [100, 125]),
    ],
)
def test_limits_may_declare_units(scan, variable, limits, expected):
    mask = build_mask_from_dict(scan, {"where": {variable: limits}})
    np.testing.assert_allclose(magnitude_in_units(scan.P_fusion, "MW")[mask.values], expected)


@pytest.mark.parametrize(
    ("request_", "error"),
    [
        ({"max": "25 m"}, DimensionalityError),
        ({"max": 25}, DimensionalityError),
        ({"max": "25 Mw"}, ValueError),
        ({"max": "lots"}, ValueError),
        ({"max": None}, ValueError),
    ],
)
def test_bad_limit_names_the_variable(scan, request_, error):
    with pytest.raises(error, match="'P_fusion' is"):
        build_mask_from_dict(scan, {"where": {"P_fusion": request_}})


@pytest.mark.parametrize(
    "request_",
    [{"value": 151, "norm": 1, "units": "MW"}, {"value": "151 MW", "norm": "1000 kW"}, {"value": "151000 kW"}],
)
def test_nearest_to_may_declare_units(scan, request_):
    point = find_values_at_nearest_point(scan, {"nearest_to": {"P_fusion": request_}})
    assert magnitude_in_units(point.P_fusion, "MW").item() == pytest.approx(150)


@pytest.mark.parametrize("request_", [{"value": 1.6, "units": "m"}, {"value": "1.6 m"}, {"value": "160 cm"}])
def test_interp_to_may_declare_units(scan, request_):
    point = find_values_at_nearest_point(scan, {"interp_to": {"major_radius": request_}})
    assert magnitude_in_units(point.P_fusion, "MW").item() == pytest.approx(160)
