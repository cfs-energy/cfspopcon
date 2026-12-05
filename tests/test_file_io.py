"""Tests for the JSON rounding used by the point files."""

import json
import math

import numpy as np

from cfspopcon.file_io import _round_for_json


def test_round_for_json():
    """Floats round to 6 significant figures, or 7 when 6 would drop the fractional digit."""
    values = [732029.47, 100000.0, 1.0, 0.123456789, 1234567.0, -732029.47]
    text = json.dumps(_round_for_json(values))
    assert json.loads(text) == [732029.5, 100000.0, 1.0, 0.123457, 1.23457e06, -732029.5]


def test_round_for_json_nested_and_numpy():
    """Containers are walked; numpy scalars become native types; non-floats pass through."""
    tree = {
        "a": [np.float64(0.123456789), (np.int64(3), "text", None, True)],
        "b": {"c": np.float32(0.5), "d": 7},
        "e": float("nan"),
    }
    rounded = _round_for_json(tree)
    assert rounded["a"] == [0.123457, [3, "text", None, True]]
    assert rounded["b"] == {"c": 0.5, "d": 7}
    assert math.isnan(rounded["e"])
    assert type(rounded["a"][1][0]) is int
    assert type(rounded["a"][0]) is float
    json.dumps(rounded)  # must serialise without a custom encoder
