"""Offline tests of the output files: plain decimal numbers. Every value here is invented."""

import json
import re

import numpy as np
import pandas as pd
import pytest

from pension_vs_etf import archive, output

EXPONENT = re.compile(r"\d[eE][-+]?\d")


@pytest.mark.parametrize("value, text", [
    (1e-05, "0.00001"), (30000.0, "30000"), (0.5, "0.5"), (-2.4e-05, "-0.000024"),
    (1e17, "100000000000000000"), (0.0, "0"), (float("nan"), ""),
])
def test_numbers_have_no_exponent(value, text):
    assert output.format_number(value) == text


def test_numbers_read_back_exactly():
    rng = np.random.default_rng(1)
    values = np.concatenate([rng.normal(size=500) * 10.0 ** rng.integers(-20, 20, size=500),
                             [5e-324, 1.7976931348623157e308, -6e-06]])
    for value in values:
        text = output.format_number(float(value))
        assert not EXPONENT.search(text)
        assert float(text) == value


def test_a_csv_has_no_exponent(tmp_path):
    frame = pd.DataFrame({"share": [2.4e-05, 0.5, np.nan], "year": [1, 2, 3],
                          "ral": [30000.0, 40000.0, 50000.0]})
    path = output.write_csv(frame, tmp_path / "x" / "table.csv", index=False)
    text = path.read_text()
    assert not EXPONENT.search(text)
    assert text.splitlines() == ["share,year,ral", "0.000024,1,30000", "0.5,2,40000", ",3,50000"]
    assert pd.read_csv(path)["share"].iloc[0] == 2.4e-05


def test_the_archive_reader_accepts_exponents(tmp_path):
    # market-historical-data writes Python repr floats, which use exponents for tiny values.
    path = tmp_path / "SERIES.csv"
    path.write_text("date,level\n2024-02-28,0.0001\n2024-02-29,6e-06\n2024-03-01,-2.1e-19\n")
    series = archive.read_series(path)
    assert series.tolist() == [0.0001, 6e-06, -2.1e-19]


@pytest.mark.parametrize("value, text", [(0.0015, "0.15"), (0.0017, "0.17"), (0.002, "0.2"),
                                         (0.0, "0"), (0.01, "1")])
def test_percentages_have_no_rounding_noise(value, text):
    assert output.percent(value) == text


def test_json_has_plain_numbers_and_the_layout_of_json_dumps():
    value = {"ter": 0.00005, "ral": [30000.0, 40000.0], "years": 30, "nested": {"on": True,
             "none": None, "name": "base", "empty": [], "map": {}}, "big": 1e17}
    text = output.json_text(value)
    assert not EXPONENT.search(text)
    assert json.loads(text) == value
    plain = json.loads(text, parse_float=str)
    assert plain["ter"] == "0.00005" and plain["ral"] == [30000, 40000]  # no ".0"
    integral = {"a": [1, 2], "b": {"c": "d"}, "e": [], "f": {}}
    assert output.json_text(integral) == json.dumps(integral, indent=2)
    with pytest.raises(ValueError):
        output.json_text({"x": float("inf")})
