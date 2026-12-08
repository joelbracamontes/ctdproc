"""The '** Latitude' and '** Longitude' header lines: signed degrees, minutes and a
hemisphere letter, taken from the first scan that has a real position."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
XMLCON = Path(__file__).parent / "fixtures" / "raw" / "MIXSED2_000.xmlcon"

sys.path.insert(0, str(ROOT / "src"))

from ctdproc.cnv_writer import _start_position, format_position, write_cnv  # noqa: E402

BAD = -9.990e-29


@pytest.mark.parametrize(
    "value, hemispheres, expected",
    [
        (65.22972, "NS", "65 13.7832 N"),
        (-33.5, "NS", "-33 30.0000 S"),
        (-0.5, "NS", "-0 30.0000 S"),
        (0.5, "NS", "0 30.0000 N"),
        (0.0, "NS", "0 00.0000 N"),
        (-0.0, "NS", "0 00.0000 N"),
        (-1e-9, "NS", "0 00.0000 N"),
        (7.116666667, "NS", "7 07.0000 N"),
        (59.9999999, "NS", "60 00.0000 N"),
        (-24.6595, "EW", "-24 39.5700 W"),
        (24.6595, "EW", "24 39.5700 E"),
        (179.9999999, "EW", "180 00.0000 E"),
        (-180.0, "EW", "-180 00.0000 W"),
    ],
)
def test_format_position(value, hemispheres, expected):
    assert format_position(value, hemispheres) == expected


def _read_back(text):
    degrees, minutes, letter = text.split()
    magnitude = abs(float(degrees)) + float(minutes) / 60.0
    return (-magnitude if letter in "SW" else magnitude), float(degrees), float(minutes), letter


@pytest.mark.parametrize("hemispheres, limit", [("NS", 90.0), ("EW", 180.0)])
def test_the_text_reads_back_to_the_same_position(hemispheres, limit):
    for value in np.concatenate([np.linspace(-limit, limit, 2001), [-0.5, 0.5, 1 / 3, -1 / 3, 59.99999999]]):
        back, degrees, minutes, letter = _read_back(format_position(float(value), hemispheres))
        assert abs(back - value) <= 1e-6, value
        assert 0 <= minutes < 60
        assert letter == (hemispheres[1] if back < 0 else hemispheres[0])
        # the degrees carry the sign, apart from the zero degrees, where the letter does
        assert (degrees < 0) == (back <= -1)


def _frame(lat, lon):
    return pd.DataFrame({"latitude": lat, "longitude": lon})


def test_the_first_real_position_is_used():
    data = _frame(
        [np.nan, BAD, 95.0, 0.0, 65.1, 66.0],
        [-24.0, BAD, -24.0, 0.0, -24.5, -25.0],
    )
    assert _start_position(data, BAD) == (65.1, -24.5)


def test_both_coordinates_must_be_real_in_the_same_scan():
    data = _frame([60.0, 61.0], [np.nan, -30.0])
    assert _start_position(data, BAD) == (61.0, -30.0)


def test_a_position_of_exactly_zero_zero_is_a_missing_fix_but_zero_on_one_axis_is_not():
    assert _start_position(_frame([0.0, 10.0], [0.0, 20.0]), BAD) == (10.0, 20.0)
    assert _start_position(_frame([0.0], [20.0]), BAD) == (0.0, 20.0)
    assert _start_position(_frame([10.0], [0.0]), BAD) == (10.0, 0.0)


def test_no_real_position_gives_none():
    assert _start_position(_frame([np.nan, BAD], [np.nan, BAD]), BAD) == (None, None)
    assert _start_position(pd.DataFrame({"pressure": [1.0]}), BAD) == (None, None)


def test_a_missing_longitude_column_leaves_only_the_latitude():
    data = pd.DataFrame({"latitude": [np.nan, 50.0]})
    assert _start_position(data, BAD) == (50.0, None)


def _write(tmp_path, data):
    path = tmp_path / "cast_24hz.cnv"
    write_cnv(
        path, data, ["* Sea-Bird SBE 9 Data File:\n"], None, XMLCON, "cast.hex", "seconds: 1",
        BAD, {"pressure": 3}, "test", False,
    )
    return path.read_text(encoding="utf-8").splitlines()


def _cast(lat, lon):
    n = len(lat)
    return pd.DataFrame({
        "pressure": np.linspace(1.0, 2.0, n), "temperature": np.full(n, 10.0),
        "temperature2": np.full(n, 10.0), "conductivity": np.full(n, 3.5),
        "conductivity2": np.full(n, 3.5), "salinity": np.full(n, 35.0), "salinity2": np.full(n, 35.0),
        "latitude": lat, "longitude": lon,
    })


def test_both_position_lines_are_written(tmp_path):
    lines = _write(tmp_path, _cast([-33.5, -33.5], [-70.25, -70.25]))
    assert "** Latitude: -33 30.0000 S" in lines
    assert "** Longitude: -70 15.0000 W" in lines
    assert lines.index("** Latitude: -33 30.0000 S") < lines.index("*END*")


def test_position_lines_follow_the_start_time_line(tmp_path):
    lines = _write(tmp_path, _cast([65.0, 65.0], [-24.0, -24.0]))
    start = next(i for i, line in enumerate(lines) if line.startswith("# start_time ="))
    assert lines[start + 1].startswith("** Latitude: ")
    assert lines[start + 2].startswith("** Longitude: ")


def test_a_cast_without_a_fix_has_no_position_lines(tmp_path):
    lines = _write(tmp_path, _cast([np.nan, np.nan], [np.nan, np.nan]))
    assert not any(line.startswith(("** Latitude", "** Longitude")) for line in lines)


def test_a_cast_without_position_columns_has_no_position_lines(tmp_path):
    lines = _write(tmp_path, _cast([1.0, 1.0], [1.0, 1.0]).drop(columns=["latitude", "longitude"]))
    assert not any(line.startswith(("** Latitude", "** Longitude")) for line in lines)
