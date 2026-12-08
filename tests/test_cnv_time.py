"""Time information in the .cnv files: the 'timeS' elapsed-seconds column next to
'timeJ', and the start time of every clock that the raw hex header records."""

import datetime
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
FIXTURES = Path(__file__).parent / "fixtures"
RAW_DIR = FIXTURES / "raw"
XMLCON = RAW_DIR / "MIXSED2_000.xmlcon"

sys.path.insert(0, str(ROOT / "src"))

from ctdproc.cnv_writer import format_clock, write_cnv  # noqa: E402
from ctdproc.utilities import extract_header_times  # noqa: E402

BAD = -9.990e-29
HEAD = [
    "* System UpLoad Time = Jul 09 2026 18:59:44\n",
    "* NMEA UTC (Time) = Jul 09 2026  18:59:39\n",
    "* System UTC = Jul 09 2026 18:59:44\n",
]
OUTPUTS = ("MIXSED2_000_24hz.cnv", "MIXSED2_000_24scans.cnv", "downMIXSED2_000_1dbar.cnv")


def test_clock_times_are_read_from_the_hex_header():
    times = extract_header_times(HEAD)
    assert list(times) == ["system_upload", "nmea_utc", "system_utc"]
    assert times["nmea_utc"] == datetime.datetime(2026, 7, 9, 18, 59, 39)
    assert times["system_utc"] - times["nmea_utc"] == datetime.timedelta(seconds=5)


def test_a_missing_or_unreadable_clock_is_left_out():
    head = ["* System UTC = Jul 09 2026 18:59:44\n", "* NMEA UTC (Time) = not a time\n", "* Ship: X\n"]
    assert list(extract_header_times(head)) == ["system_utc"]
    assert extract_header_times([]) == {}


def test_the_first_occurrence_of_a_clock_wins():
    head = ["* System UTC = Jul 09 2026 18:59:44\n", "* System UTC = Jul 10 2026 01:00:00\n"]
    assert extract_header_times(head)["system_utc"] == datetime.datetime(2026, 7, 9, 18, 59, 44)


def test_format_clock_uses_english_month_names():
    assert format_clock(datetime.datetime(2026, 3, 5, 1, 2, 3)) == "Mar 05 2026 01:02:03"
    assert format_clock(datetime.datetime(2026, 12, 31, 23, 59, 59)) == "Dec 31 2026 23:59:59"


def _cast(n=5, with_time_j=True, with_elapsed=True):
    frame = pd.DataFrame({
        "pressure": np.linspace(1.0, 2.0, n), "temperature": np.full(n, 10.0),
        "temperature2": np.full(n, 10.0), "conductivity": np.full(n, 3.5),
        "conductivity2": np.full(n, 3.5), "salinity": np.full(n, 35.0), "salinity2": np.full(n, 35.0),
    })
    if with_time_j:
        frame["timeJ"] = 190.79 + np.arange(n) / 24 / 86400
    if with_elapsed:
        frame["elapsed_time"] = np.arange(n) / 24
    return frame


def _write(tmp_path, data, ref_time="NMEA UTC (Time)", head=HEAD, convert_optional=False):
    path = tmp_path / "cast.cnv"
    write_cnv(path, data, head, ref_time, XMLCON, "cast.hex", "seconds: 1", BAD,
              {"pressure": 3, "elapsed_time": 3}, "test", convert_optional)
    lines = path.read_text(encoding="utf-8").splitlines()
    end = lines.index("*END*")
    return lines[:end], lines[end + 1:]


def _names(header):
    return [line.split("=", 1)[1].split(":", 1)[0].strip() for line in header if line.startswith("# name ")]


def test_time_s_is_written_after_time_j_and_named_like_sea_bird(tmp_path):
    header, rows = _write(tmp_path, _cast())
    assert _names(header)[-2:] == ["timeJ", "timeS"]
    assert "# name 8 = timeS: Time, Elapsed [seconds]" in header
    time_s = [float(row.split()[-1]) for row in rows]
    assert time_s == pytest.approx([0.0, 0.042, 0.083, 0.125, 0.167])


def test_time_s_does_not_need_a_clock(tmp_path):
    header, _ = _write(tmp_path, _cast(with_time_j=False), ref_time=None)
    assert _names(header)[-1] == "timeS"
    assert "timeJ" not in _names(header)


def test_no_elapsed_time_means_no_time_s(tmp_path):
    header, _ = _write(tmp_path, _cast(with_elapsed=False))
    assert "timeS" not in _names(header)


def test_time_s_comes_before_the_scan_count_of_a_binned_file(tmp_path):
    data = _cast()
    data["nbin"] = 24.0
    header, _ = _write(tmp_path, data)
    assert _names(header)[-3:] == ["timeJ", "timeS", "nbin"]


def test_elapsed_time_is_not_written_twice_with_the_optional_columns(tmp_path):
    data = _cast()
    data["oxygen"] = 5.0
    header, rows = _write(tmp_path, data, convert_optional=True)
    names = _names(header)
    assert names.count("timeS") == 1 and "elapsed_time" not in names
    assert all(len(row.split()) == len(names) for row in rows)


def test_header_names_the_clock_and_lists_every_clock(tmp_path):
    header, _ = _write(tmp_path, _cast())
    assert "# start_time = Jul 09 2026 18:59:39" in header
    assert "# time_ref = NMEA UTC (Time)" in header
    assert "# cast_start_system_upload = Jul 09 2026 18:59:44" in header
    assert "# cast_start_nmea_utc = Jul 09 2026 18:59:39" in header
    assert "# cast_start_system_utc = Jul 09 2026 18:59:44" in header


def test_start_time_is_written_with_single_spaces(tmp_path):
    header, _ = _write(tmp_path, _cast())
    line = next(line for line in header if line.startswith("# start_time ="))
    assert "  " not in line
    assert datetime.datetime.strptime(line.split("=", 1)[1].strip(), "%b %d %Y %H:%M:%S")


def test_only_one_header_line_starts_with_start_time(tmp_path):
    """Some readers take the last line that starts with '# start_time' as the start time."""
    header, _ = _write(tmp_path, _cast())
    assert sum(line.startswith("# start_time") for line in header) == 1


def test_no_clock_lines_when_the_header_has_no_clock(tmp_path):
    header, _ = _write(tmp_path, _cast(), ref_time=None, head=["* Ship: X\n"])
    assert not any(line.startswith(("# time_ref", "# cast_start")) for line in header)


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    from ctdproc.main import CTD_process

    out_dir = tmp_path_factory.mktemp("time")
    cfg = (FIXTURES / "config.yaml").read_text().replace("\r\n", "\n")
    cfg = cfg.replace("__RAW_DIR__", RAW_DIR.resolve().as_posix()).replace("__OUT_DIR__", out_dir.resolve().as_posix())
    (out_dir / "config.yaml").write_text(cfg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        CTD_process(str(out_dir / "config.yaml"))
    return out_dir


def _read(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    end = lines.index("*END*")
    names = _names(lines[:end])
    data = pd.read_csv(path, sep=r"\s+", header=None, names=names, skiprows=end + 1)
    return data, lines[:end]


def test_time_s_and_time_j_describe_the_same_instants(full_run):
    for name in OUTPUTS:
        data, _ = _read(full_run / name)
        assert {"timeJ", "timeS"} <= set(data.columns), name
        by_j = (data["timeJ"] - data["timeJ"].iloc[0]) * 86400
        by_s = data["timeS"] - data["timeS"].iloc[0]
        np.testing.assert_allclose(by_j, by_s, atol=0.01, err_msg=name)


def test_time_s_of_the_24_hz_file_counts_from_the_first_scan(full_run):
    data, _ = _read(full_run / "MIXSED2_000_24hz.cnv")
    assert data["timeS"].iloc[0] == 0.0
    np.testing.assert_allclose(np.diff(data["timeS"].to_numpy()), 1 / 24, atol=0.0011)


def test_time_s_of_a_binned_file_increases(full_run):
    for name in OUTPUTS[1:2]:
        data, _ = _read(full_run / name)
        assert data["timeS"].is_monotonic_increasing and data["timeS"].iloc[0] >= 0


@pytest.mark.parametrize("name", OUTPUTS)
def test_start_time_is_the_configured_clock_and_the_clocks_differ_as_recorded(full_run, name):
    _, header = _read(full_run / name)
    lines = {line.split("=", 1)[0].strip(): line.split("=", 1)[1].strip() for line in header if "=" in line}
    assert lines["# time_ref"] == "System UTC"
    assert lines["# start_time"] == lines["# cast_start_system_utc"] == "Jul 09 2026 18:59:44"
    assert lines["# cast_start_nmea_utc"] == "Jul 09 2026 18:59:39"
    assert sum(line.startswith("# start_time") for line in header) == 1
