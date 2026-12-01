"""Tests for ctdproc.netcdf - the CF/ACDD netCDF writer (cast_to_dataset /
write_cast_netcdf), plus its internal helpers (_clean_attrs, _cast_start_time,
_history_line, _process_log_to_history).

Conventions asserted here (dimension name, QARTOD flag values/meanings,
`{var}_qc` naming + ancillary_variables, provenance block, `history` line
format) were cross-checked this week against the real ocean-uhh/ctdcast
source, not invented - see the project_netcdf_standards_future_work memory
for the verification trail. The optional-variable gate (test_optional_*)
guards against a real bug caught while wiring this into main.py:
convert_data() always creates the oxygen/chlorophyll/etc. columns (NaN-filled
when not requested), so column presence alone is not enough to decide
whether to write them.
"""

import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

ROOT = Path(__file__).parent.parent
FIXTURES = Path(__file__).parent / "fixtures"
RAW_DIR = FIXTURES / "raw"

sys.path.insert(0, str(ROOT / "src"))

from ctdproc.netcdf import (
    CORE_VARIABLES,
    OPTIONAL_VARIABLES,
    QARTOD_FLAG_MEANINGS,
    QARTOD_FLAG_VALUES,
    _cast_start_time,
    _clean_attrs,
    _history_line,
    _process_log_to_history,
    cast_to_dataset,
    write_cast_netcdf,
)

HEAD = ["NMEA UTC (Time) = Dec 01 2026 00:00:00\n"]
CONFIG = {"constants": {"time_ref": "NMEA UTC (Time)", "cruise": "MSM142"}}
TEXT_PROCESS = [
    "* alignctd temperature 0.5 s\n",
    "\n",
    "* celltm conductivity\n",
    "* celltm A 0.03\n",
]


def _sample_data(n: int = 10, **extra) -> pd.DataFrame:
    base = {
        "elapsed_time": np.arange(n, dtype="float64") / 24.0,
        "pressure": np.linspace(0.0, 9.0, n),
        "temperature": 10.0 + np.arange(n, dtype="float64") * 0.01,
        "conductivity": 3.5 + np.arange(n, dtype="float64") * 0.001,
        "salinity": 35.0 + np.arange(n, dtype="float64") * 0.01,
        "latitude": np.full(n, 54.3),
        "longitude": np.full(n, -20.1),
    }
    base.update(extra)
    return pd.DataFrame(base)


# ---------------------------------------------------------------------------
# cast_to_dataset: core variables
# ---------------------------------------------------------------------------


def test_core_variables_written_with_cf_attrs():
    ds = cast_to_dataset(
        _sample_data(),
        config=CONFIG,
        head=HEAD,
        base="test_000",
        text_process=TEXT_PROCESS,
        ctdproc_version="0.1.0",
    )
    for name in ("pressure", "temperature", "conductivity", "salinity"):
        assert name in ds.data_vars
        assert ds[name].dims == ("time",)
        assert ds[name].attrs["standard_name"] == CORE_VARIABLES[name]["standard_name"]
        assert ds[name].attrs["units"] == CORE_VARIABLES[name]["units"]


def test_core_variable_absent_when_column_missing():
    data = _sample_data().drop(columns=["salinity"])
    ds = cast_to_dataset(
        data, config=CONFIG, head=HEAD, base="test_000",
        text_process=TEXT_PROCESS, ctdproc_version="0.1.0",
    )
    assert "salinity" not in ds.data_vars
    assert "temperature" in ds.data_vars


# ---------------------------------------------------------------------------
# cast_to_dataset: bad_flag_value sentinel -> NaN
# ---------------------------------------------------------------------------


def test_bad_flag_sentinel_replaced_with_nan():
    # wild_edit/loop_edit overwrite flagged scans in-place with this sentinel
    # (main.py's BAD_FLAG_VALUE) - cast_to_dataset must not write it through
    # literally, or a reader of the .nc file would see -9.99e-29 as if it
    # were real data, with no _FillValue match.
    data = _sample_data()
    data.loc[3, "temperature"] = -9.99e-29
    ds = cast_to_dataset(
        data, config=CONFIG, head=HEAD, base="test_000",
        text_process=TEXT_PROCESS, ctdproc_version="0.1.0",
    )
    assert np.isnan(ds["temperature"].values[3])
    assert ds["temperature"].values[0] == pytest.approx(data["temperature"].iloc[0])


def test_bad_flag_sentinel_custom_value_replaced_with_nan():
    data = _sample_data()
    data.loc[5, "pressure"] = -1.0
    ds = cast_to_dataset(
        data, config=CONFIG, head=HEAD, base="test_000",
        text_process=TEXT_PROCESS, ctdproc_version="0.1.0",
        bad_flag_value=-1.0,
    )
    assert np.isnan(ds["pressure"].values[5])


def test_no_bad_flag_sentinel_present_leaves_data_unchanged():
    ds = cast_to_dataset(
        _sample_data(), config=CONFIG, head=HEAD, base="test_000",
        text_process=TEXT_PROCESS, ctdproc_version="0.1.0",
    )
    assert not np.any(np.isnan(ds["temperature"].values))


# ---------------------------------------------------------------------------
# cast_to_dataset: optional variables - the convert_optional gate
# ---------------------------------------------------------------------------


def test_optional_variables_excluded_by_default():
    # convert_data() always creates these columns (NaN-filled) whether or not
    # convert_optional was requested - cast_to_dataset must not write them
    # just because the column exists.
    data = _sample_data(oxygen=np.full(10, np.nan), chlorophyll=np.full(10, np.nan))
    ds = cast_to_dataset(
        data, config=CONFIG, head=HEAD, base="test_000",
        text_process=TEXT_PROCESS, ctdproc_version="0.1.0",
    )
    assert "oxygen" not in ds.data_vars
    assert "chlorophyll" not in ds.data_vars


def test_optional_variables_included_when_requested():
    data = _sample_data(oxygen=np.full(10, 5.5), chlorophyll=np.full(10, 0.2))
    ds = cast_to_dataset(
        data, config=CONFIG, head=HEAD, base="test_000",
        text_process=TEXT_PROCESS, ctdproc_version="0.1.0",
        convert_optional=True,
    )
    assert "oxygen" in ds.data_vars
    assert ds["oxygen"].attrs["long_name"] == OPTIONAL_VARIABLES["oxygen"]["long_name"]
    assert "chlorophyll" in ds.data_vars
    assert (
        ds["chlorophyll"].attrs["standard_name"]
        == OPTIONAL_VARIABLES["chlorophyll"]["standard_name"]
    )


def test_optional_variable_requested_but_column_absent():
    # convert_optional=True but the sensor simply isn't in this cast's data.
    ds = cast_to_dataset(
        _sample_data(), config=CONFIG, head=HEAD, base="test_000",
        text_process=TEXT_PROCESS, ctdproc_version="0.1.0",
        convert_optional=True,
    )
    assert "oxygen" not in ds.data_vars


# ---------------------------------------------------------------------------
# cast_to_dataset: QC flag companion variables (additive, dormant until
# apply_qc_flags exists for real - this just proves the path works)
# ---------------------------------------------------------------------------


def test_qc_companion_built_when_column_present():
    data = _sample_data(temperature_qc=np.array([1, 1, 1, 3, 1, 1, 4, 1, 1, 9], dtype="int8"))
    ds = cast_to_dataset(
        data, config=CONFIG, head=HEAD, base="test_000",
        text_process=TEXT_PROCESS, ctdproc_version="0.1.0",
    )
    assert "temperature_qc" in ds.data_vars
    np.testing.assert_array_equal(ds["temperature_qc"].values, data["temperature_qc"].to_numpy())

    qc_attrs = ds["temperature_qc"].attrs
    np.testing.assert_array_equal(qc_attrs["flag_values"], QARTOD_FLAG_VALUES)
    assert qc_attrs["flag_meanings"] == QARTOD_FLAG_MEANINGS
    assert qc_attrs["conventions"] == "QARTOD"
    assert qc_attrs["valid_min"] == 1
    assert qc_attrs["valid_max"] == 9
    assert qc_attrs["standard_name"] == "sea_water_temperature status_flag"

    assert ds["temperature"].attrs["ancillary_variables"] == "temperature_qc"


def test_qc_companion_absent_when_no_qc_column():
    ds = cast_to_dataset(
        _sample_data(), config=CONFIG, head=HEAD, base="test_000",
        text_process=TEXT_PROCESS, ctdproc_version="0.1.0",
    )
    assert "temperature_qc" not in ds.data_vars
    assert "ancillary_variables" not in ds["temperature"].attrs


def test_qc_companion_without_standard_name_omits_status_flag_suffix():
    # turbidity has no CF standard_name in the registry - its flag variable
    # must not claim one either.
    data = _sample_data(
        oxygen=np.full(10, 5.5), turbidity=np.full(10, 1.0), turbidity_qc=np.ones(10, dtype="int8")
    )
    ds = cast_to_dataset(
        data, config=CONFIG, head=HEAD, base="test_000",
        text_process=TEXT_PROCESS, ctdproc_version="0.1.0",
        convert_optional=True,
    )
    assert "standard_name" not in ds["turbidity_qc"].attrs


# ---------------------------------------------------------------------------
# cast_to_dataset: cell_methods (binned output)
# ---------------------------------------------------------------------------


def test_cell_methods_added_for_binned_output():
    ds = cast_to_dataset(
        _sample_data(), config=CONFIG, head=HEAD, base="test_000",
        text_process=TEXT_PROCESS, ctdproc_version="0.1.0",
        cell_methods="mean",
    )
    assert ds["temperature"].attrs["cell_methods"] == "time: mean"


def test_cell_methods_absent_for_full_rate_output():
    ds = cast_to_dataset(
        _sample_data(), config=CONFIG, head=HEAD, base="test_000",
        text_process=TEXT_PROCESS, ctdproc_version="0.1.0",
    )
    assert "cell_methods" not in ds["temperature"].attrs


# ---------------------------------------------------------------------------
# cast_to_dataset: time / lat / lon coordinates
# ---------------------------------------------------------------------------


def test_time_coordinate_built_from_header_start_time():
    ds = cast_to_dataset(
        _sample_data(), config=CONFIG, head=HEAD, base="test_000",
        text_process=TEXT_PROCESS, ctdproc_version="0.1.0",
    )
    assert ds["time"].attrs["standard_name"] == "time"
    assert ds["time"].attrs["axis"] == "T"
    assert np.datetime64(ds["time"].values[0]) == np.datetime64("2026-12-01T00:00:00")
    # elapsed_time is 1/24 s per scan - second sample should be ~1/24 s later.
    # (astype("timedelta64[ns]") truncates, same as the production code.)
    dt = ds["time"].values[1] - ds["time"].values[0]
    assert dt == np.timedelta64(int(1_000_000_000 / 24), "ns")


def test_time_coordinate_falls_back_to_index_without_ref_time():
    config = {"constants": {}}  # no time_ref
    ds = cast_to_dataset(
        _sample_data(), config=config, head=HEAD, base="test_000",
        text_process=TEXT_PROCESS, ctdproc_version="0.1.0",
    )
    np.testing.assert_array_equal(ds["time"].values, np.arange(10))


def test_latitude_longitude_scalar_coords_present():
    ds = cast_to_dataset(
        _sample_data(), config=CONFIG, head=HEAD, base="test_000",
        text_process=TEXT_PROCESS, ctdproc_version="0.1.0",
    )
    assert float(ds["latitude"].values) == pytest.approx(54.3)
    assert float(ds["longitude"].values) == pytest.approx(-20.1)
    assert ds["latitude"].dims == ()


def test_latitude_longitude_absent_when_columns_missing():
    data = _sample_data().drop(columns=["latitude", "longitude"])
    ds = cast_to_dataset(
        data, config=CONFIG, head=HEAD, base="test_000",
        text_process=TEXT_PROCESS, ctdproc_version="0.1.0",
    )
    assert "latitude" not in ds.coords
    assert "longitude" not in ds.coords


# ---------------------------------------------------------------------------
# cast_to_dataset: global attributes
# ---------------------------------------------------------------------------


def test_global_attrs_basic():
    ds = cast_to_dataset(
        _sample_data(), config=CONFIG, head=HEAD, base="test_000",
        text_process=TEXT_PROCESS, ctdproc_version="0.1.0",
    )
    assert ds.attrs["Conventions"] == "CF-1.13"
    assert ds.attrs["cast_id"] == "test_000"
    assert ds.attrs["cruise"] == "MSM142"
    assert ds.attrs["ctdproc_version"] == "0.1.0"
    assert ds.attrs["data_mode"] == "P"
    uuid.UUID(ds.attrs["tracking_id"])  # raises if not a real uuid4-shaped string


def test_global_attrs_cruise_omitted_when_absent():
    config = {"constants": {"time_ref": "NMEA UTC (Time)"}}
    ds = cast_to_dataset(
        _sample_data(), config=config, head=HEAD, base="test_000",
        text_process=TEXT_PROCESS, ctdproc_version="0.1.0",
    )
    assert "cruise" not in ds.attrs


def test_history_built_from_text_process():
    ds = cast_to_dataset(
        _sample_data(), config=CONFIG, head=HEAD, base="test_000",
        text_process=TEXT_PROCESS, ctdproc_version="0.1.0",
    )
    history = ds.attrs["history"]
    assert "alignctd: temperature 0.5 s" in history
    assert "celltm: conductivity" in history
    assert "celltm: A 0.03" in history
    assert history.count("\n") == 2  # 3 real lines, blank separator dropped


def test_history_absent_when_no_text_process():
    ds = cast_to_dataset(
        _sample_data(), config=CONFIG, head=HEAD, base="test_000",
        text_process=[], ctdproc_version="0.1.0",
    )
    assert "history" not in ds.attrs


# ---------------------------------------------------------------------------
# write_cast_netcdf: real disk round-trip
# ---------------------------------------------------------------------------


def test_write_cast_netcdf_roundtrip(tmp_path):
    data = _sample_data(temperature_qc=np.ones(10, dtype="int8"))
    ds = cast_to_dataset(
        data, config=CONFIG, head=HEAD, base="test_000",
        text_process=TEXT_PROCESS, ctdproc_version="0.1.0",
    )
    out_path = tmp_path / "test_000.nc"
    write_cast_netcdf(ds, out_path)
    assert out_path.exists()

    reopened = xr.open_dataset(out_path)
    assert reopened.attrs["cast_id"] == "test_000"
    assert "cruise" not in reopened.attrs or reopened.attrs["cruise"] != "None"
    np.testing.assert_allclose(
        reopened["temperature"].values, data["temperature"].to_numpy()
    )
    np.testing.assert_array_equal(
        reopened["temperature_qc"].values, data["temperature_qc"].to_numpy()
    )
    assert reopened["temperature"].attrs["ancillary_variables"] == "temperature_qc"
    reopened.close()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def test_clean_attrs_drops_none():
    assert _clean_attrs({"a": 1, "b": None, "c": "x"}) == {"a": 1, "c": "x"}


def test_clean_attrs_stringifies_datetime():
    import datetime

    now = datetime.datetime(2026, 12, 1, 12, 0, 0, tzinfo=datetime.timezone.utc)
    cleaned = _clean_attrs({"date_created": now})
    assert cleaned["date_created"] == now.isoformat()


def test_cast_start_time_parses_header():
    dt = _cast_start_time(HEAD, "NMEA UTC (Time)")
    assert dt is not None
    assert dt.year == 2026 and dt.month == 12 and dt.day == 1


def test_cast_start_time_none_without_ref_time():
    assert _cast_start_time(HEAD, None) is None


def test_cast_start_time_none_when_field_missing():
    assert _cast_start_time(["some other line\n"], "NMEA UTC (Time)") is None


def test_history_line_format():
    line = _history_line(
        "alignctd", "temperature 0.5 s", version="0.1.0", timestamp="2026-12-01T00:00:00Z"
    )
    assert line == "2026-12-01T00:00:00Z ctdproc 0.1.0 alignctd: temperature 0.5 s"


def test_process_log_to_history_strips_markers_and_blanks():
    lines = ["* alignctd temperature 0.5 s\n", "\n", "# celltm A 0.03\n"]
    history = _process_log_to_history(lines, version="0.1.0")
    assert history.count("\n") == 1  # two real entries, blank line dropped
    assert "alignctd: temperature 0.5 s" in history
    assert "celltm: A 0.03" in history


def test_process_log_to_history_none_when_empty():
    assert _process_log_to_history([], version="0.1.0") is None
    assert _process_log_to_history(["\n", "   \n"], version="0.1.0") is None


# ---------------------------------------------------------------------------
# Integration: real fixture cast through CTD_process with convert_netcdf='yes'
# ---------------------------------------------------------------------------


def test_ctd_process_writes_netcdf_alongside_cnv(tmp_path):
    from ctdproc.main import CTD_process

    cfg_text = (FIXTURES / "config.yaml").read_text()
    cfg_text = cfg_text.replace("__RAW_DIR__", RAW_DIR.resolve().as_posix())
    cfg_text = cfg_text.replace("__OUT_DIR__", tmp_path.resolve().as_posix())
    cfg_text = cfg_text.replace("convert: 'yes'", "convert: 'yes'\n  convert_netcdf: 'yes'")

    tmp_cfg = tmp_path / "config.yaml"
    tmp_cfg.write_text(cfg_text)

    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        CTD_process(str(tmp_cfg))

    nc_24hz = tmp_path / "MIXSED2_000_24hz.nc"
    nc_bin = tmp_path / "downMIXSED2_000_1dbar.nc"
    assert nc_24hz.exists()
    assert nc_bin.exists()

    ds = xr.open_dataset(nc_24hz)
    for name in ("pressure", "temperature", "conductivity", "salinity"):
        assert name in ds.data_vars
    # Fixture config never sets convert_optional - the always-created NaN
    # placeholder columns must not leak into the netCDF output.
    for name in OPTIONAL_VARIABLES:
        assert name not in ds.data_vars
    assert ds.attrs["Conventions"] == "CF-1.13"
    assert "history" in ds.attrs
    ds.close()

    ds_bin = xr.open_dataset(nc_bin)
    assert ds_bin["temperature"].attrs["cell_methods"] == "time: mean"
    ds_bin.close()


def test_ctd_process_cnv_output_unaffected_by_netcdf(tmp_path):
    """The .cnv output must be identical whether or not convert_netcdf is on."""
    from ctdproc.main import CTD_process
    import warnings

    def _run(convert_netcdf_line: str, out_dir: Path) -> str:
        cfg_text = (FIXTURES / "config.yaml").read_text()
        cfg_text = cfg_text.replace("__RAW_DIR__", RAW_DIR.resolve().as_posix())
        cfg_text = cfg_text.replace("__OUT_DIR__", out_dir.resolve().as_posix())
        cfg_text = cfg_text.replace("convert: 'yes'", f"convert: 'yes'\n{convert_netcdf_line}")
        cfg_path = out_dir / "config.yaml"
        cfg_path.write_text(cfg_text)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            CTD_process(str(cfg_path))
        return (out_dir / "MIXSED2_000_24hz.cnv").read_text()

    out_without = tmp_path / "without"
    out_with = tmp_path / "with"
    out_without.mkdir()
    out_with.mkdir()

    cnv_without = _run("", out_without)
    cnv_with = _run("  convert_netcdf: 'yes'", out_with)

    # Only the ctdproc_date timestamp line is expected to differ between runs.
    lines_without = [l for l in cnv_without.splitlines() if not l.startswith("# ctdproc_date")]
    lines_with = [l for l in cnv_with.splitlines() if not l.startswith("# ctdproc_date")]
    assert lines_without == lines_with
