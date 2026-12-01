"""Build and write CF/ACDD-compliant netCDF output for a processed CTD cast."""
import datetime
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

# CF attributes per variable, written to the netCDF when the column is present.
# standard_name is None where no CF standard name exists.
CORE_VARIABLES: dict[str, dict[str, str | None]] = {
    "pressure": {
        "standard_name": "sea_water_pressure", "units": "dbar", "long_name": "Pressure",
    },
    "temperature": {
        "standard_name": "sea_water_temperature", "units": "degree_C", "long_name": "Temperature",
    },
    "temperature2": {
        "standard_name": "sea_water_temperature", "units": "degree_C",
        "long_name": "Temperature, 2",
    },
    "conductivity": {
        "standard_name": "sea_water_electrical_conductivity", "units": "S m-1",
        "long_name": "Conductivity",
    },
    "conductivity2": {
        "standard_name": "sea_water_electrical_conductivity", "units": "S m-1",
        "long_name": "Conductivity, 2",
    },
    "salinity": {
        "standard_name": "sea_water_practical_salinity", "units": "1",
        "long_name": "Salinity, Practical",
    },
    "salinity2": {
        "standard_name": "sea_water_practical_salinity", "units": "1",
        "long_name": "Salinity, Practical, 2",
    },
}

OPTIONAL_VARIABLES: dict[str, dict[str, str | None]] = {
    "oxygen": {
        "standard_name": None, "units": "mL/L", "long_name": "Oxygen, SBE 43",
    },
    "chlorophyll": {
        "standard_name": "mass_concentration_of_chlorophyll_in_sea_water", "units": "mg m-3",
        "long_name": "Fluorescence, WET Labs ECO-AFL",
    },
    "turbidity": {
        "standard_name": None, "units": "NTU", "long_name": "Turbidity, WET Labs ECO",
    },
    "ph": {
        "standard_name": "sea_water_ph_reported_on_total_scale", "units": "1", "long_name": "pH",
    },
    "transmittance": {
        "standard_name": None, "units": "%",
        "long_name": "Beam Transmission, WET Labs C-Star",
    },
    "par": {
        "standard_name": None, "units": "umol photons m-2 s-1",
        "long_name": "PAR/Irradiance, Biospherical/Licor",
    },
    "spar": {
        "standard_name": None, "units": "umol photons m-2 s-1",
        "long_name": "SPAR/Surface Irradiance",
    },
}

QARTOD_FLAG_VALUES = np.array([1, 2, 3, 4, 9], dtype="int8")
QARTOD_FLAG_MEANINGS = "pass not_evaluated suspect_or_of_high_interest fail missing_data"


def _clean_attrs(attrs: dict[str, Any]) -> dict[str, Any]:
    """Drop None values and stringify datetimes, for netCDF serialization."""
    cleaned: dict[str, Any] = {}
    for k, v in attrs.items():
        if v is None:
            continue
        if isinstance(v, datetime.datetime):
            cleaned[k] = v.isoformat()
        else:
            cleaned[k] = v
    return cleaned


def _cast_start_time(head: list[str], ref_time: str | None) -> datetime.datetime | None:
    """Parse a cast's start time from one of its .hex header lines.

    INPUT:
      head      =  .hex header lines                                [ list[str] ]
      ref_time  =  header field name to look for, e.g.
                   "NMEA UTC (Time)"; None if none is configured      [ str or None ]

    OUTPUT:
      the parsed start time, or None if ref_time is None or the
      field isn't present in head                            [ datetime or None ]
    """
    if ref_time is None:
        return None
    for line in head:
        if ref_time in line:
            string_date = line.split("=")[1].strip()
            return datetime.datetime.strptime(string_date, "%b %d %Y %H:%M:%S")
    return None


def _history_line(
    stage: str,
    note: str,
    *,
    producer: str = "ctdproc",
    version: str = "",
    timestamp: str | None = None,
) -> str:
    """Build one CF `history` line: "<timestamp> <producer> <version> <stage>: <note>"."""
    stamp = timestamp or datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    prefix = " ".join(p for p in (stamp, producer, version, stage) if p)
    return f"{prefix}: {note}".rstrip()


def _process_log_to_history(text_process: list[str], *, version: str) -> str | None:
    """Convert a list of step-log lines into one CF `history` string.

    Each line's first whitespace-delimited token becomes the <stage> field and
    the rest becomes its <note>; leading "* "/"# " markers and blank lines are
    dropped.

    INPUT:
      text_process  =  step-log lines, e.g. "* alignctd temperature 0.5 s\\n"   [ list[str] ]
      version       =  version string to record on each line                    [ str ]

    OUTPUT:
      newline-joined history lines, or None if text_process has no real
      entries                                                          [ str or None ]
    """
    entries = []
    for line in text_process:
        cleaned = line.strip().lstrip("*#").strip()
        if not cleaned:
            continue
        stage, _, note = cleaned.partition(" ")
        entries.append((stage, note or stage))
    if not entries:
        return None
    return "\n".join(
        _history_line(stage, note, version=version) for stage, note in entries
    )


def cast_to_dataset(
    data: pd.DataFrame,
    *,
    config: dict,
    head: list[str],
    base: str,
    text_process: list[str],
    ctdproc_version: str,
    cell_methods: str | None = None,
    convert_optional: bool = False,
    bad_flag_value: float = -9.99e-29,
) -> xr.Dataset:
    """Build the per-cast xr.Dataset for netCDF output - no disk I/O.

    INPUT:
      data              =  cast data, one row per scan                     [ DataFrame ]
      config           =  the cast's YAML config                              [ dict ]
      head             =  .hex header lines                              [ list[str] ]
      base             =  cast name, e.g. "msm142_1_003"                       [ str ]
      text_process     =  step-log lines to record as `history`           [ list[str] ]
      ctdproc_version  =  version string to record in the global attrs         [ str ]
      cell_methods     =  e.g. "mean", if this Dataset is a bin average
                           rather than full-rate scans; None for full-rate      [ str or None ]
      convert_optional =  whether to also write the optional-sensor
                           variables (oxygen/chlorophyll/etc.), not just
                           the core physical ones                              [ bool ]
      bad_flag_value   =  sentinel value marking a bad/flagged scan;
                           replaced with NaN on every written variable          [ float ]

    OUTPUT:
      the cast's Dataset, not yet written to disk                        [ xr.Dataset ]
    """
    ref_time = config.get("constants", {}).get("time_ref")
    start_dt = _cast_start_time(head, ref_time)

    if start_dt is not None and "elapsed_time" in data.columns:
        offsets_ns = (data["elapsed_time"].to_numpy(dtype="float64") * 1e9).astype(
            "timedelta64[ns]"
        )
        time = np.datetime64(start_dt, "ns") + offsets_ns
    else:
        time = np.arange(len(data), dtype="int64")

    coords: dict[str, Any] = {"time": ("time", time, {"standard_name": "time", "axis": "T"})}

    if "latitude" in data.columns and pd.notna(data["latitude"].iloc[0]):
        coords["latitude"] = (
            (),
            float(data["latitude"].iloc[0]),
            {"standard_name": "latitude", "units": "degree_north"},
        )
    if "longitude" in data.columns and pd.notna(data["longitude"].iloc[0]):
        coords["longitude"] = (
            (),
            float(data["longitude"].iloc[0]),
            {"standard_name": "longitude", "units": "degree_east"},
        )

    variables = dict(CORE_VARIABLES)
    if convert_optional:
        variables.update(OPTIONAL_VARIABLES)

    data_vars: dict[str, Any] = {}
    for name, meta in variables.items():
        if name not in data.columns:
            continue

        qc_col = f"{name}_qc"
        has_qc = qc_col in data.columns

        attrs = _clean_attrs(dict(meta))
        if has_qc:
            attrs["ancillary_variables"] = qc_col
        if cell_methods is not None:
            attrs["cell_methods"] = f"time: {cell_methods}"

        values = data[name].to_numpy(dtype="float64")
        values = np.where(values == bad_flag_value, np.nan, values)
        da = xr.DataArray(values, dims=("time",), attrs=attrs)
        da.encoding["_FillValue"] = np.nan
        data_vars[name] = da

        if has_qc:
            standard_name = meta.get("standard_name")
            qc_attrs = _clean_attrs(
                {
                    "long_name": f"Quality flag for {name}",
                    "standard_name": f"{standard_name} status_flag" if standard_name else None,
                    "flag_values": QARTOD_FLAG_VALUES,
                    "flag_meanings": QARTOD_FLAG_MEANINGS,
                    "conventions": "QARTOD",
                    "valid_min": np.int8(1),
                    "valid_max": np.int8(9),
                }
            )
            data_vars[qc_col] = xr.DataArray(
                data[qc_col].to_numpy(dtype="int8"), dims=("time",), attrs=qc_attrs
            )

    now = datetime.datetime.now(datetime.timezone.utc)
    attrs = _clean_attrs(
        {
            "Conventions": "CF-1.13",
            "title": f"ctdproc processed CTD cast {base}",
            "source": "ctdproc CTD cast processing",
            "tracking_id": str(uuid.uuid4()),
            "date_created": now,
            "date_modified": now,
            "data_mode": "P",
            "ctdproc_version": ctdproc_version,
            "cast_id": base,
            "cruise": str(config.get("constants", {}).get("cruise") or "") or None,
            "history": _process_log_to_history(text_process, version=ctdproc_version),
        }
    )

    return xr.Dataset(data_vars=data_vars, coords=coords, attrs=attrs)


def write_cast_netcdf(ds: xr.Dataset, path: str | Path) -> None:
    """Write a cast Dataset to netCDF, sanitizing attrs first."""
    out = ds.copy()
    out.attrs = _clean_attrs(out.attrs)
    for var in out.variables:
        out[var].attrs = _clean_attrs(out[var].attrs)
    out.to_netcdf(path, engine="netcdf4")
