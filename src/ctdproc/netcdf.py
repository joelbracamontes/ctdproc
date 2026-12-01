"""Build and write CF/ACDD-compliant netCDF output for a processed CTD cast.

Structural model: caldip's ``_writers.py`` (``stats_to_dataset()`` / ``write_stats_netcdf()``) -
dataset-building kept separate from, and testable without, disk I/O. Conventions (dimension
name, QC variable naming, flag attributes, provenance block, `history` format) cross-checked
against the real ocean-uhh/ctdcast source (``processors/qc.py``, ``readers/hex.py``,
``processors/history.py``, ``writers/netcdf.py``), not invented from scratch.
"""
import datetime
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

# Central CF variable-attribute registry, same role as ctdcast's config/parameters.py
# VARIABLES dict and this package's own sbe_names/optional_sbe_names tables in main.py -
# kept here so the netCDF writer doesn't duplicate that metadata a third time.
# standard_name is None where no CF name exists (left out of the written attrs).
#
# Split into CORE/OPTIONAL to mirror main.py's own sbe_names/optional_sbe_names
# distinction: convert_data() always creates the optional-sensor columns (NaN-filled
# when the sensor isn't present/requested), so presence-in-DataFrame alone is not
# enough to decide whether to write them - they're only meaningful when the cast's
# config actually requested convert_optional, same gate the .cnv writer uses.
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

# QARTOD (IOOS) flag scale - verified this week against ctdcast's processors/qc.py.
QARTOD_FLAG_VALUES = np.array([1, 2, 3, 4, 9], dtype="int8")
QARTOD_FLAG_MEANINGS = "pass not_evaluated suspect_or_of_high_interest fail missing_data"


def _clean_attrs(attrs: dict[str, Any]) -> dict[str, Any]:
    """Drop None values and stringify datetimes, for netCDF serialization.

    Same role as caldip's ``_writers._clean_attrs()``.
    """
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
    """Parse the cast start time from .hex header lines.

    Same header field and format ``utilities.add_timestamp()`` already parses
    (e.g. ``"NMEA UTC (Time) = Jan 01 2026 00:00:00"``) - reused here instead of
    re-deriving it, so the netCDF ``time`` coordinate and the .cnv header's
    ``start_time`` line can never disagree.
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
    """Build one CF `history` line.

    Format matches ocean-uhh/ctdcast's ``processors/history.py``
    (``"<timestamp> <producer> <version> <stage>: <note>"``), verified against its
    real source this week - not invented independently.
    """
    stamp = timestamp or datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    prefix = " ".join(p for p in (stamp, producer, version, stage) if p)
    return f"{prefix}: {note}".rstrip()


def _process_log_to_history(text_process: list[str], *, version: str) -> str | None:
    """Convert ctdproc's existing .cnv-style step log into one `history` string.

    ``text_process`` (built in main.py from each ``apply_*`` step's own returned
    log lines, e.g. ``"* alignctd temperature 0.5 s\\n"``) already records every
    processing step - this just reuses it as the netCDF ``history`` attribute
    instead of writing it a second time, stripping the leading SBE ``"* "``/``"#
    "`` markers and blank separator lines.
    """
    entries = []
    for line in text_process:
        cleaned = line.strip().lstrip("*#").strip()
        if not cleaned:
            continue
        # First token is the step name (e.g. "alignctd", "wild_edit") - used as
        # the <stage> field, same role as ctdcast's "stage1"/"celltm"/etc.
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
      data              =  processed cast data, right before the .cnv-writing
                           block in main.py (flag column already dropped)   [ DataFrame ]
      config           =  the cast's YAML config                              [ dict ]
      head             =  .hex header lines (extract_head_hex)             [ list[str] ]
      base             =  cast name, e.g. "msm142_1_003"                       [ str ]
      text_process     =  accumulated step log from the apply_* pipeline    [ list[str] ]
      ctdproc_version  =  installed ctdproc version                            [ str ]
      cell_methods     =  e.g. "mean", if this Dataset is a bin average
                           rather than full-rate scans; None for full-rate      [ str or None ]
      convert_optional =  whether the cast's config requested the optional
                           sensors (oxygen/chlorophyll/etc.) - convert_data()
                           always creates those columns (NaN-filled when not
                           requested/present), so this flag, not column
                           presence, decides whether to write them - same
                           gate main.py's .cnv writer uses                      [ bool ]
      bad_flag_value   =  wild_edit/loop_edit's in-place sentinel for a
                           flagged scan (main.py's BAD_FLAG_VALUE); replaced
                           with NaN on every core/optional variable here, so
                           it lands in the netCDF as a proper missing value
                           (via the _FillValue encoding below) instead of a
                           literal -9.99e-29 with no indication it's bad       [ float ]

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
        # No real start time available - fall back to a plain scan index rather
        # than fabricate a timestamp.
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
    """Write a cast Dataset to netCDF, sanitizing attrs first.

    Same split as caldip's ``write_stats_netcdf()`` - ``cast_to_dataset()`` builds,
    this just sanitizes and writes, so the build step stays testable without disk I/O.
    """
    out = ds.copy()
    out.attrs = _clean_attrs(out.attrs)
    for var in out.variables:
        out[var].attrs = _clean_attrs(out[var].attrs)
    out.to_netcdf(path, engine="netcdf4")
