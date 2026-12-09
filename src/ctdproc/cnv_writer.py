import datetime

import numpy as np
import pandas as pd

from .utilities import extract_header_times, extract_sensor_array_xml

_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

# Always written: P/T/C/salinity - caldip only needs these.
SBE_NAMES = [
    ('pressure', 'prDM', 'Pressure, Digiquartz', 'db'),
    ('temperature', 't090C', 'Temperature', 'ITS-90, deg C'),
    ('temperature2', 't190C', 'Temperature, 2', 'ITS-90, deg C'),
    ('conductivity', 'c0S/m', 'Conductivity', 'S/m'),
    ('conductivity2', 'c1S/m', 'Conductivity, 2', 'S/m'),
    # salinity and salinity2 come from apply_salinity (pipeline.py), which computes
    # them from the final conductivity, temperature and pressure
    ('salinity', 'sal00', 'Salinity, Practical', 'PSU'),
    ('salinity2', 'sal11', 'Salinity, Practical, 2', 'PSU'),
]

# Real Sea-Bird names/units for the convert_optional columns.
# fluorescence/uvp6 keep their raw column name - no fixed real name exists.
OPTIONAL_SBE_NAMES = {
    'oxygen': ('sbeox0ML_L', 'Oxygen, SBE 43', 'mL/L'),
    'oxygen_voltage': ('sbeox0V', 'Oxygen raw, SBE 43', 'V'),
    'oxygen2': ('sbeox1ML_L', 'Oxygen, SBE 43, 2', 'mL/L'),
    'oxygen_voltage2': ('sbeox1V', 'Oxygen raw, SBE 43, 2', 'V'),
    'chlorophyll': ('flECO-AFL', 'Fluorescence, WET Labs ECO-AFL', 'mg/m^3'),
    'turbidity': ('turbWETntu0', 'Turbidity, WET Labs ECO', 'NTU'),
    'ph': ('ph', 'pH', ''),
    'transmittance': ('CStarTr0', 'Beam Transmission, WET Labs C-Star', '%'),
    'par': ('par_log', 'PAR/Irradiance, Biospherical/Licor', 'umol photons/m^2/s'),
    'spar': ('spar', 'SPAR/Surface Irradiance', 'umol photons/m^2/s'),
}


def format_position(value, hemispheres):
    """Write a latitude or longitude as 'degrees minutes letter', e.g. '-33 30.0000 S'.

    The degrees carry the sign, so a reader that takes the first two numbers as
    degrees and minutes can recover the hemisphere from them. The letter states it
    outright, including for positions less than one degree from the equator or the
    prime meridian, where the sign of a zero degree is easy to lose. The minutes are
    rounded to 0.0001 and carried into the degrees when they round up to 60.

    INPUT:
      value        =  position in decimal degrees                              [ float ]
      hemispheres  =  letters for positive and negative values, 'NS' or 'EW'     [ str ]

    OUTPUT:
      the position text                                                          [ str ]
    """
    ten_thousandths = round(abs(value) * 60 * 10000)
    degrees, rest = divmod(ten_thousandths, 60 * 10000)
    negative = value < 0 and ten_thousandths > 0
    return f"{'-' if negative else ''}{degrees} {rest / 10000:07.4f} {hemispheres[1] if negative else hemispheres[0]}"


def format_clock(when):
    """Write a time as 'Jul 09 2026 18:59:44', with the English month abbreviation
    whatever the system language is.

    INPUT:
      when  =  time to write                                          [ datetime ]

    OUTPUT:
      the time text                                                       [ str ]
    """
    return f"{_MONTHS[when.month - 1]} {when.day:02d} {when.year} {when:%H:%M:%S}"


def _start_position(data, bad_flag_value):
    """Latitude and longitude of the first scan that has a real position.

    A position is real when it is finite, within the valid range, not the bad-flag
    value, and not a latitude and longitude of exactly 0 and 0, which a GPS without
    a fix reports. A coordinate whose column is missing is returned as None, and so
    are both when no scan has a real position.

    INPUT:
      data            =  cast data, with 'latitude' and 'longitude' columns if known   [ DataFrame ]
      bad_flag_value  =  sentinel for flagged scans                                       [ float ]

    OUTPUT:
      (latitude, longitude) in decimal degrees                                  [ tuple of float or None ]
    """
    limits = {"latitude": 90.0, "longitude": 180.0}
    columns = {
        name: pd.to_numeric(data[name], errors="coerce").to_numpy(dtype=float)
        for name in limits
        if name in data.columns
    }
    if not columns:
        return None, None
    real = np.ones(len(data), dtype=bool)
    for name, values in columns.items():
        real &= np.isfinite(values) & (np.abs(values) <= limits[name])
        real &= ~np.isclose(values, bad_flag_value, rtol=1e-3, atol=0)
    if len(columns) == 2:
        real &= ~((columns["latitude"] == 0) & (columns["longitude"] == 0))
    if not real.any():
        return None, None
    first = np.flatnonzero(real)[0]
    return tuple(float(columns[name][first]) if name in columns else None for name in limits)


def write_cnv(path, data, head, ref_time, xmlcon_file, hex_file, interval,
              bad_flag_value, decimales, ctdproc_version, convert_optional,
              comment_lines=()):
    """Write a cast as a Sea-Bird-style .cnv: '# name' header, then '*END*',
    then whitespace-separated data.

    INPUT:
      path             =  output file                                    [ str or Path ]
      data             =  cast data, without the 'flag' column; its 'latitude' and
                          'longitude' columns give the position in the header   [ DataFrame ]
      head             =  header lines from extract_head_hex               [ list[str] ]
      ref_time         =  header field naming the cast start time, or None   [ str or None ]
      xmlcon_file      =  .XMLCON the sensor array is copied from             [ str or Path ]
      hex_file         =  raw .hex, recorded in the header                     [ str or Path ]
      interval         =  text after '# interval = ', e.g. 'seconds: 1'          [ str ]
      bad_flag_value   =  sentinel for flagged scans                              [ float ]
      decimales        =  decimals to keep per column                              [ dict ]
      ctdproc_version  =  version recorded in the header                            [ str ]
      convert_optional =  also write the optional sensor columns                      [ bool ]
      comment_lines    =  '* ' lines written before the '#' block                       [ iterable of str ]

    OUTPUT:
      writes the file; no return value
    """
    sbe_cols = [c for c in SBE_NAMES if c[0] in data.columns]
    # timeJ is core timing info (needed downstream e.g. for LADCP time merging),
    # not an optional sensor - always written when ref_time gave us one, regardless
    # of convert_optional.
    if 'timeJ' in data.columns:
        sbe_cols = sbe_cols + [('timeJ', 'timeJ', 'Julian Days', '')]
    # elapsed seconds since the first scan of the cast: needs no clock, so it is
    # written whether or not ref_time is set
    if 'elapsed_time' in data.columns:
        sbe_cols = sbe_cols + [('elapsed_time', 'timeS', 'Time, Elapsed', 'seconds')]
    # scans per bin, present in binned files only
    if 'nbin' in data.columns:
        sbe_cols = sbe_cols + [('nbin', 'nbin', 'number of scans per bin', '')]
    if convert_optional:
        named = {c[0] for c in sbe_cols}
        extra_cols = []
        for col in data.columns:
            if col in named:
                continue
            if col in OPTIONAL_SBE_NAMES:
                label, desc, units = OPTIONAL_SBE_NAMES[col]
                extra_cols.append((col, label, desc, units))
            else:
                extra_cols.append((col, col, col, ""))
        sbe_cols = sbe_cols + extra_cols

    start_time = None
    if ref_time is not None:
        for line in head:
            if ref_time in line:
                start_time = " ".join(line.split('=')[1].split())
                break

    # Round once, reuse for both the # span header lines and the data block
    # itself, so the reported span always matches what's actually written.
    rounded = data[[c[0] for c in sbe_cols]].round(decimales)

    sbe_header = [line for line in comment_lines if line.strip()]
    sbe_header.append(f"# nquan = {len(sbe_cols)}\n")
    sbe_header.append(f"# nvalues = {data.shape[0]}\n")
    sbe_header.append("# units = specified\n")
    for idx, (col, label, desc, units) in enumerate(sbe_cols):
        sbe_header.append(f"# name {idx} = {label}: {desc} [{units}]\n")
    for idx, (col, label, desc, units) in enumerate(sbe_cols):
        col_min = rounded[col].min()
        col_max = rounded[col].max()
        sbe_header.append(f"# span {idx} = {col_min}, {col_max}\n")
    sbe_header.append(f"# interval = {interval}\n")
    sbe_header.append(f"# start_time = {start_time}\n")
    lat, lon = _start_position(data, bad_flag_value)
    if lat is not None:
        sbe_header.append(f"** Latitude: {format_position(lat, 'NS')}\n")
    if lon is not None:
        sbe_header.append(f"** Longitude: {format_position(lon, 'EW')}\n")
    # Which clock start_time and timeJ come from, and the start time of every clock
    # the hex header records. These lines must not begin with '# start_time': some
    # readers take the last such line as the start time.
    if ref_time is not None:
        sbe_header.append(f"# time_ref = {ref_time}\n")
    for name, when in extract_header_times(head).items():
        sbe_header.append(f"# cast_start_{name} = {format_clock(when)}\n")
    sbe_header.append(f"# bad_flag = {bad_flag_value:.3e}\n")
    # Real calibration info (serial numbers, calibration dates, coefficients)
    # straight from the .XMLCON, same as real Sea-Bird software embeds a
    # <Sensors> block in its own .cnv output - this is the .XMLCON's own
    # <SensorArray> block verbatim, not a byte-for-byte reproduction of
    # Seasave's relabeled Sensors/sensor-Channel convention.
    sbe_header.extend(extract_sensor_array_xml(xmlcon_file))
    # Provenance: real Sea-Bird software records this as "datcnv_date"/
    # "datcnv_in" (datcnv is its own processing program's name) - named
    # ctdproc_* here instead, since this file names ctdproc, not datcnv, as
    # what actually produced it. No equivalent of Seasave's "datcnv_skipover"
    # is written - ctdproc has no scan-skipping option, so there's nothing
    # true to put there.
    sbe_header.append(
        f"# ctdproc_date = {datetime.datetime.now().strftime('%b %d %Y %H:%M:%S')}, "
        f"ctdproc {ctdproc_version}\n"
    )
    sbe_header.append(f"# ctdproc_in = {hex_file} {xmlcon_file}\n")
    sbe_header.append("# file_type = ascii\n")
    sbe_header.append("*END*\n")

    with open(path, "w", encoding="utf-8") as f:
        f.writelines(sbe_header)

    rounded.to_csv(
        path,
        sep=' ',
        header=False,
        index=False,
        mode="a",
        na_rep="nan",
    )
