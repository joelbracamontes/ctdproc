import datetime

import pandas as pd

from .utilities import extract_sensor_array_xml

# Always written: P/T/C/salinity - caldip only needs these.
SBE_NAMES = [
    ('pressure', 'prDM', 'Pressure, Digiquartz', 'db'),
    ('temperature', 't090C', 'Temperature', 'ITS-90, deg C'),
    ('temperature2', 't190C', 'Temperature, 2', 'ITS-90, deg C'),
    ('conductivity', 'c0S/m', 'Conductivity', 'S/m'),
    ('conductivity2', 'c1S/m', 'Conductivity, 2', 'S/m'),
    # salinity/salinity2: recomputed from the final corrected conductivity
    # by apply_slope_correction (pipeline.py) - only true because slope_corr
    # is the last conductivity-touching step in every real config; if that
    # ever changes, this would need recomputing here instead.
    ('salinity', 'sal00', 'Salinity, Practical', 'PSU'),
    ('salinity2', 'sal11', 'Salinity, Practical, 2', 'PSU'),
]

# Real Sea-Bird names/units for the convert_optional columns.
# fluorescence/uvp6 keep their raw column name - no fixed real name exists.
OPTIONAL_SBE_NAMES = {
    'oxygen': ('sbeox0ML_L', 'Oxygen, SBE 43', 'mL/L'),
    'chlorophyll': ('flECO-AFL', 'Fluorescence, WET Labs ECO-AFL', 'mg/m^3'),
    'turbidity': ('turbWETntu0', 'Turbidity, WET Labs ECO', 'NTU'),
    'ph': ('ph', 'pH', ''),
    'transmittance': ('CStarTr0', 'Beam Transmission, WET Labs C-Star', '%'),
    'par': ('par_log', 'PAR/Irradiance, Biospherical/Licor', 'umol photons/m^2/s'),
    'spar': ('spar', 'SPAR/Surface Irradiance', 'umol photons/m^2/s'),
}


def write_cnv(path, data, head, ref_time, xmlcon_file, hex_file, interval,
              bad_flag_value, decimales, ctdproc_version, convert_optional,
              comment_lines=()):
    """Write a cast as a Sea-Bird-style .cnv: '# name' header, then '*END*',
    then whitespace-separated data.

    INPUT:
      path             =  output file                                    [ str or Path ]
      data             =  cast data, without the 'flag' column            [ DataFrame ]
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
                start_time = line.split('=')[1].strip()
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
    if 'latitude' in data.columns and pd.notna(data['latitude'].iloc[0]):
        lat = float(data['latitude'].iloc[0])
        lat_deg = int(lat)
        lat_min = abs(lat - lat_deg) * 60.0
        sbe_header.append(f"** Latitude: {lat_deg} {lat_min:.4f}\n")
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
