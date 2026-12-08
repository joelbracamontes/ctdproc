import logging
logger = logging.getLogger(__name__)
import datetime as datetime
import pandas as pd


def extract_head_hex(
    hex_file: str
) -> list:
    """Extract header lines from a .hex file.

    INPUT:
      hex_file  =  path to a raw .hex file          [ str ]

    OUTPUT:
      header lines, up to '*END*'                     [ list[str] ]
    """
    for_heading = []

    with open(hex_file, "r", encoding="latin-1") as file:
        for line in file:

            if line.startswith("*END*"):
                break


            if not line.strip():
                continue


            for_heading.append(line)
    return for_heading


def extract_sensor_array_xml(xmlcon_file: str) -> list:
    """Extract the <SensorArray>...</SensorArray> block from a .XMLCON file
    (serial numbers, calibration dates, coefficients - everything under it),
    as raw text lines for embedding in a .cnv header.

    INPUT:
      xmlcon_file  =  path to a .XMLCON file          [ str or Path ]

    OUTPUT:
      lines from <SensorArray ...> through </SensorArray>, each prefixed
      "# " and newline-terminated, or [] if not found     [ list[str] ]
    """
    with open(xmlcon_file, "r", encoding="latin-1") as f:
        text = f.read()
    start = text.find("<SensorArray")
    end = text.find("</SensorArray>")
    if start == -1 or end == -1:
        return []
    end += len("</SensorArray>")
    return [f"# {line}\n" for line in text[start:end].splitlines()]


# The three clocks the raw hex header records, as (header field, short name).
HEADER_CLOCKS = (
    ("System UpLoad Time", "system_upload"),
    ("NMEA UTC (Time)", "nmea_utc"),
    ("System UTC", "system_utc"),
)


def extract_header_times(header):
    """Read the cast start times that the raw hex header records for each clock.

    The deck unit clock ('System UpLoad Time'), the GPS clock ('NMEA UTC (Time)')
    and the acquisition computer clock ('System UTC') generally differ by a few
    seconds. A clock that is missing from the header, or whose time cannot be read,
    is left out.

    INPUT:
      header  =  header lines from extract_head_hex                      [ list[str] ]

    OUTPUT:
      start time of each clock found, keyed 'system_upload', 'nmea_utc' and
      'system_utc'                                                  [ dict of datetime ]
    """
    found = {}
    for line in header:
        text = line.lstrip("* ").rstrip()
        for field, name in HEADER_CLOCKS:
            if text.startswith(field) and "=" in text and name not in found:
                stamp = " ".join(text.split("=", 1)[1].split())
                try:
                    found[name] = datetime.datetime.strptime(stamp, '%b %d %Y %H:%M:%S')
                except ValueError:
                    pass
    return {name: found[name] for _, name in HEADER_CLOCKS if name in found}


def add_timestamp(ref_time, header, scans, sample_interval):
    """Convert a scan index into a Julian day-of-year timestamp.

    INPUT:
      ref_time         =  header field naming the cast start time
                          (e.g. "NMEA UTC (Time)")               [ str ]
      header           =  header lines from extract_head_hex      [ list[str] ]
      scans            =  scan index                               [ scans ]
      sample_interval  =  time between scans                        [ s ]

    OUTPUT:
      day-of-year, Jan 1 00:00 = 1.0                          [ float ]
    """
    for linea in header:
        if ref_time in linea:
            string_date = linea.split('=')[1].strip()
            init_date = datetime.datetime.strptime(string_date, '%b %d %Y %H:%M:%S')
            break
    base_tojul=(init_date-datetime.datetime(init_date.year,1,1)).total_seconds()
    julian_stamp_time=((base_tojul + (scans * sample_interval)) / 86400.0) + 1.0
    return julian_stamp_time


def bl_reader(bl_file):
    """Read an SBE .bl (bottle log) file into a DataFrame.

    INPUT:
      bl_file  =  path to a .bl file                 [ str or Path ]

    OUTPUT:
      sequence, position, datetime_utc, start_scan,
      end_scan - one row per bottle                     [ DataFrame ]
    """
    df_bl= pd.read_csv(
        bl_file,
        sep = ',',
        comment = '*',
        header = 1,
        skipinitialspace = True,
        names = ['sequence','position','datetime_utc','start_scan','end_scan'],
    )
    return df_bl