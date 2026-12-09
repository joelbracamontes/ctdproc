"""CTD values at the bottle stops, paired with the bottle salinity of each bottle."""

import gsw
import numpy as np
import pandas as pd

from .load import convert_data, load_raw_data
from .pipeline import apply_align, apply_celltm, apply_low_filter, apply_wild_edit
from .processing import bottle_avg
from .utilities import bl_reader

BAD_FLAG_VALUE = np.float64(-9.99e-29)


def collect_bottle_pairs(
    config,
    data_salt,
    data_dir,
    sample_interval,
    scan_offset,
    scan_duration,
    temperature_sensor,
    conductivity_sensor,
):
    """Pair each bottle salinity with the CTD values averaged over its closing window.

    Every cast named in data_salt is read from data_dir (.hex, .XMLCON and .bl), run
    through the align, low_filter, wild_edit and celltm steps of the config's
    features list, and averaged over the window before each bottle closure. The bottle
    salinity is turned into conductivity at the CTD's own temperature and pressure.

    INPUT:
      config               =  parsed finder YAML, only its 'features' list is used   [ dict ]
      data_salt            =  one row per bottle: Station, No_bottle, Sal_avg          [ DataFrame ]
      data_dir             =  folder holding each cast's .hex, .XMLCON and .bl          [ Path ]
      sample_interval      =  CTD sample interval                                       [ s ]
      scan_offset          =  window start, before the bottle closure                    [ s ]
      scan_duration        =  window length                                              [ s ]
      temperature_sensor   =  temperature column used at the bottle, e.g. 'temperature'   [ str ]
      conductivity_sensor  =  conductivity column used at the bottle, e.g. 'conductivity'  [ str ]

    OUTPUT:
      one row per row of data_salt, in the same order, with the columns Station,
      No_bottle, pressure [dbar], temperature [C], conductivity [S/m] (CTD) and
      conductivity_bottle [S/m] (from the bottle salinity)                                 [ DataFrame ]
    """
    stations = {}
    for station in data_salt["Station"].unique():
        raw_data = load_raw_data(data_dir / (station + ".hex"))
        data = convert_data(
            raw_data,
            data_dir / (station + ".XMLCON"),
            sample_interval,
            convert_optional=False,
        )
        data["scan"] = data.index
        for step in config.get("features") or []:
            name = step.get("name")
            if name == "align":
                data, _ = apply_align(data, step, sample_interval, BAD_FLAG_VALUE)
            elif name == "low_filter":
                data, _ = apply_low_filter(data, step, sample_interval)
            elif name == "wild_edit":
                data, _ = apply_wild_edit(data, step, BAD_FLAG_VALUE)
            elif name == "celltm":
                data, _ = apply_celltm(data, step, sample_interval, BAD_FLAG_VALUE)
        bl_data = bl_reader(data_dir / (station + ".bl"))
        averaged = bottle_avg(data, bl_data, scan_offset, scan_duration, sample_interval)
        stations[station] = averaged.set_index("bottle")

    n = data_salt.shape[0]
    conductivity = np.zeros(n)
    temperature = np.zeros(n)
    pressure = np.zeros(n)
    for k in range(n):
        at_bottle = stations[data_salt["Station"].iloc[k]].loc[
            data_salt["No_bottle"].iloc[k]
        ]
        conductivity[k] = at_bottle[conductivity_sensor]
        temperature[k] = at_bottle[temperature_sensor]
        pressure[k] = at_bottle["pressure"]

    conductivity_bottle = (
        gsw.C_from_SP(data_salt["Sal_avg"].values, temperature, pressure) / 10
    )
    return pd.DataFrame(
        {
            "Station": data_salt["Station"].values,
            "No_bottle": data_salt["No_bottle"].values,
            "pressure": pressure,
            "temperature": temperature,
            "conductivity": conductivity,
            "conductivity_bottle": conductivity_bottle,
        }
    )
