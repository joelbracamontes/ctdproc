"""Plots of one cast of a processing config, to look at the data and debug the steps."""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

warnings.filterwarnings("ignore", category=FutureWarning, module="seabirdscientific")

from ctdproc.load import load_raw_data, convert_data
from ctdproc.parsers import load_xmlcon
from ctdproc.pipeline import (
    apply_align,
    apply_wild_edit,
    apply_low_filter,
    apply_celltm,
    apply_slope_correction,
    apply_cond_polyfit,
    apply_loop_edit,
    apply_salinity,
    apply_oxygen,
)
from ctdproc.processing import (
    validate_features,
    check_one_conductivity_correction,
    steps_with_oxygen_voltage,
)

BAD_FLAG_VALUE = np.float64(-9.99e-29)
BLUE = "#2a78d6"
ORANGE = "#eb6834"
GRAY = "#a5a49d"
RED = "#d03b3b"


def read_cast(yaml_file, cast, top, bottom, data_dir=None, output_dir=None):
    """Convert one cast of a config, without applying any step.

    INPUT:
      yaml_file   =  processing YAML config                       [ str or Path ]
      cast        =  cast number                                  [ int ]
      top         =  shallowest pressure to plot                  [ dbar ]
      bottom      =  deepest pressure to plot                     [ dbar ]
      data_dir    =  override config's constants.data_dir         [ str or Path or None ]
      output_dir  =  override config's constants.output_dir       [ str or Path or None ]

    OUTPUT:
      data             =  cast data                               [ DataFrame ]
      steps            =  steps of the config, without 'bin'      [ list[dict] ]
      sample_interval  =  time between scans                      [ s ]
      xmlcon           =  calibration file of the cast            [ Path ]
      png              =  start of the figure's path              [ Path ]
    """
    with open(yaml_file, "r") as file:
        config = yaml.safe_load(file)

    sample_interval = config["constants"]["sample_interval"]
    if type(sample_interval) == str:
        numi, denomi = sample_interval.split("/")
        sample_interval = float(numi) / float(denomi)

    validate_features(
        config.get("features"),
        ["align", "low_filter", "wild_edit", "celltm", "slope_corr", "cond_polyfit", "loop_edit", "bin"],
    )
    check_one_conductivity_correction(config.get("features"))
    steps = []
    for step in steps_with_oxygen_voltage(config.get("features") or []):
        if step["name"] != "bin":
            steps.append(step)

    data_dir = Path(data_dir if data_dir is not None else config["constants"].get("data_dir", "../data"))
    output_dir = Path(output_dir if output_dir is not None else config["constants"].get("output_dir", "."))
    output_dir.mkdir(parents=True, exist_ok=True)

    base = config["constants"]["name"] + "_" + str(cast).zfill(3)
    xmlcon = data_dir / (base + ".xmlcon")
    raw_data = load_raw_data(data_dir / (base + ".hex"))
    data = convert_data(raw_data, xmlcon, sample_interval, convert_optional=True, convert_oxygen=False)

    if not ((data["pressure"] >= top) & (data["pressure"] <= bottom)).any():
        raise ValueError(f"{base} has no scans between {top:g} and {bottom:g} dbar")

    return data, steps, sample_interval, xmlcon, output_dir / base


def apply_step(data, step, sample_interval):
    """Apply one step of the config's features list.

    INPUT:
      data             =  cast data                             [ DataFrame ]
      step             =  one entry of features                 [ dict ]
      sample_interval  =  time between scans                    [ s ]

    OUTPUT:
      data  =  updated cast data                                [ DataFrame ]
    """
    name = step["name"]
    print(name)

    if name == "align":
        data, log = apply_align(data, step, sample_interval, BAD_FLAG_VALUE)
    elif name == "wild_edit":
        data, log = apply_wild_edit(data, step, BAD_FLAG_VALUE)
    elif name == "low_filter":
        data, log = apply_low_filter(data, step, sample_interval)
    elif name == "celltm":
        data, log = apply_celltm(data, step, sample_interval, BAD_FLAG_VALUE)
    elif name == "slope_corr":
        data, log = apply_slope_correction(data, step, BAD_FLAG_VALUE)
    elif name == "cond_polyfit":
        data, log = apply_cond_polyfit(data, step, BAD_FLAG_VALUE)
    elif name == "loop_edit":
        data, log = apply_loop_edit(data, step, sample_interval, BAD_FLAG_VALUE)

    return data


def good_values(data, column, pressure, top, bottom):
    """A column as numbers, with NaN for flagged scans and outside top-bottom.

    INPUT:
      data      =  cast data                                    [ DataFrame ]
      column    =  column name                                  [ str ]
      pressure  =  pressure of each scan                        [ dbar ]
      top       =  shallowest pressure to keep                  [ dbar ]
      bottom    =  deepest pressure to keep                     [ dbar ]

    OUTPUT:
      values  =  one value per scan                             [ array ]
    """
    values = data[column].to_numpy(dtype=float, copy=True)

    values[np.abs(values) < 1e-20] = np.nan      # the bad flag, also after a gain
    values[(pressure < top) | (pressure > bottom)] = np.nan

    return values


def x_limits(values):
    """Axis limits that ignore the most extreme 1 % at each end."""
    low, high = np.nanpercentile(values, [1, 99])
    margin = 0.1 * (high - low)
    return low - margin, high + margin


def plot_cast(yaml_file, cast, top=10, bottom=7000, data_dir=None, output_dir=None):
    """Overview of one cast with all steps applied: profiles of downcast and
    upcast, sensor 1 minus sensor 2, and a T-S diagram.

    INPUT:
      yaml_file   =  processing YAML config                     [ str or Path ]
      cast        =  cast number                                [ int ]
      top         =  shallowest pressure to plot                [ dbar ]
      bottom      =  deepest pressure to plot                   [ dbar ]
      data_dir    =  override config's constants.data_dir       [ str or Path or None ]
      output_dir  =  override config's constants.output_dir     [ str or Path or None ]

    OUTPUT:
      saves <name>_<cast>_overview.png and opens a window; no return value
    """
    data, steps, sample_interval, xmlcon, png = read_cast(yaml_file, cast, top, bottom,
                                                          data_dir, output_dir)

    for step in steps:
        data = apply_step(data, step, sample_interval)

    data, log = apply_salinity(data, BAD_FLAG_VALUE)
    data, log = apply_oxygen(data, load_xmlcon(xmlcon), sample_interval, BAD_FLAG_VALUE)

    # split at the deepest scan
    deepest = int(np.argmax(data["pressure"].to_numpy()))
    down = data.iloc[:deepest + 1]
    up = data.iloc[deepest + 1:]

    variables = ["temperature", "conductivity", "salinity", "oxygen"]
    titles = ["Temperature (deg C)", "Conductivity (S/m)", "Salinity (PSU)", "Oxygen (mL/L)"]

    fig = plt.figure(figsize=(15, 9), layout="constrained")
    first = None

    # first row: the profiles
    for i, (var, title) in enumerate(zip(variables, titles)):
        x_down = good_values(down, var, down["pressure"], top, bottom)
        x_up = good_values(up, var, up["pressure"], top, bottom)
        both = np.concatenate([x_down, x_up])
        if np.isnan(both).all():      # sensor not on this CTD
            continue
        ax = fig.add_subplot(2, 4, i + 1, sharey=first)
        if first is None:
            first = ax
        ax.plot(x_down, down["pressure"], color=BLUE, linewidth=1, label="downcast")
        ax.plot(x_up, up["pressure"], color=ORANGE, linewidth=1, label="upcast")
        ax.set_xlim(x_limits(both))
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.set_ylabel("Pressure (dbar)")
            ax.legend()

    # second row: sensor 1 minus sensor 2
    for i, (var, title) in enumerate(zip(variables[:3], titles[:3])):
        ax = fig.add_subplot(2, 4, i + 5, sharey=first)
        diff_down = (good_values(down, var, down["pressure"], top, bottom)
                     - good_values(down, var + "2", down["pressure"], top, bottom))
        diff_up = (good_values(up, var, up["pressure"], top, bottom)
                   - good_values(up, var + "2", up["pressure"], top, bottom))
        # points, not lines: the scan-to-scan noise would fill the panel
        ax.plot(diff_down, down["pressure"], ".", color=BLUE, markersize=1)
        ax.plot(diff_up, up["pressure"], ".", color=ORANGE, markersize=1)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlim(x_limits(np.concatenate([diff_down, diff_up])))
        ax.locator_params(axis="x", nbins=4)
        ax.set_title("sensor 1 - 2: " + title)
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.set_ylabel("Pressure (dbar)")

    first.set_ylim(min(bottom, data["pressure"].max()), top)

    # T-S diagram
    ax = fig.add_subplot(2, 4, 8)
    for part, color in zip([down, up], [BLUE, ORANGE]):
        ax.plot(good_values(part, "salinity", part["pressure"], top, bottom),
                good_values(part, "temperature", part["pressure"], top, bottom),
                ".", color=color, markersize=2)
    ax.set_xlim(x_limits(good_values(data, "salinity", data["pressure"], top, bottom)))
    ax.set_xlabel("Salinity (PSU)")
    ax.set_ylabel("Temperature (deg C)")
    ax.set_title("T-S")
    ax.grid(True, alpha=0.3)

    fig.suptitle(png.name)
    fig.savefig(str(png) + "_overview.png", dpi=130)
    plt.show()
    plt.close(fig)


def plot_steps(yaml_file, cast, top=10, bottom=7000, data_dir=None, output_dir=None):
    """Downcast salinity before and after each step, and sensor 1 minus
    sensor 2 after each step. Zooming one panel zooms all of them.

    INPUT:
      yaml_file   =  processing YAML config                     [ str or Path ]
      cast        =  cast number                                [ int ]
      top         =  shallowest pressure to plot                [ dbar ]
      bottom      =  deepest pressure to plot                   [ dbar ]
      data_dir    =  override config's constants.data_dir       [ str or Path or None ]
      output_dir  =  override config's constants.output_dir     [ str or Path or None ]

    OUTPUT:
      saves <name>_<cast>_steps.png and opens a window; no return value
    """
    data, steps, sample_interval, xmlcon, png = read_cast(yaml_file, cast, top, bottom,
                                                          data_dir, output_dir)

    # keep a copy of the data after every step
    names = ["converted"]
    results = [apply_salinity(data.copy(), BAD_FLAG_VALUE)[0]]
    for step in steps:
        data = apply_step(data, step, sample_interval)
        names.append(step["name"])
        results.append(apply_salinity(data.copy(), BAD_FLAG_VALUE)[0])

    # every panel is drawn against the converted pressure, so scans line up
    deepest = int(np.argmax(results[0]["pressure"].to_numpy()))
    pressure = results[0]["pressure"].to_numpy()[:deepest + 1]

    fig, axes = plt.subplots(2, len(names), figsize=(2.7 * len(names), 9),
                             sharey=True, sharex="row", layout="constrained", squeeze=False)

    all_salinity = []
    all_differences = []
    previous = None

    for i, (name, result) in enumerate(zip(names, results)):
        down = result.iloc[:deepest + 1]
        salinity = good_values(down, "salinity", pressure, top, bottom)
        flagged = 0

        # top panel: salinity before and after this step
        ax = axes[0][i]
        if previous is not None:
            ax.plot(previous, pressure, color=GRAY, linewidth=2.5, label="before this step")
            # scans that had a value before this step and have none after it
            lost = np.isnan(salinity) & ~np.isnan(previous)
            if name == "loop_edit":
                lost = down["flag"].to_numpy() != 0
            flagged = int(lost.sum())
            ax.plot(previous[lost], pressure[lost], "x", color=RED, label="flagged by this step")
        ax.plot(salinity, pressure, color=BLUE, linewidth=0.9, label="after this step")
        ax.set_title(f"{name}\n{flagged} flagged")
        ax.grid(True, alpha=0.3)

        # bottom panel: sensor 1 minus sensor 2
        ax = axes[1][i]
        difference = salinity - good_values(down, "salinity2", pressure, top, bottom)
        ax.plot(difference, pressure, color=BLUE, linewidth=0.8)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"S1 - S2, std {np.nanstd(difference, ddof=1):.4f}")
        ax.grid(True, alpha=0.3)

        all_salinity.append(salinity)
        all_differences.append(difference)
        previous = salinity

    axes[0][0].set_xlim(x_limits(np.concatenate(all_salinity)))
    axes[1][0].set_xlim(x_limits(np.concatenate(all_differences)))
    axes[0][0].set_ylim(min(bottom, results[0]["pressure"].max()), top)
    axes[0][0].set_ylabel("Pressure (dbar)")
    axes[1][0].set_ylabel("Pressure (dbar)")
    axes[0][-1].legend()

    fig.suptitle(png.name + ", downcast salinity")
    fig.savefig(str(png) + "_steps.png", dpi=130)
    plt.show()
    plt.close(fig)
