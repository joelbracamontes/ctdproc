"""Conductivity fits against bottle salinity, after ctdcal.

For each temperature/conductivity sensor pair the bottle minus CTD conductivity is fitted
by a ladder of nested models (gain, offset, offset + pressure, gain + offset, gain +
offset + pressure, optionally with temperature), so the report shows which terms the
data support before any is applied. The method follows ctdcal
(https://github.com/SIO-ODF/ctdcal), Copyright (c) 2017-2025, The SIO-ODF working group
and contributors, BSD 3-clause. This is an independent re-implementation, not affiliated
with or endorsed by its authors. See THIRD_PARTY_NOTICES.md.
"""

import sys

import numpy as np
import pandas as pd

from .residual_fit import (
    COEF_NAMES,
    MODELS,
    VIF_WARNING,
    correction,
    depth_band_flags,
    design_matrix,
    fit_model,
    nested_f_p_value,
    sigma_clip,
    two_pass_clip,
    variance_inflation,
)

OUTLIER_RULES = ("sigma_clip", "two_pass")
LADDER = ("gain", "offset", "offset_P", "gain_offset", "gain_offset_P")


def read_settings(block):
    """Fill in and check the ctdcalfit_settings block of a finder config.

    INPUT:
      block  =  the ctdcalfit_settings mapping from the YAML              [ dict ]

    OUTPUT:
      the block with every optional key present: fit_pressure_range (None),
      outlier_rule ('sigma_clip'), outlier_sigma (3.0), outlier_model ('gain'),
      include_temperature (False); raises ValueError on an unknown value   [ dict ]
    """
    settings = dict(block or {})
    settings.setdefault("fit_pressure_range", None)
    settings.setdefault("outlier_rule", "sigma_clip")
    settings.setdefault("outlier_sigma", 3.0)
    settings.setdefault("outlier_model", "gain")
    settings.setdefault("include_temperature", False)

    if settings["outlier_rule"] not in OUTLIER_RULES:
        raise ValueError(
            f"config error: ctdcalfit_settings.outlier_rule = {settings['outlier_rule']!r}; "
            f"valid options are {list(OUTLIER_RULES)}"
        )
    if settings["outlier_model"] not in MODELS:
        raise ValueError(
            f"config error: ctdcalfit_settings.outlier_model = {settings['outlier_model']!r}; "
            f"valid options are {list(MODELS)}"
        )
    limits = settings["fit_pressure_range"]
    if limits is not None and (len(limits) != 2 or not limits[0] < limits[1]):
        raise ValueError(
            "config error: ctdcalfit_settings.fit_pressure_range must be [lowest, highest] "
            f"in dbar with lowest < highest, got {limits!r}"
        )
    if settings["outlier_model"] == "gain_offset_P_T" and not settings["include_temperature"]:
        raise ValueError(
            "config error: ctdcalfit_settings.outlier_model = 'gain_offset_P_T' needs "
            "include_temperature: true"
        )
    return settings


def fit_ladder(pairs, settings):
    """Fit the ladder of models to one sensor pair's bottle table.

    A bottle is a candidate when its pressure, temperature, CTD conductivity and bottle
    conductivity are finite and its pressure is inside fit_pressure_range (when given).
    Outliers are then removed from the candidates by the configured rule, once, so that
    every model is fitted to the same bottles and the models can be compared.

    INPUT:
      pairs     =  bottle table from collect_bottle_pairs: pressure, temperature,
                   conductivity, conductivity_bottle                     [ DataFrame ]
      settings  =  output of read_settings                                  [ dict ]

    OUTPUT:
      summary  =  one row per model: counts, coefficients with standard errors, gain,
                  rms before and after, sigma, F-test p-values, variance inflation  [ DataFrame ]
      detail   =  one row per bottle: residual before, whether it was used or an
                  outlier, and per model the residual after and the flag         [ DataFrame ]
    """
    p = pairs["pressure"].to_numpy(dtype=float)
    t = pairs["temperature"].to_numpy(dtype=float)
    c = pairs["conductivity"].to_numpy(dtype=float)
    cb = pairs["conductivity_bottle"].to_numpy(dtype=float)
    y = cb - c

    finite = np.isfinite(p) & np.isfinite(t) & np.isfinite(c) & np.isfinite(cb)
    limits = settings["fit_pressure_range"]
    in_range = np.ones(len(y), dtype=bool) if limits is None else (p >= limits[0]) & (p <= limits[1])
    candidate = finite & in_range

    models = list(LADDER) + (["gain_offset_P_T"] if settings["include_temperature"] else [])

    outlier = np.zeros(len(y), dtype=bool)
    index = np.flatnonzero(candidate)
    if len(index) > 0:
        if settings["outlier_rule"] == "sigma_clip":
            x = design_matrix(MODELS[settings["outlier_model"]], p[index], c[index], t[index])
            kept = sigma_clip(y[index], x, n_sigma=settings["outlier_sigma"])
        else:
            kept = two_pass_clip(y[index])
        outlier[index[~kept]] = True
    used = candidate & ~outlier

    fits = {m: fit_model(m, y[used], p[used], c[used], t[used]) for m in models}
    n = int(used.sum())
    rss_none = float(np.sum(y[used] ** 2))
    rms_before = float(np.sqrt(rss_none / n)) if n > 0 else float("nan")

    rows = []
    for name in models:
        fit = fits[name]
        terms = MODELS[name]
        row = {
            "model": name,
            "n_candidates": int(candidate.sum()),
            "n_outliers": int(outlier.sum()),
            "n_used": n,
            "n_params": fit["k"],
        }
        for coef_name in COEF_NAMES.values():
            row[coef_name] = fit[coef_name]
        for coef_name in COEF_NAMES.values():
            row["se_" + coef_name] = fit["se_" + coef_name]
        row["gain"] = 1 + fit["cc1"] if "C" in terms else float("nan")
        row["rms_before"] = rms_before
        row["rms_after"] = fit["rms_after"]
        row["sigma"] = fit["sigma"]
        row["p_vs_none"] = nested_f_p_value(rss_none, 0, fit["rss"], fit["k"], n)
        if "C" in terms and name != "gain":
            row["p_vs_gain"] = nested_f_p_value(
                fits["gain"]["rss"], 1, fit["rss"], fit["k"], n
            )
        else:
            row["p_vs_gain"] = float("nan")

        predictors = [t_ for t_ in terms if t_ != "1"]
        values = {"P": p[used], "C": c[used], "T": t[used]}
        factors = (
            variance_inflation({k_: values[k_] for k_ in predictors})
            if len(predictors) >= 2 and n > 2 and "1" in terms
            else {}
        )
        for term in ("P", "C", "T"):
            row["vif_" + term] = factors.get(term, float("nan"))
        worst = max(factors.values()) if factors else float("nan")
        row["max_vif"] = worst
        row["vif_warning"] = bool(worst > VIF_WARNING) if factors else False
        rows.append(row)

    detail = pd.DataFrame(
        {
            "Station": pairs["Station"].to_numpy(),
            "No_bottle": pairs["No_bottle"].to_numpy(),
            "pressure": p,
            "temperature": t,
            "conductivity": c,
            "conductivity_bottle": cb,
            "residual": y,
            "in_pressure_range": in_range,
            "outlier": outlier,
            "used": used,
        }
    )
    for name in models:
        left = y - correction(fits[name], p, c, t)
        flags = depth_band_flags(left, p)
        flags[outlier] = 4
        detail["resid_" + name] = left
        detail["flag_" + name] = flags
    return pd.DataFrame(rows), detail


def _parse_interval(value):
    """Sample interval in seconds from a number or a fraction such as '1/24'."""
    if isinstance(value, str):
        numerator, denominator = value.split("/")
        return float(numerator) / float(denominator)
    return float(value)


def _plot_pair(detail, summary, temperature_sensor, conductivity_sensor, path):
    """Residual against pressure before and after each model, one panel each."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    models = list(summary["model"])
    panels = [("raw", "residual", None)] + [
        (m, "resid_" + m, "flag_" + m) for m in models
    ]
    columns = 4
    rows = int(np.ceil(len(panels) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(4 * columns, 4.2 * rows), sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, (label, column, flag_column) in zip(axes, panels):
        scale = 10.0  # S/m to mS/cm
        used = detail["used"].to_numpy()
        outlier = detail["outlier"].to_numpy()
        other = ~used & ~outlier
        x = detail[column].to_numpy() * scale
        press = detail["pressure"].to_numpy()
        ax.plot(x[used], press[used], ".", color="tab:blue", label="used")
        if flag_column is not None:
            questionable = used & (detail[flag_column].to_numpy() == 3)
            ax.plot(x[questionable], press[questionable], "o", mfc="none", color="tab:orange", label="flag 3")
        if outlier.any():
            ax.plot(x[outlier], press[outlier], "x", color="tab:red", label="outlier")
        if other.any():
            ax.plot(x[other], press[other], ".", color="0.6", label="not fitted")
        ax.axvline(0, color="black", linewidth=0.8)
        reach = np.abs(x[used]).max() if used.any() else 0.0
        limit = max(1.5 * reach, 0.005)
        ax.set_xlim(-limit, limit)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        off_scale = int((outlier & (np.abs(x) > limit)).sum())
        if off_scale:
            ax.text(0.02, 0.02, f"{off_scale} outlier(s) off scale", transform=ax.transAxes, fontsize=8, color="tab:red")
        if label == "raw":
            title = "before"
        else:
            sigma = summary.loc[summary["model"] == label, "sigma"].iloc[0] * scale
            title = f"{label}\nsigma = {sigma:.4f} mS/cm"
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("bottle - CTD conductivity (mS/cm)")
        ax.grid(True, linestyle=":", alpha=0.5)
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    axes[0].set_ylabel("pressure (dbar)")
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle(f"Conductivity residual vs pressure | Temp={temperature_sensor} | Cond={conductivity_sensor}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def ctdcalfit_finder(yaml_file, data_dir=None, output_dir=None):
    """Fit a ladder of conductivity correction models per sensor pair against bottle salinity.

    INPUT:
      yaml_file   =  path to a ctdcalfit-finder YAML config                    [ str or Path ]
      data_dir    =  override config's constants.data_dir, or None to use the
                     config value (or '../data' if absent)                       [ str or Path or None ]
      output_dir  =  override config's constants.output_dir, or None to use the
                     config value (or '.' if absent)                              [ str or Path or None ]

    OUTPUT:
      writes ctdcalfit_report.csv (summary per model, then a detailed per-bottle log)
      and one residual-vs-pressure figure per sensor pair; no return value
    """
    import warnings
    from pathlib import Path

    import yaml

    warnings.filterwarnings("ignore", category=FutureWarning, module="seabirdscientific")

    from .bottle_pairs import collect_bottle_pairs
    from .processing import check_step_lists, validate_features

    with open(yaml_file, "r") as file:
        config = yaml.safe_load(file)
    constants = config["constants"]
    sample_interval = _parse_interval(constants["sample_interval"])
    data_dir = Path(data_dir if data_dir is not None else constants.get("data_dir", "../data"))
    output_dir = Path(output_dir if output_dir is not None else constants.get("output_dir", "."))
    output_dir.mkdir(parents=True, exist_ok=True)

    block = config.get("ctdcalfit_settings", {})
    settings = read_settings(block)
    check_step_lists(
        "ctdcalfit_settings",
        scan_offset=block.get("scan_offset", []),
        scan_duration=block.get("scan_duration", []),
        temperature_sensors=block.get("temperature_sensors", []),
        conductivity_sensors=block.get("conductivity_sensors", []),
    )
    validate_features(config.get("features"), ["align", "low_filter", "wild_edit", "celltm"])

    data_salt = pd.read_csv(block["bottle_sal_file"])
    data_salt["No_bottle"] = data_salt["No_bottle"].astype(int)

    summaries = []
    details = []
    for offset, duration, temperature, conductivity in zip(
        block["scan_offset"],
        block["scan_duration"],
        block["temperature_sensors"],
        block["conductivity_sensors"],
    ):
        pairs = collect_bottle_pairs(
            config, data_salt, data_dir, sample_interval, offset, duration, temperature, conductivity
        )
        summary, detail = fit_ladder(pairs, settings)
        summary.insert(0, "conductivity_sensor", conductivity)
        summary.insert(0, "temperature_sensor", temperature)
        detail.insert(0, "conductivity_sensor", conductivity)
        detail.insert(0, "temperature_sensor", temperature)
        summaries.append(summary)
        details.append(detail)

        _plot_pair(detail, summary, temperature, conductivity, output_dir / f"ctdcalfit_residuals_{conductivity}.png")

        warned = summary.loc[summary["vif_warning"], "model"].tolist()
        if warned:
            print(
                f"{conductivity}: variance inflation above {VIF_WARNING:g} in {warned}; "
                "the coefficients of those models are not separately determined"
            )

    with open(output_dir / "ctdcalfit_report.csv", "w", encoding="utf-8", newline="") as f:
        f.write("# === FIT SUMMARY PER SENSOR PAIR AND MODEL (coefficients in S/m, C_corrected = C + c0 + cp1*P + cc1*C + ct1*T) ===\n")
        pd.concat(summaries, ignore_index=True).to_csv(f, index=False, lineterminator="\n")
        f.write("\n# === DETAILED LOG PER STATION / BOTTLE / SENSOR PAIR (flags: 2 good, 3 questionable, 4 outlier, 9 missing) ===\n")
        pd.concat(details, ignore_index=True).to_csv(f, index=False, lineterminator="\n")


def main():
    if len(sys.argv) != 2:
        print("Usage: python -m ctdproc.ctdcalfit_finder config_ctdcalfit.yaml")
        sys.exit(1)
    ctdcalfit_finder(sys.argv[1])


if __name__ == "__main__":
    main()
