def slopecorrection_finder(yaml_file, data_dir=None, output_dir=None):
    """Fit a per-sensor-pair conductivity slope (gain) correction from CTD
    vs. bottle/salinometer comparisons, using iterative 3-sigma outlier
    rejection.

    INPUT:
      yaml_file   =  path to a slope-correction-finder YAML config    [ str or Path ]
      data_dir    =  override config's constants.data_dir, or None to
                      use the config value (or '../data' if absent)     [ str or Path or None ]
      output_dir  =  override config's constants.output_dir, or None to
                      use the config value (or '.' if absent)            [ str or Path or None ]

    OUTPUT:
      writes slope_report.csv (summary + detailed per-bottle log) and
      two ratio plots per sensor pair; no return value
    """

    import yaml
    import warnings

    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
        module="seabirdscientific"
    )

    import datetime as datetime
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    import seabirdscientific.conversion as conv
    import seabirdscientific.instrument_data as id_sbs
    import seabirdscientific.processing as proc

    from .bottle_pairs import collect_bottle_pairs
    from .processing import (
        slope_for_correction,
        check_step_lists,
        validate_features,
    )
    from pathlib import Path

    with open(yaml_file, "r") as file:
        config = yaml.safe_load(file)
    if type(config['constants']['sample_interval'])==str:
        numi,denomi=config['constants']['sample_interval'].split('/')
        sample_interval=float(numi)/float(denomi)
    BAD_FLAG_VALUE = np.float64(-9.99e-29)
    data_dir = Path(data_dir if data_dir is not None else config['constants'].get('data_dir', '../data'))
    output_dir = Path(output_dir if output_dir is not None else config['constants'].get('output_dir', '.'))
    output_dir.mkdir(parents=True, exist_ok=True)
    a_b_stations_m_values = []
    detailed_points = []
    slope_step = config.get("slope_settings",{})
    check_step_lists(
        "slope_settings",
        scan_offset=slope_step.get("scan_offset", []),
        scan_duration=slope_step.get("scan_duration", []),
        temperature_sensors=slope_step.get("temperature_sensors", []),
        conductivity_sensors=slope_step.get("conductivity_sensors", []),
    )
    validate_features(config.get('features'), ['align', 'low_filter', 'wild_edit', 'celltm'])
    data_salt_name = slope_step.get("bottle_sal_file",[])
    data_salt = pd.read_csv(data_salt_name)
    data_salt['No_bottle'] = data_salt['No_bottle'].astype(int)
    for offset, duration, temp, cond in zip(
            

            slope_step.get("scan_offset",[]),
            slope_step.get("scan_duration",[]),
            slope_step.get("temperature_sensors",[]),
            slope_step.get("conductivity_sensors",[])


            ):
        
        print(data_salt,temp,cond,offset,duration)
        pairs = collect_bottle_pairs(
            config, data_salt, data_dir, sample_interval, offset, duration, temp, cond
        )
        a = pairs['conductivity'].to_numpy()
        b = pairs['conductivity_bottle'].to_numpy()  # S/m
        stations = data_salt['Station'].values
        bottles = data_salt['No_bottle'].values

        # Iterative outlier rejection on fit residuals (WHOI/ODF cruise-processing
        # convention): fit a slope, drop any bottle whose residual exceeds 3
        # standard deviations, refit, and repeat until nothing more is excluded.
        #
        # `slope_for_correction(a, b)` fits bottle conductivity as a function of
        # CTD conductivity (b ~= m*a), so residuals must be taken in that same
        # direction (b - m*a) - the reverse direction destabilizes the std
        # estimate and can collapse the iteration, excluding far more bottles
        # than are actually bad (observed on some years' sensor pairs, not others,
        # depending on how noisy that pair's comparison points are).
        ratio = a / b
        valid = ~np.isnan(ratio)
        OUTLIER_SIGMA = 3.0
        working = valid.copy()
        for _ in range(20):  # safety cap; converges in ~6-7 passes in practice
            a_iter = np.where(working, a, np.nan)
            m_iter = slope_for_correction(a_iter, b)
            residuals = b - m_iter * a
            std_resid = np.nanstd(residuals[working], ddof=1)
            if std_resid == 0 or np.isnan(std_resid):
                break
            new_outliers = working & (np.abs(residuals) > OUTLIER_SIGMA * std_resid)
            if not new_outliers.any():
                break
            working &= ~new_outliers
        is_outlier = valid & ~working

        a_clean = a.copy()
        a_clean[is_outlier] = np.nan  # slope_for_correction already NaN-masks internally
        m = slope_for_correction(a_clean, b)

        a_b_stations_m_values.append({
            'temperature_sensor': temp,
            'conductivity_sensor': cond,
            'slope_coefficient': m,
            'n_outliers_excluded': int(is_outlier.sum()),
            })

        for st, bt, c_ctd, c_btl, outl in zip(stations, bottles, a, b, is_outlier):
            detailed_points.append({
                'temperature_sensor': temp,
                'conductivity_sensor': cond,
                'Station': st,
                'No_bottle': bt,
                'CTD_conductivity_a': c_ctd,
                'Bottle_conductivity_b': c_btl,
                'outlier': bool(outl),
                })



        clean_labels = pd.Series(stations).str.replace(config['constants']['name']+'_', '')

        # Two figures per sensor pair: one with every point (outliers shown
        # in red) and one with the outliers removed from view entirely - the
        # slope line (m, already computed without outliers) is the same on
        # both, only what's drawn differs.
        fig, ax = plt.subplots(1, 1, figsize=(15, 5))
        ax.plot(clean_labels[~is_outlier], ratio[~is_outlier], '.', markersize=8, color='blue', label='Bottle Ratios (a/b)')
        if is_outlier.any():
            ax.plot(clean_labels[is_outlier], ratio[is_outlier], 'o', markersize=8, color='red',
                    label=f'Outliers excluded from fit (n={int(is_outlier.sum())})')
        ax.axhline(y=1.0, color='black', linestyle='-', linewidth=1)
        ax.axhline(y=m, color='green', linestyle='-.', linewidth=1.5, label=f'Calculated Slope m ({m:.6f})')
        ax.tick_params(axis='x', rotation=90, labelsize=8)
        ax.set_xlabel('Stations')
        ax.set_ylabel('Ratio CTD / Salinometer')
        ax.set_title(f'Conductivity Ratio Validation & Slope Report (all data)\nSensor Configuration: Temp={temp} | Cond={cond}')
        ax.legend(loc='upper right')
        ax.grid(True, linestyle=':', alpha=0.5)
        plt.tight_layout()
        plt.savefig(output_dir / f"Conductivity_ratio_report_{cond}_all.png", dpi=150)
        plt.close()

        fig, ax = plt.subplots(1, 1, figsize=(15, 5))
        ax.plot(clean_labels[~is_outlier], ratio[~is_outlier], '.', markersize=8, color='blue', label='Bottle Ratios (a/b)')
        ax.axhline(y=1.0, color='black', linestyle='-', linewidth=1)
        ax.axhline(y=m, color='green', linestyle='-.', linewidth=1.5, label=f'Calculated Slope m ({m:.6f})')
        ax.tick_params(axis='x', rotation=90, labelsize=8)
        ax.set_xlabel('Stations')
        ax.set_ylabel('Ratio CTD / Salinometer')
        ax.set_title(f'Conductivity Ratio Validation & Slope Report (outliers removed, n={int(is_outlier.sum())})\nSensor Configuration: Temp={temp} | Cond={cond}')
        ax.legend(loc='upper right')
        ax.grid(True, linestyle=':', alpha=0.5)
        plt.tight_layout()
        plt.savefig(output_dir / f"Conductivity_ratio_report_{cond}_clean.png", dpi=150)
        plt.close()


    

    df_summary = pd.DataFrame(a_b_stations_m_values)
    df_detailed = pd.DataFrame(detailed_points)


    with open(output_dir / 'slope_report.csv', 'w', encoding='utf-8') as f:
        f.write("# === CAMPAIGN SUMMARY AVERAGES (COMPUTED PARAMETERS) ===\n")
        df_summary.to_csv(f, index=False)

        f.write("\n# === DETAILED LOG PER STATION / BOTTLE / SENSOR ===\n")
        df_detailed.to_csv(f, index=False)





import sys
def main():
    if len(sys.argv) != 2:

        print("Usage: python -m ctdproc.slopecorrection_finder config_saltcorr.yaml")
        sys.exit(1)
        
    yaml_file = sys.argv[1]
    slopecorrection_finder(yaml_file)
if __name__ == "__main__":
    main()
