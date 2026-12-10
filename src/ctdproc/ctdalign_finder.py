def ctdalign_finder(yaml_file, data_dir=None, output_dir=None):
    """Measure the time lag between a lead/lag variable pair across a range
    of casts, via crosshigh's cross-correlation.

    INPUT:
      yaml_file   =  path to an alignment-finder YAML config    [ str or Path ]
      data_dir    =  override config's constants.data_dir, or None to
                      use the config value (or '../data' if absent)     [ str or Path or None ]
      output_dir  =  override config's constants.output_dir, or None to
                      use the config value (or '.' if absent)            [ str or Path or None ]

    OUTPUT:
      writes alignment_report.csv (per-cast and campaign-average
      lag offsets, and the correlation at each lag); no return value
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

    import seabirdscientific.conversion as conv
    import seabirdscientific.instrument_data as id_sbs
    import seabirdscientific.processing as proc

    from .load import load_raw_data, convert_data
    from .parsers import CTDCoefficients, load_xmlcon
    from .processing import (
        filt_interp,
        crosshigh,
        check_step_lists,
        validate_features,
        oxygen_as_voltage,
        steps_with_oxygen_voltage,
    )
    from .utilities import extract_head_hex, add_timestamp
    from .pipeline import (
        apply_low_filter,
        apply_wild_edit,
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

    offset_alignment_values = []
    step = config.get("alignment_settings",{})
    check_step_lists(
        "alignment_settings",
        variable_lead=step.get("variable_lead", []),
        variable_lag=step.get("variable_lag", []),
        max_lag=step.get("max_lag", []),
        pressure_upper=step.get("pressure_upper", []),
        pressure_lower=step.get("pressure_lower", []),
    )
    # 'align'/'celltm'/'slope_corr' are deliberately not valid here - this finder's
    # whole job is to determine the align offset, so pre-applying it would be
    # circular, and celltm/slope_corr normally come after alignment in the usual
    # fitting order (align -> celltm -> slope, see README).
    validate_features(config.get('features'), ['low_filter', 'wild_edit'])
    for j in list(range(config['constants']['ind'][0],config['constants']['ind'][1]+1)):

        base = config['constants']['name']+'_'+str(j).zfill(3)
        raw_data = load_raw_data(data_dir / (base+'.hex'))
        core = {'pressure', 'temperature', 'conductivity', 'temperature2', 'conductivity2'}
        wanted = set(oxygen_as_voltage(step.get("variable_lead", []))) | set(oxygen_as_voltage(step.get("variable_lag", [])))
        data = convert_data(raw_data, data_dir / (base+'.xmlcon'), sample_interval, convert_optional=not wanted <= core, convert_oxygen=False)

        for feat in steps_with_oxygen_voltage(config.get('features')):
            func_name = feat.get('name')
            if func_name == 'low_filter':
                data, log = apply_low_filter(data,feat,sample_interval,)
            elif func_name == 'wild_edit':
                data, log = apply_wild_edit(data,feat,BAD_FLAG_VALUE,)

        for var_lead, var_lag, max_lag, pre_up,pre_lo in zip(

                step.get("variable_lead", []),
                step.get("variable_lag", []),
                step.get("max_lag",[]),
                step.get("pressure_upper",[]),
                step.get("pressure_lower",[])
                ):
            print(var_lead,var_lag,max_lag,pre_up,pre_lo)

            func_name = step.get('name')
            r_up,lag_up,r_dn,lag_dn=crosshigh(data,['pressure']+oxygen_as_voltage([var_lead,var_lag]),
                                      max_lag,pre_up,pre_lo,sample_interval,True)

            # crosshigh's raw sign is backwards for align_ctd's offset convention:
            # crosshigh returns negative when var_lag is physically behind var_lead
            # (the real conductivity-cell-lag case), but align_ctd's offset needs a
            # positive value to pull a lagging series forward into alignment. Negate
            # here so alignment_report.csv's values can be pasted directly into a
            # config's `offset:` list.
            lg_dn = -lag_dn
            lg_up = -lag_up

            offset_alignment_values.append({
             'cast_no': j,
             'variable_lead': var_lead,
             'variable_lag': var_lag,
             'lag_down_cast': lg_dn,
             'lag_up_cast': lg_up,
             'r_down_cast': r_dn,
             'r_up_cast': r_up
             })


    df_lags = pd.DataFrame(offset_alignment_values)



    df_means = df_lags.groupby(['variable_lead', 'variable_lag'])[['lag_down_cast', 'lag_up_cast', 'r_down_cast', 'r_up_cast']].mean().reset_index()
    df_means['cast_no'] = 'AVERAGE'

    df_means = df_means[['cast_no', 'variable_lead', 'variable_lag', 'lag_down_cast', 'lag_up_cast', 'r_down_cast', 'r_up_cast']]


    with open(output_dir / 'alignment_report.csv', 'w', encoding='utf-8') as f:
        f.write("# === DETAILED LOG PER CAST ===\n")
        df_lags.to_csv(f, index=False)
    
        f.write("\n# === CAMPAIGN SUMMARY AVERAGES ===\n")
        df_means.to_csv(f, index=False)

import sys
def main():
    if len(sys.argv) != 2:

        print("Usage: python -m ctdproc.ctdalign_finder config_align.yaml")
        sys.exit(1)
        
    yaml_file = sys.argv[1]
    ctdalign_finder(yaml_file)
if __name__ == "__main__":
    main()
