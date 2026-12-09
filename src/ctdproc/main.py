def CTD_process(yaml_file, data_dir=None, output_dir=None):
    """Run the full per-cast CTD processing pipeline from a YAML config.

    INPUT:
      yaml_file   =  path to a cast-processing YAML config               [ str or Path ]
      data_dir    =  override config's constants.data_dir, or None to
                      use the config value (or '../data' if absent)        [ str or Path or None ]
      output_dir  =  override config's constants.output_dir, or None to
                      use the config value (or '.' if absent)               [ str or Path or None ]

    OUTPUT:
      writes one .cnv file (and/or per-bin files) per cast; no return value
    """
    import yaml
    import warnings

    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
        module="seabirdscientific"
    )

    import datetime as datetime
    import importlib.metadata
    import numpy as np
    import pandas as pd
    import gsw

    ctdproc_version = importlib.metadata.version("ctdproc")

    import seabirdscientific.conversion as conv
    import seabirdscientific.instrument_data as id_sbs
    import seabirdscientific.processing as proc

    from .load import load_raw_data, convert_data
    from .parsers import CTDCoefficients, load_xmlcon
    from .processing import (
        filt_interp,
        crosshigh,
        alp_tau,
        find_opt_alp_tat,
        validate_features,
        check_one_conductivity_correction,
        steps_with_oxygen_voltage,
    )
    from .utilities import extract_head_hex, add_timestamp
    from .pipeline import (
    apply_align,
    apply_low_filter,
    apply_wild_edit,
    apply_celltm,
    apply_loop_edit,
    apply_bin,
    apply_salinity,
    apply_oxygen,
    apply_slope_correction,
    apply_cond_polyfit,
    )
    from .netcdf import cast_to_dataset, write_cast_netcdf
    from .cnv_writer import write_cnv
    from pathlib import Path

    with open(yaml_file, "r") as file:
        config = yaml.safe_load(file)
    if type(config['constants']['sample_interval'])==str:
        numi,denomi=config['constants']['sample_interval'].split('/')
        sample_interval=float(numi)/float(denomi)

    data_dir = Path(data_dir if data_dir is not None else config['constants'].get('data_dir', '../data'))
    output_dir = Path(output_dir if output_dir is not None else config['constants'].get('output_dir', '.'))
    output_dir.mkdir(parents=True, exist_ok=True)


    BAD_FLAG_VALUE = np.float64(-9.99e-29)

    decimales = {
        
        'pressure': 3,
        'temperature': 4,
        'conductivity': 6,
        'temperature2': 4,
        'conductivity2': 6,
        'latitude': 5,
        'longitude': 5,
        'salinity': 4,
        'salinity2': 4,
        'elapsed_time': 3,
        'oxygen': 3,
        'chlorophyll': 4,
        'turbidity': 4}
    
    if config['constants'].get('sind') and config['constants'].get('ind'):
        raise ValueError(
            "config has both 'ind' and 'sind' set - use only one"
        )

    if 'convert' not in config['constants']:
        raise ValueError(
            "config is missing 'constants.convert' (e.g. convert: 'yes') - "
            "controls whether a .cnv file is written for each cast"
        )
    if config['constants']['convert'] not in ('yes', 'no'):
        raise ValueError(
            f"config error: constants.convert = {config['constants']['convert']!r} "
            f"is not a recognized value. Valid options are:\n"
            f"  - yes: write a .cnv file for each cast\n"
            f"  - no: skip writing .cnv files (e.g. for a finder-only run)"
        )

    convert_optional_cfg = config['constants'].get('convert_optional', 'no')
    if convert_optional_cfg not in ('yes', 'no'):
        raise ValueError(
            f"config error: constants.convert_optional = {convert_optional_cfg!r} "
            f"is not a recognized value. Valid options are:\n"
            f"  - yes: also compute and write oxygen/chlorophyll/turbidity/ph/"
            f"transmittance/fluorescence\n"
            f"  - no: write only pressure/temperature/conductivity/salinity (default)"
        )
    convert_optional = convert_optional_cfg == 'yes'

    convert_netcdf_cfg = config['constants'].get('convert_netcdf', 'no')
    if convert_netcdf_cfg not in ('yes', 'no'):
        raise ValueError(
            f"config error: constants.convert_netcdf = {convert_netcdf_cfg!r} "
            f"is not a recognized value. Valid options are:\n"
            f"  - yes: also write a CF/ACDD netCDF file alongside the .cnv/bin output\n"
            f"  - no: write only the .cnv/bin text output (default)"
        )
    convert_netcdf = convert_netcdf_cfg == 'yes'

    validate_features(
        config.get('features'),
        ['align', 'low_filter', 'wild_edit', 'celltm', 'slope_corr', 'cond_polyfit', 'loop_edit', 'bin'],
    )
    check_one_conductivity_correction(config.get('features'))
    features = steps_with_oxygen_voltage(config.get('features'))

    if config['constants'].get('sind'):
        j_list = config['constants']['sind']
    else:
        j_list = list(range(config['constants']['ind'][0],config['constants']['ind'][1]+1))

    for j in j_list:

    

        
        base = config['constants']['name'] + '_' + str(j).zfill(3)
        raw_data = load_raw_data(data_dir / (base + '.hex'))
        data = convert_data(raw_data, data_dir / (base + '.xmlcon'), sample_interval, convert_optional=convert_optional, convert_oxygen=False)
        head=[]
        head_coeff=[]
        head=extract_head_hex(data_dir / (base + '.hex'))
        head_coeff=extract_head_hex(data_dir / (base + '.xmlcon'))
        text_content =[]
        text_content.extend(head)
        text_content.append("* \n")
        text_content.extend(["* " + line for line in head_coeff[19:]])
        text_content.append("* \n")
        text_process=[]
        salinity_logged = False
        oxygen_coefs = load_xmlcon(data_dir / (base + '.xmlcon')) if convert_optional else None
        oxygen_current = False

        for step in features:
            func_name = step.get('name')
            print(func_name)
            if func_name != 'bin':
                oxygen_current = False

            if func_name == 'align':
                
                data, log = apply_align(data,step,sample_interval,BAD_FLAG_VALUE,)
                text_process.extend(log)

            elif func_name == 'low_filter':
                data, log = apply_low_filter(data,step,sample_interval,)
                text_process.extend(log)

            elif func_name == 'wild_edit':
                
                data, log = apply_wild_edit(data,step,BAD_FLAG_VALUE,)
                text_process.extend(log)
      
            elif func_name == 'celltm':
                data, log = apply_celltm(data,step,sample_interval,BAD_FLAG_VALUE,)
                text_process.extend(log)

            elif func_name == 'slope_corr':
                data, log = apply_slope_correction(data,step,BAD_FLAG_VALUE,)
                text_process.extend(log)

            elif func_name == 'cond_polyfit':
                data, log = apply_cond_polyfit(data,step,BAD_FLAG_VALUE,)
                text_process.extend(log)

            elif func_name == 'loop_edit':
                data, log = apply_loop_edit(data,step,sample_interval,BAD_FLAG_VALUE,)
                text_process.extend(log)

            elif func_name == 'bin':
                data, log = apply_salinity(data, BAD_FLAG_VALUE)
                text_process.extend(log)
                salinity_logged = True
                data, log = apply_oxygen(data, oxygen_coefs, sample_interval, BAD_FLAG_VALUE)
                text_process.extend(log)
                oxygen_current = True
                ref_time = config.get('constants', {}).get('time_ref')
                if ref_time is not None:
                    # absolute time per scan, so each bin gets its mean time
                    data['timeJ'] = add_timestamp(ref_time, head, np.arange(data.shape[0]), sample_interval)
                bin_results, bin_logs, filenames = apply_bin(data,step, BAD_FLAG_VALUE, base,)
                filenames = [str(output_dir / f) for f in filenames]

                for bin_type, bin_size, bin_data, bin_log, filename in zip(
                    step['bin_type'],
                    step['bin_size'],
                    bin_results,
                    bin_logs,
                    filenames
                    ):
                    if bin_type == 'elapsed_time':
                        interval = f"seconds: {bin_size:g}"
                    elif bin_type == 'scans':
                        interval = f"seconds: {round(bin_size * sample_interval, 6):g}"
                    else:
                        interval = f"decibars: {bin_size:g}"

                    write_cnv(
                        filename,
                        bin_data,
                        head,
                        ref_time,
                        data_dir / (base + '.xmlcon'),
                        data_dir / (base + '.hex'),
                        interval,
                        BAD_FLAG_VALUE,
                        decimales,
                        ctdproc_version,
                        convert_optional,
                        comment_lines=head + text_process + bin_log,
                    )

                    if convert_netcdf:
                        ds = cast_to_dataset(
                            bin_data,
                            config=config,
                            head=head,
                            base=base,
                            text_process=text_process + bin_log,
                            ctdproc_version=ctdproc_version,
                            cell_methods="mean",
                            convert_optional=convert_optional,
                            bad_flag_value=BAD_FLAG_VALUE,
                        )
                        write_cast_netcdf(ds, Path(filename).with_suffix(".nc"))


        if config['constants']['convert'] == 'yes':
            data, log = apply_salinity(data, BAD_FLAG_VALUE)
            if not salinity_logged:
                text_process.extend(log)
            if not oxygen_current:
                data, log = apply_oxygen(data, oxygen_coefs, sample_interval, BAD_FLAG_VALUE)
                if not salinity_logged:
                    text_process.extend(log)
            nominal_name = str(output_dir / (base + "_24hz.cnv"))
        
            ref_time = config.get('constants', {}).get('time_ref')

            if ref_time is not None:

                scans = np.arange(data.shape[0])

                data['timeJ'] = add_timestamp(ref_time,head,scans,sample_interval)


            data['elapsed_time'] = (data['elapsed_time'] - data['elapsed_time'].iloc[0])
        
            data = data.drop(columns=['flag'])

            write_cnv(
                nominal_name,
                data,
                head,
                ref_time,
                data_dir / (base + '.xmlcon'),
                data_dir / (base + '.hex'),
                f"seconds: {round(sample_interval, 6)}",
                BAD_FLAG_VALUE,
                decimales,
                ctdproc_version,
                convert_optional,
                comment_lines=head + text_process,
            )

            if convert_netcdf:
                ds = cast_to_dataset(
                    data,
                    config=config,
                    head=head,
                    base=base,
                    text_process=text_process,
                    ctdproc_version=ctdproc_version,
                    convert_optional=convert_optional,
                    bad_flag_value=BAD_FLAG_VALUE,
                )
                write_cast_netcdf(ds, output_dir / (base + "_24hz.nc"))

        print('processed_'+str(j).zfill(3))

