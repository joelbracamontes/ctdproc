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
    )
    from .utilities import extract_head_hex, extract_sensor_array_xml, add_timestamp
    from .pipeline import (
    apply_align,
    apply_low_filter,
    apply_wild_edit,
    apply_celltm,
    apply_loop_edit,
    apply_bin,
    apply_slope_correction,
    )
    from .netcdf import cast_to_dataset, write_cast_netcdf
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
        ['align', 'low_filter', 'wild_edit', 'celltm', 'slope_corr', 'loop_edit', 'bin'],
    )

    if config['constants'].get('sind'):
        j_list = config['constants']['sind']
    else:
        j_list = list(range(config['constants']['ind'][0],config['constants']['ind'][1]+1))

    for j in j_list:

    

        
        base = config['constants']['name'] + '_' + str(j).zfill(3)
        raw_data = load_raw_data(data_dir / (base + '.hex'))
        data = convert_data(raw_data, data_dir / (base + '.xmlcon'), sample_interval, convert_optional=convert_optional)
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

        for step in config.get('features') or []:
            func_name = step.get('name')
            print(func_name)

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
    
            elif func_name == 'loop_edit':
                data, log = apply_loop_edit(data,step,sample_interval,BAD_FLAG_VALUE,)
                text_process.extend(log)

            elif func_name == 'bin':
                bin_results, bin_logs, filenames = apply_bin(data,step, BAD_FLAG_VALUE, base,)
                filenames = [str(output_dir / f) for f in filenames]

                for bin_data, bin_log, filename in zip(
                    bin_results,
                    bin_logs,
                    filenames
                    ):
                    file_text = []
                    file_text.extend(text_content)
                    file_text.extend(text_process)
                    file_text.extend(bin_log)
                
                    with open(filename, "w", encoding="utf-8") as f:
                        f.writelines(file_text)
                
                    bin_data.round(decimales).to_csv(
                        filename,
                        mode="a",
                        index=False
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
            nominal_name = str(output_dir / (base + "_24hz.cnv"))
        
            ref_time = config.get('constants', {}).get('time_ref')

            if ref_time is not None:

                scans = np.arange(data.shape[0])

                data['timeJ'] = add_timestamp(ref_time,head,scans,sample_interval)


            data['elapsed_time'] = (data['elapsed_time'] - data['elapsed_time'].iloc[0])
        
            data = data.drop(columns=['flag'])

            # Always written: P/T/C/salinity - caldip only needs these.
            sbe_names = [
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
            optional_sbe_names = {
                'oxygen': ('sbeox0ML_L', 'Oxygen, SBE 43', 'mL/L'),
                'chlorophyll': ('flECO-AFL', 'Fluorescence, WET Labs ECO-AFL', 'mg/m^3'),
                'turbidity': ('turbWETntu0', 'Turbidity, WET Labs ECO', 'NTU'),
                'ph': ('ph', 'pH', ''),
                'transmittance': ('CStarTr0', 'Beam Transmission, WET Labs C-Star', '%'),
                'par': ('par_log', 'PAR/Irradiance, Biospherical/Licor', 'umol photons/m^2/s'),
                'spar': ('spar', 'SPAR/Surface Irradiance', 'umol photons/m^2/s'),
            }

            sbe_cols = [c for c in sbe_names if c[0] in data.columns]
            # timeJ is core timing info (needed downstream e.g. for LADCP time merging),
            # not an optional sensor - always written when ref_time gave us one, regardless
            # of convert_optional.
            if 'timeJ' in data.columns:
                sbe_cols = sbe_cols + [('timeJ', 'timeJ', 'Julian Days', '')]
            if convert_optional:
                named = {c[0] for c in sbe_cols}
                extra_cols = []
                for col in data.columns:
                    if col in named:
                        continue
                    if col in optional_sbe_names:
                        label, desc, units = optional_sbe_names[col]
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

            sbe_header = []
            sbe_header.append(f"# nquan = {len(sbe_cols)}\n")
            sbe_header.append(f"# nvalues = {data.shape[0]}\n")
            sbe_header.append("# units = specified\n")
            for idx, (col, label, desc, units) in enumerate(sbe_cols):
                sbe_header.append(f"# name {idx} = {label}: {desc} [{units}]\n")
            for idx, (col, label, desc, units) in enumerate(sbe_cols):
                col_min = rounded[col].min()
                col_max = rounded[col].max()
                sbe_header.append(f"# span {idx} = {col_min}, {col_max}\n")
            sbe_header.append(f"# interval = seconds: {round(sample_interval, 6)}\n")
            sbe_header.append(f"# start_time = {start_time}\n")
            if 'latitude' in data.columns and pd.notna(data['latitude'].iloc[0]):
                lat = float(data['latitude'].iloc[0])
                lat_deg = int(lat)
                lat_min = abs(lat - lat_deg) * 60.0
                sbe_header.append(f"** Latitude: {lat_deg} {lat_min:.4f}\n")
            sbe_header.append(f"# bad_flag = {BAD_FLAG_VALUE:.3e}\n")
            # Real calibration info (serial numbers, calibration dates, coefficients)
            # straight from the .XMLCON, same as real Sea-Bird software embeds a
            # <Sensors> block in its own .cnv output - this is the .XMLCON's own
            # <SensorArray> block verbatim, not a byte-for-byte reproduction of
            # Seasave's relabeled Sensors/sensor-Channel convention.
            sbe_header.extend(extract_sensor_array_xml(data_dir / (base + '.xmlcon')))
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
            sbe_header.append(f"# ctdproc_in = {data_dir / (base + '.hex')} {data_dir / (base + '.xmlcon')}\n")
            sbe_header.append("# file_type = ascii\n")
            sbe_header.append("*END*\n")

            with open(nominal_name, "w", encoding="utf-8") as f:
                f.writelines(sbe_header)

            rounded.to_csv(
                nominal_name,
                sep=' ',
                header=False,
                index=False,
                mode="a",
                na_rep="nan",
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

