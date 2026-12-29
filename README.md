# ctdproc

[![Run tests](https://github.com/joelbracamontes/ctdproc/actions/workflows/tests.yml/badge.svg)](https://github.com/joelbracamontes/ctdproc/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)

Processes raw Sea-Bird SBE 911plus CTD data. It reads the `.hex` cast and its `.XMLCON`
sensor configuration and writes calibrated, corrected `.cnv` files. The output can be used
in [`caldip`](https://github.com/ocean-uhh/caldip) to compare moored instruments against
the CTD.

## Install

```bash
pip install -r requirements.txt && pip install -e .
# or: conda env create -f environment.yml && conda activate ctdproc
```

`pytest tests/` checks the install.

This installs the `ctdproc` command. Processing and the finders can also be run as
modules, which take only the config path:

```bash
ctdproc process config.yaml              ==  python -m ctdproc config.yaml
ctdproc align config_align.yaml          ==  python -m ctdproc.ctdalign_finder config_align.yaml
ctdproc celltm config_celltm.yaml        ==  python -m ctdproc.cellTM_finder config_celltm.yaml
ctdproc slope config_slopecorr.yaml      ==  python -m ctdproc.slopecorrection_finder config_slopecorr.yaml
ctdproc ctdcalfit config_ctdcalfit.yaml  ==  python -m ctdproc.ctdcalfit_finder config_ctdcalfit.yaml
```

## Quick start

1. Put the `.hex` and `.XMLCON` files in `data/`, with the same base name
   (`MIXSED2_001.hex`, `MIXSED2_001.XMLCON`).
2. Create `proc/config.yaml`:

```yaml
constants:
  sample_interval: 1/24
  name: "MIXSED2"
  ind: [1, 1]              # first and last cast, or sind: [3, 19, 32] for a list
  convert: 'yes'
  time_ref: 'System UTC'   # or 'NMEA UTC (Time)' or 'System UpLoad Time'

features: []               # correction steps, see below
```

3. Run it from `proc/`:

```bash
ctdproc process config.yaml
```

This writes `MIXSED2_001_24hz.cnv` with pressure, temperature, conductivity, salinity and
two time columns: `timeJ`, the day of the year (1.0 = 1 January 00:00) on the `time_ref`
clock, and `timeS`, the seconds since the first scan. Nothing is corrected yet. Add the
correction steps one at a time.

## Correction steps

Only the steps listed under `features:` run, in the order given.

| Step | Settings | Values from |
|---|---|---|
| `align` | `variables`, `offset` | `ctdalign_finder` |
| `wild_edit` | `variables`, `std_pass_1`, `std_pass_2`, `scans_per_block`, `distance_to_mean` | |
| `low_filter` | `variables`, `time_constant` | |
| `celltm` | `variables`, `amplitude`, `time_constant` | `cellTM_finder` |
| `slope_corr` | `variables`, `slope` | `slopecorrection_finder` |
| `cond_polyfit` | `variables`, `c0`, `cp1`, `cc1`, `ct1` | `ctdcalfit_finder` |
| `loop_edit` | `min_velocity`, `window_size`, `mean_speed_percent`, `remove_surface_soak`, `min_soak_depth`, `max_soak_depth`, `use_deck_pressure_offset` | |
| `bin` | `bin_type`, `bin_size`, `type_profile` | |

- `slope_corr` and `cond_polyfit` go after `celltm`. Use one of the two, not both.
- Do not use `loop_edit` on calibration-dip casts, because it flags the bottle stops.
- `loop_edit` has no defaults. Give all seven settings, or it stops with a `TypeError`. With
  `use_deck_pressure_offset` true, the first depth of the cast is added to both soak depths.
- `bin` writes one extra file per bin setting. `bin_type: ["elapsed_time"]`,
  `bin_size: [1.0]`, `type_profile: ["BOTH"]` gives the 1 s file used for LADCP processing.

Set `convert_optional: 'yes'` under `constants` to also write the other sensors in the
`.XMLCON`, such as oxygen, chlorophyll, turbidity, pH and PAR. A second SBE 43 is written as
`oxygen2`. To align, filter or edit the oxygen, list `oxygen` under `variables`.

Set `convert_netcdf: 'yes'` under `constants` to also write a netCDF file next to each `.cnv`,
with the same name and the extension `.nc`. This needs `netCDF4`, which the install includes.

## Finders

The finders estimate the values for the correction steps. Run them in this order: align,
celltm, then slope or ctdcalfit.

| Command | Estimates | Result |
|---|---|---|
| `ctdproc align config_align.yaml` | sensor time lag | `alignment_report.csv` |
| `ctdproc celltm config_celltm.yaml` | cell thermal mass | `alpha_tau_report.csv` |
| `ctdproc slope config_slopecorr.yaml` | conductivity gain from bottle salinities | `slope_report.csv` |
| `ctdproc ctdcalfit config_ctdcalfit.yaml` | conductivity gain, offset and pressure term from bottle salinities | `ctdcalfit_report.csv` |

`ctdproc <command> --help` lists the config keys of each one. Check these before using a
result:

- align: a correlation (`r_down_cast`, `r_up_cast`) close to 0 means the lag is not reliable.
- celltm: a fit marked `edge_pinned` hit the limit of the search range.
- ctdcalfit: choose the simplest model after which the rms stops dropping much.

The two bottle finders read a CSV with one row per bottle:

```text
Station,No_bottle,Sal_avg
MIXSED2_044,6.0,34.7119
```

## Plots

`ctdproc plot` takes the processing config and a cast number.

```bash
ctdproc plot config.yaml 3                              # the cast with all steps applied
ctdproc plot config.yaml 3 --steps --pressure 200 400   # what each step changes, 200 to 400 dbar
```

The first shows downcast and upcast profiles, sensor 1 minus sensor 2 and a T-S diagram. The
second shows the downcast salinity before and after each step. Both open a window with zoom
and pan, and save a PNG in the output folder.

## Known gaps

- `fluorescence` and `uvp6` have no fixed Sea-Bird channel name.
- Underwater PAR and UVP6 use ctdproc's own equations (Sea-Bird Application Note 11LICOR
  and Sea-Bird's "User Polynomial"), because `seabirdscientific` has none.
- `ctdalign_finder` only finds lags in whole samples.
- The `cellTM_finder` search range (alpha 0.01 to 0.09, tau 1 to 16) is fixed.
- `seabirdscientific` 3.1.2 is included in `src/` with one change, latin-1 decoding of the
  header.

## Credits

The conductivity fit in `ctdcalfit_finder` follows the method of
[ctdcal](https://github.com/SIO-ODF/ctdcal) (Gum, Barna, Kovatch, Mau, Smith and the SIO-ODF
working group, BSD 3-clause). The code here is an independent re-implementation, not affiliated
with or endorsed by its authors. Their licence is in `THIRD_PARTY_NOTICES.md`.
