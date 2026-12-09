# ctdproc

[![Run tests](https://github.com/joelbracamontes/ctdproc/actions/workflows/tests.yml/badge.svg)](https://github.com/joelbracamontes/ctdproc/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)

Processes raw Sea-Bird SBE 911plus CTD (Conductivity-Temperature-Depth) data:
`.hex` (raw cast) + `.XMLCON` (sensor config) in, calibration-corrected `.cnv`
out. The sensor setup is detected from the XMLCON, so it works on any cruise;
`name:`/`ind:` in the config pick the cast. The output feeds into
[`caldip`](../caldip), which compares the CTD against a reference instrument
lowered alongside it (a "calibration dip").

---

## Layout

```text
├── src/
│   ├── ctdproc/                # main.py + the 4 finders below
│   └── seabirdscientific/      # vendored Sea-Bird toolkit, v3.1.2
├── tests/                      # pytest regression suite
├── proc/                       # working directory: configs + pipeline output
├── pyproject.toml / requirements.txt / environment.yml
└── README.md
```

`seabirdscientific/` is vendored, not pip-installed (see Known gaps).

---

## Install

```bash
pip install -r requirements.txt && pip install -e .
# or: conda env create -f environment.yml && conda activate ctdproc
# (environment.yml already runs both pip steps above)
```

Run `pytest tests/` to check the install.

This installs the `ctdproc` command (`process`/`align`/`celltm`/`slope`/`ctdcalfit` subcommands,
each taking a config path; `--data-dir`/`--output-dir` override the config's own
`constants.data_dir`/`output_dir`). `ctdproc --help` lists them all. Each command
can also be run as a module:

```bash
ctdproc process config.yaml           ==  python -m ctdproc config.yaml
ctdproc align config_align.yaml       ==  python -m ctdproc.ctdalign_finder config_align.yaml
ctdproc celltm config_celltm.yaml     ==  python -m ctdproc.cellTM_finder config_celltm.yaml
ctdproc slope config_slopecorr.yaml   ==  python -m ctdproc.slopecorrection_finder config_slopecorr.yaml
ctdproc ctdcalfit config_ctdcalfit.yaml  ==  python -m ctdproc.ctdcalfit_finder config_ctdcalfit.yaml
```

---

## Quick start

1. Put the raw `.hex` + `.XMLCON` pair in `data/`, same base name (e.g.
   `MIXSED2_001.hex` + `MIXSED2_001.XMLCON`).
2. Minimal `proc/config.yaml`, just to decode and convert one cast, no
   corrections yet:

```yaml
constants:
  sample_interval: 1/24
  name: "MIXSED2"
  ind: [1, 1]          # just cast 001, to start
  convert: 'yes'
  time_ref: 'System UTC'

features: []           # add real correction steps once you have fitted
                        # coefficients - see Diagnostic finders below
```

3. Run it:
```bash
cd proc
ctdproc process config.yaml
```

4. Check `proc/MIXSED2_001_24hz.cnv`: a Sea-Bird-style header, then P/T/T2/C/C2,
   `sal00`/`sal11`, `timeJ` (since `time_ref` is set) and `timeS` at 24 Hz. Nothing is
   corrected yet, so the salinity comes from the uncorrected conductivity.

Then add one correction step at a time, with coefficients from the finders below.

---

## Running the pipeline

```text
data/ (raw .hex/.XMLCON)  +  proc/config.yaml  →  ctdproc process config.yaml  (run from proc/)
```

```yaml
constants:
  sample_interval: 1/24
  name: "MIXSED2"
  ind: [30, 38]          # cast range -> name_030.hex ... name_038.hex
  convert: 'yes'
  time_ref: 'System UTC'

features:                 # only the uncommented steps run, in this order
  # - name: "align"        {variables, offset}            # from ctdalign_finder
  # - name: "wild_edit"    {variables, std_pass_1, std_pass_2, scans_per_block, distance_to_mean}
  # - name: "low_filter"   {variables, time_constant}
  # - name: "celltm"       {variables, amplitude, time_constant}  # from cellTM_finder
  # - name: "slope_corr"   {variables, slope}             # from slopecorrection_finder
  # - name: "cond_polyfit" {variables, c0, cp1, cc1, ct1} # from ctdcalfit_finder, instead of slope_corr
  # - name: "loop_edit"    # NOT for caldip casts - flags bottle-stops as ship-roll noise
  # - name: "bin"          {bin_type, bin_size, type_profile}
```

- `slope_corr` has to come after `celltm`. `cond_polyfit` takes the coefficients of one model
  from `ctdcalfit_report.csv` (`cp1`, `cc1` and `ct1` are optional and count as zero), also
  goes after `celltm`, and cannot be used together with `slope_corr`.
- Each `.cnv` has P/T/C, practical salinity (`sal00`, `sal11`) and two time columns. The
  salinity is computed from the conductivity, temperature and pressure as written, whatever
  steps ran, so it always matches the conductivity in the file. `timeJ` is the day of the year (1.0 = Jan 1 00:00) on the clock that `time_ref`
  names, and is written when `time_ref` is set. `timeS` is the seconds since the first scan
  of the cast. A reader that accepts either column should say which one it prefers.
- The 24 Hz file and the binned files share one header: the raw hex header (position, NMEA
  and System UTC times, ship, cruise, station, depth, serial numbers, instrument settings),
  the processing log, the sensor calibrations from the `.XMLCON`, and the position of the first
  scan with a GPS fix (`** Latitude: 65 13.7832 N`, `** Longitude: -24 39.5724 W`). `# start_time`
  is the cast start on the clock that `# time_ref` names. `# cast_start_system_upload`,
  `# cast_start_nmea_utc` and `# cast_start_system_utc` give the start on each clock the hex
  header records, since the clocks differ by a few seconds.
- The `bin` step writes one file per bin setting (`MIXSED2_001_1sec.cnv`,
  `downMIXSED2_001_1dbar.cnv`, ...) in the same layout. `timeJ` and `timeS` are the mean
  time and mean elapsed seconds of the scans in each bin, and `nbin` is their number. Bins
  of 1 s over the whole cast (`bin_type: ["elapsed_time"]`, `bin_size: [1.0]`,
  `type_profile: ["BOTH"]`) give the 1 s file that LADCP processing takes as CTD input.
- `constants.convert_optional: 'yes'` (default `'no'`) also writes oxygen, chlorophyll,
  turbidity, pH, transmittance, fluorescence, PAR, SPAR and UVP6, under their Sea-Bird
  channel names where one exists (see Known gaps). It costs extra computation per cast.
- The SBE 43 oxygen is computed from the oxygen voltage (`oxygen_voltage`, written as `sbeox0V`)
  and the temperature, pressure and salinity the cast has after the last step, in the same way
  as the salinity, so a conductivity or temperature correction reaches it. To align, filter or
  edit the oxygen, list `oxygen_voltage` under `variables` of that step. Listing `oxygen` is
  refused, because that column is recomputed from the voltage. A second SBE 43 in the
  `.XMLCON` gives `oxygen2` and `oxygen_voltage2`. The first oxygen uses the primary
  temperature and salinity, the second uses the secondary ones.

---

## Diagnostic finders

Each one fits the coefficients for one `features:` step above. Run from
`proc/`, in this order: **align → celltm → slope** (or **ctdcalfit** in place of slope).

| Finder | Fits | Config key | Run | Output |
|---|---|---|---|---|
| `ctdalign_finder` | sensor time-lag | `alignment_settings` | `ctdproc align config_align.yaml` | `alignment_report.csv`, paste straight into `align`'s `offset:`. Optional `features:` block (`low_filter`/`wild_edit` only) runs before the search, e.g. to clean up spikes first. `variable_lead` and `variable_lag` take any column, including `oxygen_voltage` |
| `cellTM_finder` | thermal-mass α/τ | `celltm_settings` | `ctdproc celltm config_celltm.yaml` | `alpha_tau_report.csv` + contour plots. Check `edge_pinned` first - if a fit landed right on the search grid's edge (α 0.01–0.09, τ 1–16), the real optimum is outside it |
| `slopecorrection_finder` | conductivity slope | `slope_settings` | `ctdproc slope config_slopecorr.yaml` | `slope_report.csv` + ratio plots. Iterative 3σ outlier rejection |
| `ctdcalfit_finder` | conductivity gain, offset and pressure term | `ctdcalfit_settings` | `ctdproc ctdcalfit config_ctdcalfit.yaml` | `ctdcalfit_report.csv` + residual-vs-pressure plots. One row per model and sensor pair with the coefficients and the rms before and after, one row per bottle with its residual under each model |

Example `slope_settings`:
```yaml
slope_settings:
  bottle_sal_file: "Bottle_Salinity.csv"   # columns: Station, No_bottle, Sal_avg
  scan_offset: [2, 2]        # seconds before bottle closure
  scan_duration: [2, 2]
  temperature_sensors: ["temperature", "temperature2"]
  conductivity_sensors: ["conductivity", "conductivity2"]
```
(`[2, 2]` is the GO-SHIP standard.)

`bottle_sal_file` itself is just a plain CSV, one row per bottle:
```text
Station,No_bottle,Sal_avg
MIXSED2_044,6.0,34.7119
MIXSED2_045,9.0,34.7166
```

`ctdcalfit_finder` reads the same bottle file and the same four settings per sensor pair, under
`ctdcalfit_settings`. Instead of one gain it fits a ladder of nested models to the bottle minus
CTD conductivity, all on the same bottles: `gain`, `offset`, `offset_P`, `gain_offset` and
`gain_offset_P` (and `gain_offset_P_T` with `include_temperature: true`). The coefficients are in
S/m and the correction is `C_corrected = C + c0 + cp1*P + cc1*C + ct1*T`; for the `gain` model the
slope is `1 + cc1`, the same number `slopecorrection_finder` reports. Each row has the
coefficients and the rms of the bottle minus CTD conductivity before and after the correction, so
you can see how much each added term lowers it. Within one cruise temperature and conductivity are
strongly correlated, so with `include_temperature` the temperature coefficient is not reliably
separated from the gain. The per-bottle rows give the residual
before and after each model, and say whether the bottle was used or rejected as an outlier.
Optional keys: `fit_pressure_range`
(`[1000, 6000]` fits only bottles in that range, all bottles still get a residual), `outlier_rule`
(`sigma_clip`, the default, or `two_pass`), `outlier_sigma` (3.0), `outlier_model` (the model that
judges `sigma_clip`, default `gain`).

---

## Credits

The conductivity fit in `ctdcalfit_finder` follows the method of
[ctdcal](https://github.com/SIO-ODF/ctdcal) (Gum, Barna, Kovatch, Mau, Smith and the SIO-ODF
working group, BSD 3-clause). The code here is an independent re-implementation, not affiliated
with or endorsed by its authors. Their licence is in `THIRD_PARTY_NOTICES.md`.

---

## Known gaps

- `fluorescence` and `uvp6` have no fixed Sea-Bird channel name, so they are written
  under their own column name.
- Underwater PAR and UVP6 use ctdproc's own equations (Sea-Bird Application Note
  11LICOR, and Sea-Bird's "User Polynomial" convention), because `seabirdscientific`
  has no match for either.
- `ctdalign_finder` resolves the lag only in whole multiples of the sample interval
  (about 0.042 s at 24 Hz).
- `cellTM_finder`'s search grid (α 0.01–0.09, τ 1–16) is fixed and cannot be set per
  campaign.
- The vendored `seabirdscientific/` has one local patch, latin-1 decoding in
  `instrument_data.py`. If your cruise metadata (ship name, PI, etc.) is plain ASCII,
  you can `pip install seabirdscientific` over it.

