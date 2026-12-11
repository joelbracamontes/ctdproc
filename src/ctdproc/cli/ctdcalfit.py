"""ctdproc ctdcalfit -- ladder of conductivity fits vs bottle salinity, after ctdcal."""

import sys
import argparse

from ctdproc.ctdcalfit_finder import ctdcalfit_finder


def build_parser(subparsers=None):
    kwargs = dict(
        help="ladder of conductivity fits (gain, offset, pressure term) vs bottle salinity, after ctdcal",
        description="Fit nested conductivity correction models per temperature/conductivity "
                    "sensor pair from CTD vs. bottle salinity comparisons, after ctdcal "
                    "(https://github.com/SIO-ODF/ctdcal; not affiliated with or endorsed by its authors)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Config: needs a 'ctdcalfit_settings' block, one entry per temperature/conductivity
sensor pair to fit:
  ctdcalfit_settings:
    bottle_sal_file: "Bottle_Salinity.csv"  # columns: Station, No_bottle, Sal_avg
    scan_offset: [...]        # seconds before bottle closure to average over
    scan_duration: [...]      # seconds to average
    temperature_sensors: [...]    # e.g. temperature, temperature2
    conductivity_sensors: [...]   # e.g. conductivity, conductivity2
    fit_pressure_range: [1000, 6000]   # optional: fit only bottles in this range (dbar)
    outlier_rule: sigma_clip           # optional: sigma_clip (default) or two_pass
    outlier_sigma: 3.0                 # optional: limit of sigma_clip
    outlier_model: gain                # optional: model that judges sigma_clip
    include_temperature: false         # optional: add a model with a temperature term
scan_offset/scan_duration/temperature_sensors/conductivity_sensors must all
be the same length - one entry per sensor pair.

Output: ctdcalfit_report.csv (one row per sensor pair and model, then one row per
bottle with its residual before and after each model, and whether it was used or
left out as an outlier) + one residual-vs-pressure figure per sensor pair.
Coefficients are in S/m:
  C_corrected = C + c0 + cp1*P + cc1*C + ct1*T

Examples:
  ctdproc ctdcalfit config_ctdcalfit.yaml
  ctdproc ctdcalfit config_ctdcalfit.yaml --output-dir outputs/
        """,
    )
    if subparsers is not None:
        parser = subparsers.add_parser("ctdcalfit", **kwargs)
    else:
        kwargs.pop("help")
        parser = argparse.ArgumentParser(prog="ctdproc ctdcalfit", **kwargs)

    parser.add_argument("config", help="path to a ctdcalfit-finder YAML config")
    parser.add_argument("--data-dir", "-d", default=None,
                         help="override config's constants.data_dir")
    parser.add_argument("--output-dir", "-o", default=None,
                         help="override config's constants.output_dir")
    return parser


def run(args):
    """Execute the ctdcalfit subcommand. Returns exit code."""
    try:
        ctdcalfit_finder(args.config, data_dir=args.data_dir, output_dir=args.output_dir)
    except Exception as e:
        print(f"Error running ctdcalfit_finder: {e}")
        return 1
    return 0


def main(argv=None):
    args = build_parser().parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
