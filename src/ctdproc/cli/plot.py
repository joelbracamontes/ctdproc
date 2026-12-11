"""ctdproc plot -- figures of one cast."""

import sys
import argparse

from ctdproc.plot_cast import plot_cast, plot_steps


def build_parser(subparsers=None):
    kwargs = dict(
        help="figures of one cast, to look at the data and debug the steps",
        description="Plot one cast of a processing config. The figure opens in a window "
                    "with zoom and pan and is saved as a PNG in the output folder.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Config: the one of 'ctdproc process'. The steps under 'features' are applied
in the order given; 'bin' is left out.

Without --steps: downcast and upcast profiles, sensor 1 minus sensor 2 and a
T-S diagram, with all steps applied (<name>_<cast>_overview.png).
With --steps: downcast salinity before and after each step, and sensor 1 minus
sensor 2 after each step (<name>_<cast>_steps.png).

Examples:
  ctdproc plot config.yaml 3
  ctdproc plot config.yaml 3 --steps --pressure 200 400
        """,
    )
    if subparsers is not None:
        parser = subparsers.add_parser("plot", **kwargs)
    else:
        kwargs.pop("help")
        parser = argparse.ArgumentParser(prog="ctdproc plot", **kwargs)

    parser.add_argument("config", help="path to a cast-processing YAML config")
    parser.add_argument("cast", type=int, help="cast number")
    parser.add_argument("--steps", "-s", action="store_true",
                         help="show what each step changes, instead of the overview")
    parser.add_argument("--pressure", "-p", nargs=2, type=float, default=[10, 7000],
                         metavar=("TOP", "BOTTOM"), help="pressure range in dbar (default: 10 7000)")
    parser.add_argument("--data-dir", "-d", default=None,
                         help="override config's constants.data_dir")
    parser.add_argument("--output-dir", "-o", default=None,
                         help="override config's constants.output_dir")
    return parser


def run(args):
    """Execute the plot subcommand. Returns exit code."""
    top, bottom = args.pressure
    plot = plot_steps if args.steps else plot_cast
    try:
        plot(args.config, args.cast, top, bottom, data_dir=args.data_dir, output_dir=args.output_dir)
    except Exception as e:
        print(f"Error running plot: {e}")
        return 1
    return 0


def main(argv=None):
    args = build_parser().parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
