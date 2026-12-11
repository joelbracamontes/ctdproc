"""ctdproc command-line interface.

Entry point: the `ctdproc` command dispatches to subcommands.

  ctdproc process  -- full per-cast CTD processing pipeline
  ctdproc slope    -- conductivity slope (gain) correction vs bottle/salinometer
  ctdproc ctdcalfit -- ladder of conductivity fits vs bottle salinity, after ctdcal
  ctdproc align    -- lead/lag time offset via cross-correlation
  ctdproc celltm   -- cell thermal mass (alpha, tau) grid search
  ctdproc plot     -- figures of one cast
"""

import sys
import argparse

from ctdproc.cli import process as _process
from ctdproc.cli import slope as _slope
from ctdproc.cli import ctdcalfit as _ctdcalfit
from ctdproc.cli import align as _align
from ctdproc.cli import celltm as _celltm
from ctdproc.cli import plot as _plot


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="ctdproc",
        description="CTD processing",
    )
    subparsers = parser.add_subparsers(dest="command", title="commands", metavar="COMMAND")
    subparsers.required = True

    _process.build_parser(subparsers)
    _slope.build_parser(subparsers)
    _ctdcalfit.build_parser(subparsers)
    _align.build_parser(subparsers)
    _celltm.build_parser(subparsers)
    _plot.build_parser(subparsers)

    args = parser.parse_args(argv)

    if args.command == "process":
        return _process.run(args)
    if args.command == "slope":
        return _slope.run(args)
    if args.command == "ctdcalfit":
        return _ctdcalfit.run(args)
    if args.command == "align":
        return _align.run(args)
    if args.command == "celltm":
        return _celltm.run(args)
    if args.command == "plot":
        return _plot.run(args)


if __name__ == "__main__":
    sys.exit(main())
