"""The binned .cnv files are written like the 24 Hz file: Sea-Bird '# name'
header, '*END*', whitespace-separated data, with timeJ (mean time of each bin)
and nbin (scans per bin)."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
FIXTURES = Path(__file__).parent / "fixtures"
RAW_DIR = FIXTURES / "raw"

sys.path.insert(0, str(ROOT / "src"))

OLD_BIN = '''    bin_type: ["scans","pressure"]
    bin_size: [24.0,1.0]
    type_profile: ["BOTH","DOWN"]'''
ONE_SECOND = '''    bin_type: ["elapsed_time"]
    bin_size: [1.0]
    type_profile: ["BOTH"]'''


def _run(tmp_path, bin_block):
    from ctdproc.main import CTD_process

    cfg = (FIXTURES / "config.yaml").read_text()
    assert OLD_BIN in cfg.replace("\r\n", "\n")
    cfg = cfg.replace("\r\n", "\n").replace(OLD_BIN, bin_block)
    cfg = cfg.replace("__RAW_DIR__", RAW_DIR.resolve().as_posix())
    cfg = cfg.replace("__OUT_DIR__", tmp_path.resolve().as_posix())
    path = tmp_path / "config.yaml"
    path.write_text(cfg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        CTD_process(str(path))


def _read_cnv(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    end = lines.index("*END*")
    names = [l.split("=", 1)[1].split(":", 1)[0].strip() for l in lines[:end] if l.startswith("# name")]
    nvalues = int(next(l for l in lines[:end] if l.startswith("# nvalues")).split("=")[1])
    interval = next(l for l in lines[:end] if l.startswith("# interval")).split("=", 1)[1].strip()
    data = pd.read_csv(path, sep=r"\s+", header=None, names=names, skiprows=end + 1)
    return data, nvalues, interval, lines[:end]


def test_one_second_bins_are_a_sbe_style_file_with_time(tmp_path):
    _run(tmp_path, ONE_SECOND)
    binned, nvalues, interval, header = _read_cnv(tmp_path / "MIXSED2_000_1sec.cnv")
    full, _, _, _ = _read_cnv(tmp_path / "MIXSED2_000_24hz.cnv")

    assert interval == "seconds: 1"
    assert nvalues == len(binned)
    assert {"prDM", "t090C", "sal00", "timeJ", "nbin"} <= set(binned.columns)
    assert any(l.startswith("# start_time") for l in header)

    # bins are a whole number of seconds apart (loop_edit can remove a few), mostly one,
    # each holding at most 24 scans (flagged scans are left out of the average)
    seconds = np.diff(binned["timeJ"].to_numpy()) * 86400
    np.testing.assert_allclose(seconds, np.round(seconds), atol=0.05)
    assert abs(np.median(seconds) - 1.0) < 1e-6
    assert binned["nbin"].between(1, 24).all()

    # every bin time lies inside the cast
    assert binned["timeJ"].is_monotonic_increasing
    assert full["timeJ"].min() <= binned["timeJ"].min()
    assert binned["timeJ"].max() <= full["timeJ"].max()


def test_scan_and_pressure_bins_are_also_sbe_style(tmp_path):
    _run(tmp_path, OLD_BIN)
    for name, interval in (("MIXSED2_000_24scans.cnv", "seconds: 1"), ("downMIXSED2_000_1dbar.cnv", "decibars: 1")):
        data, nvalues, found, _ = _read_cnv(tmp_path / name)
        assert found == interval
        assert nvalues == len(data)
        assert "timeJ" in data.columns and data["timeJ"].notna().all()
