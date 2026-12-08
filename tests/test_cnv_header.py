"""The 24 Hz .cnv carries the same header information as the binned files: the raw
hex header (position, times, ship, cruise, station, instrument settings) and the
processing log. The header also has to stay readable by Sea-Bird style parsers,
which act on a few '# ' lines and read any other line that does not start with
'*' or '#' as data."""

import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
FIXTURES = Path(__file__).parent / "fixtures"
RAW_DIR = FIXTURES / "raw"

sys.path.insert(0, str(ROOT / "src"))

BIN_BLOCK = '''    bin_type: ["scans","pressure"]
    bin_size: [24.0,1.0]
    type_profile: ["BOTH","DOWN"]'''

OUTPUTS = ("MIXSED2_000_24hz.cnv", "MIXSED2_000_24scans.cnv", "downMIXSED2_000_1dbar.cnv")


def _run(out_dir, features=None):
    from ctdproc.main import CTD_process

    cfg = (FIXTURES / "config.yaml").read_text().replace("\r\n", "\n")
    if features is not None:
        cfg = cfg[: cfg.index("features:")] + features
    cfg = cfg.replace("__RAW_DIR__", RAW_DIR.resolve().as_posix())
    cfg = cfg.replace("__OUT_DIR__", out_dir.resolve().as_posix())
    path = out_dir / "config.yaml"
    path.write_text(cfg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        CTD_process(str(path))


def _header(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    return lines[: lines.index("*END*")]


def _comment_block(header):
    """The header lines that come before the '# nquan' line."""
    return header[: next(i for i, line in enumerate(header) if line.startswith("# nquan"))]


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("full")
    _run(out_dir)
    return out_dir


@pytest.fixture(scope="module")
def no_steps_run(tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("nosteps")
    _run(out_dir, features="features: []\n")
    return out_dir


def test_24hz_header_has_position_and_both_clocks(full_run):
    header = _header(full_run / "MIXSED2_000_24hz.cnv")
    for start in ("* NMEA Latitude =", "* NMEA Longitude =", "* NMEA UTC (Time) =", "* System UTC =",
                  "* System UpLoad Time =", "* Temperature SN =", "* Conductivity SN ="):
        assert any(line.startswith(start) for line in header), start


def test_24hz_header_has_the_cruise_description(full_run):
    header = _header(full_run / "MIXSED2_000_24hz.cnv")
    for key in ("Ship:", "Cruise:", "Station:", "Depth:"):
        assert any(line.startswith("**") and key in line for line in header), key


def test_24hz_header_has_the_processing_log(full_run):
    header = _header(full_run / "MIXSED2_000_24hz.cnv")
    for start in ("* alignctd", "* wildedit", "* filter_low_pass", "* celltm", "* loopedit"):
        assert any(line.startswith(start) for line in header), start


def test_24hz_and_binned_files_describe_the_cast_the_same_way(full_run):
    full = _comment_block(_header(full_run / "MIXSED2_000_24hz.cnv"))
    for name in OUTPUTS[1:]:
        binned = [line for line in _comment_block(_header(full_run / name)) if not line.startswith("* binsize")]
        assert binned == full, name
    assert not any(line.startswith("* binsize") for line in full)


@pytest.mark.parametrize("name", OUTPUTS)
def test_header_follows_the_rules_of_sea_bird_style_parsers(full_run, name):
    path = full_run / name
    text = path.read_text(encoding="utf-8").splitlines()
    end = text.index("*END*")
    header = text[:end]

    assert all(line.startswith(("*", "#")) for line in header)
    assert not any(line.startswith(("*", "#")) for line in text[end + 1:])

    for prefix in ("# nquan = ", "# nvalues = ", "# interval = ", "# start_time = ", "# bad_flag = "):
        assert sum(line.startswith(prefix) for line in header) == 1, prefix
    # some readers take the last line that merely starts with '# start_time' as the start time
    assert sum(line.startswith("# start_time") for line in header) == 1
    assert sum(line.startswith("** Latitude: ") for line in header) <= 1
    assert sum(line.startswith("** Longitude: ") for line in header) <= 1

    nquan = int(next(line for line in header if line.startswith("# nquan = ")).split("=")[1])
    nvalues = int(next(line for line in header if line.startswith("# nvalues = ")).split("=")[1])
    assert sum(line.startswith("# name ") for line in header) == nquan
    assert len(text) - end - 1 == nvalues
    assert all(len(line.split()) == nquan for line in text[end + 1:])


def _decimal(text):
    """'-24 39.5700 W' or '024 39.57 W' as decimal degrees."""
    degrees, minutes, letter = text.split()
    value = abs(float(degrees)) + float(minutes) / 60.0
    return -value if letter in "SW" else value


@pytest.mark.parametrize("name, tolerance", [
    ("MIXSED2_000_24hz.cnv", 1e-4), ("MIXSED2_000_24scans.cnv", 1e-3), ("downMIXSED2_000_1dbar.cnv", 1e-2),
])
def test_position_lines_agree_with_the_nmea_position_of_the_hex_header(full_run, name, tolerance):
    header = _header(full_run / name)

    def value(prefix):
        return next(line for line in header if line.startswith(prefix)).split("=" if "NMEA" in prefix else ":", 1)[1].strip()

    assert _decimal(value("** Latitude")) == pytest.approx(_decimal(value("* NMEA Latitude")), abs=tolerance)
    assert _decimal(value("** Longitude")) == pytest.approx(_decimal(value("* NMEA Longitude")), abs=tolerance)


def test_start_time_is_still_the_one_the_config_names(full_run):
    header = _header(full_run / "MIXSED2_000_24hz.cnv")
    system_utc = next(line for line in header if line.startswith("* System UTC =")).split("=", 1)[1].strip()
    assert f"# start_time = {system_utc}" in header


def test_without_processing_steps_the_24hz_file_still_has_the_hex_header(no_steps_run):
    header = _header(no_steps_run / "MIXSED2_000_24hz.cnv")
    assert any(line.startswith("* NMEA Longitude =") for line in header)
    assert any(line.startswith("* System UTC =") for line in header)
    assert not any(line.startswith(("* alignctd", "* wildedit", "* celltm", "* loopedit")) for line in header)
    assert all(line.startswith(("*", "#")) for line in header)
