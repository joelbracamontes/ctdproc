"""'ctdproc plot' saves a figure of the cast, with or without the per-step view."""

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
FIXTURES = Path(__file__).parent / "fixtures"
RAW_DIR = FIXTURES / "raw"

sys.path.insert(0, str(ROOT / "src"))

from ctdproc import plot_cast as module  # noqa: E402
from ctdproc.cli import main  # noqa: E402


@pytest.fixture(scope="module")
def cast_dir(tmp_path_factory):
    """The short fixture cast as cast 0, with its config."""
    folder = tmp_path_factory.mktemp("plot")
    shutil.copy(RAW_DIR / "MIXSED2_000_short.hex", folder / "MIXSED2_000.hex")
    shutil.copy(RAW_DIR / "MIXSED2_000.xmlcon", folder / "MIXSED2_000.xmlcon")

    cfg = (FIXTURES / "config.yaml").read_text().replace("\r\n", "\n")
    cfg = cfg.replace("__RAW_DIR__", folder.resolve().as_posix())
    cfg = cfg.replace("__OUT_DIR__", folder.resolve().as_posix())
    # oxygen listed in a step, as a user's config writes it
    cfg = cfg.replace('variables: ["conductivity","conductivity2"]\n    offset: [0.073,0.073]',
                      'variables: ["conductivity","conductivity2","oxygen"]\n    offset: [0.073,0.073,2.0]')
    # the short slice lies between 71 and 82 dbar, without a surface soak
    cfg = cfg.replace("remove_surface_soak: [True]", "remove_surface_soak: [False]")
    cfg = cfg.replace("max_soak_depth: [20]", "max_soak_depth: [79]")
    (folder / "config.yaml").write_text(cfg)
    return folder


def test_overview_is_saved(cast_dir, tmp_path):
    code = main(["plot", str(cast_dir / "config.yaml"), "0", "--pressure", "0", "7000",
                 "-o", str(tmp_path)])
    assert code == 0
    assert (tmp_path / "MIXSED2_000_overview.png").stat().st_size > 0


def test_steps_view_is_saved(cast_dir, tmp_path):
    code = main(["plot", str(cast_dir / "config.yaml"), "0", "--steps", "--pressure", "0", "7000",
                 "-o", str(tmp_path)])
    assert code == 0
    assert (tmp_path / "MIXSED2_000_steps.png").stat().st_size > 0


def test_overview_without_oxygen_sensor(cast_dir, tmp_path, monkeypatch):
    convert = module.convert_data

    def without_oxygen(*args, **kwargs):
        data = convert(*args, **kwargs)
        for column in ["oxygen", "oxygen2", "oxygen_voltage", "oxygen_voltage2"]:
            data[column] = np.nan
        return data

    monkeypatch.setattr(module, "convert_data", without_oxygen)
    module.plot_cast(cast_dir / "config.yaml", 0, top=0, output_dir=tmp_path)
    assert (tmp_path / "MIXSED2_000_overview.png").exists()


def test_pressure_range_without_scans_is_an_error(cast_dir, tmp_path):
    with pytest.raises(ValueError, match="no scans between 6000 and 7000 dbar"):
        module.plot_cast(cast_dir / "config.yaml", 0, top=6000, output_dir=tmp_path)


def test_flagged_scans_are_left_out():
    # the second value is a flag that a gain has rescaled
    data = pd.DataFrame({"salinity": [35.0, -9.99e-29 * 1.0001, 35.1, 35.2]})
    pressure = np.array([20.0, 30.0, 40.0, 900.0])
    values = module.good_values(data, "salinity", pressure, 10, 100)
    np.testing.assert_array_equal(values, [35.0, np.nan, 35.1, np.nan])
