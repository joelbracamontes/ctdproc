"""Oxygen is a derived quantity: it is recomputed from the oxygen voltage and the final
temperature, pressure and salinity, so corrections to those reach it."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).parent.parent
FIXTURES = Path(__file__).parent / "fixtures"
RAW_DIR = FIXTURES / "raw"
sys.path.insert(0, str(ROOT / "src"))

import seabirdscientific.conversion as conv
import seabirdscientific.processing as proc

from ctdproc.load import convert_data, load_raw_data
from ctdproc.parsers import load_xmlcon
from ctdproc.pipeline import (
    apply_align,
    apply_oxygen,
    apply_salinity,
    apply_slope_correction,
)
from ctdproc.processing import check_derived_not_edited

BAD = np.float64(-9.99e-29)
DT = 1 / 24
COEFS = load_xmlcon(RAW_DIR / "MIXSED2_000.xmlcon").oxygen_primary


@pytest.fixture(scope="module")
def converted():
    raw = load_raw_data(RAW_DIR / "MIXSED2_000_short.hex", xmlconfile=RAW_DIR / "MIXSED2_000.xmlcon")
    return convert_data(raw, RAW_DIR / "MIXSED2_000.xmlcon", DT)


def _oxygen(voltage, temperature, pressure, salinity):
    return np.asarray(
        conv.convert_sbe43_oxygen(
            voltage=np.asarray(voltage, dtype=float),
            temperature=np.asarray(temperature, dtype=float),
            pressure=np.asarray(pressure, dtype=float),
            salinity=np.asarray(salinity, dtype=float),
            coefs=COEFS,
            apply_tau_correction=True,
            apply_hysteresis_correction=True,
            window_size=1,
            sample_interval=DT,
        )
    )


def test_the_load_time_oxygen_is_reproduced_when_nothing_was_corrected(converted):
    data, _ = apply_salinity(converted.copy(), BAD)
    out, text = apply_oxygen(data, COEFS, DT, BAD)
    np.testing.assert_allclose(out["oxygen"], converted["oxygen"], rtol=1e-12, atol=0)
    assert text == ["* oxygen from oxygen_voltage, temperature, pressure and salinity\n"]


def test_a_conductivity_correction_reaches_the_oxygen(converted):
    data, _ = apply_slope_correction(
        converted.copy(), {"variables": ["conductivity"], "slope": [1.01]}, BAD
    )
    data, _ = apply_salinity(data, BAD)
    out, _ = apply_oxygen(data, COEFS, DT, BAD)
    expected = _oxygen(
        converted["oxygen_voltage"], data["temperature"], data["pressure"], data["salinity"]
    )
    np.testing.assert_allclose(out["oxygen"], expected, rtol=1e-12, atol=0)
    assert np.abs(out["oxygen"] - converted["oxygen"]).max() > 1e-3


def test_aligning_the_voltage_moves_the_oxygen(converted):
    data, _ = apply_align(
        converted.copy(), {"variables": ["oxygen_voltage"], "offset": [0.5]}, DT, BAD
    )
    data, _ = apply_salinity(data, BAD)
    out, _ = apply_oxygen(data, COEFS, DT, BAD)
    shifted = proc.align_ctd(
        x=converted["oxygen_voltage"], offset=0.5, sample_interval=DT, flag_value=BAD
    )
    np.testing.assert_array_equal(out["oxygen_voltage"], shifted)
    flagged = out["oxygen"].to_numpy() == BAD
    assert 0 < flagged.sum() < 50
    assert (flagged == (np.asarray(shifted) == BAD)).all()
    assert np.abs(out["oxygen"][~flagged] - converted["oxygen"][~flagged]).max() > 1e-3


@pytest.mark.parametrize("column", ["temperature", "pressure", "salinity", "oxygen_voltage"])
def test_a_flagged_input_flags_the_oxygen_only_there(converted, column):
    data, _ = apply_salinity(converted.copy(), BAD)
    data.loc[[10, 11, 900], column] = BAD
    out, _ = apply_oxygen(data, COEFS, DT, BAD)
    bad = out["oxygen"].to_numpy() == BAD
    assert set(np.flatnonzero(bad)) >= {10, 11, 900}
    assert np.isfinite(out["oxygen"].to_numpy()[~bad]).all()
    far = np.arange(len(out)) > 1000
    reference, _ = apply_oxygen(apply_salinity(converted.copy(), BAD)[0], COEFS, DT, BAD)
    np.testing.assert_allclose(
        out["oxygen"].to_numpy()[far], reference["oxygen"].to_numpy()[far], rtol=1e-9
    )


def test_nothing_is_done_without_a_voltage_or_a_calibration(converted):
    data, _ = apply_salinity(converted.copy(), BAD)
    unchanged, text = apply_oxygen(data.copy(), None, DT, BAD)
    assert text == [] and unchanged.equals(data)
    no_voltage = data.copy()
    no_voltage["oxygen_voltage"] = np.nan
    unchanged, text = apply_oxygen(no_voltage.copy(), COEFS, DT, BAD)
    assert text == [] and unchanged.equals(no_voltage)


def test_the_salinity_must_be_computed_first(converted):
    with pytest.raises(ValueError, match="apply_salinity"):
        apply_oxygen(converted.drop(columns=["salinity"], errors="ignore").copy(), COEFS, DT, BAD)


def test_listing_oxygen_as_a_variable_is_refused():
    with pytest.raises(ValueError, match="oxygen_voltage"):
        check_derived_not_edited([{"name": "align", "variables": ["oxygen"], "offset": [1]}])
    check_derived_not_edited([{"name": "align", "variables": ["oxygen_voltage"], "offset": [1]}])
    check_derived_not_edited([{"name": "bin"}])
    check_derived_not_edited(None)


def test_a_full_run_writes_the_oxygen_of_the_corrected_conductivity(tmp_path):
    from ctdproc.main import CTD_process

    def run(name, features):
        out = tmp_path / name
        out.mkdir()
        config = {
            "constants": {
                "sample_interval": "1/24",
                "name": "MIXSED2",
                "ind": [0, 0],
                "convert": "yes",
                "convert_optional": "yes",
                "time_ref": "System UTC",
                "data_dir": RAW_DIR.resolve().as_posix(),
                "output_dir": out.resolve().as_posix(),
            },
            "features": features,
        }
        path = out / "config.yaml"
        path.write_text(yaml.safe_dump(config))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            CTD_process(str(path))
        lines = (out / "MIXSED2_000_24hz.cnv").read_text(encoding="utf-8").splitlines()
        end = lines.index("*END*")
        names = [
            line.split("=", 1)[1].split(":", 1)[0].strip()
            for line in lines[:end]
            if line.startswith("# name ")
        ]
        data = pd.read_csv(
            out / "MIXSED2_000_24hz.cnv", sep=r"\s+", header=None, names=names, skiprows=end + 1
        )
        return data, lines[:end]

    plain, _ = run("plain", [])
    fixed, header = run("fixed", [{"name": "slope_corr", "variables": ["conductivity"], "slope": [1.01]}])

    assert "sbeox0V" in plain.columns
    assert any("oxygen from oxygen_voltage" in line for line in header)
    shift = (fixed["sbeox0ML_L"] - plain["sbeox0ML_L"]).abs().max()
    assert shift > 1e-3
    expected = _oxygen(fixed["sbeox0V"], fixed["t090C"], fixed[fixed.columns[0]], fixed["sal00"])
    np.testing.assert_allclose(fixed["sbeox0ML_L"], expected, atol=2e-3, rtol=0)
