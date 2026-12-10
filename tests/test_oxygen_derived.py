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
    apply_cond_polyfit,
    apply_oxygen,
    apply_salinity,
    apply_slope_correction,
)
from ctdproc.processing import oxygen_as_voltage, steps_with_oxygen_voltage

BAD = np.float64(-9.99e-29)
DT = 1 / 24
CALIBRATION = load_xmlcon(RAW_DIR / "MIXSED2_000.xmlcon")
COEFS = CALIBRATION.oxygen_primary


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
    out, text = apply_oxygen(data, CALIBRATION, DT, BAD)
    np.testing.assert_allclose(out["oxygen"], converted["oxygen"], rtol=1e-12, atol=0)
    assert text == ["* oxygen from oxygen_voltage, temperature, pressure and salinity\n"]


def test_a_conductivity_correction_reaches_the_oxygen(converted):
    data, _ = apply_slope_correction(
        converted.copy(), {"variables": ["conductivity"], "slope": [1.01]}, BAD
    )
    data, _ = apply_salinity(data, BAD)
    out, _ = apply_oxygen(data, CALIBRATION, DT, BAD)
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
    out, _ = apply_oxygen(data, CALIBRATION, DT, BAD)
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
    out, _ = apply_oxygen(data, CALIBRATION, DT, BAD)
    bad = out["oxygen"].to_numpy() == BAD
    assert set(np.flatnonzero(bad)) >= {10, 11, 900}
    assert np.isfinite(out["oxygen"].to_numpy()[~bad]).all()
    far = np.arange(len(out)) > 1000
    reference, _ = apply_oxygen(apply_salinity(converted.copy(), BAD)[0], CALIBRATION, DT, BAD)
    np.testing.assert_allclose(
        out["oxygen"].to_numpy()[far], reference["oxygen"].to_numpy()[far], rtol=1e-9
    )


def test_nothing_is_done_without_a_voltage_or_a_calibration(converted):
    data, _ = apply_salinity(converted.copy(), BAD)
    unchanged, text = apply_oxygen(data.copy(), None, DT, BAD)
    assert text == [] and unchanged.equals(data)
    no_voltage = data.copy()
    no_voltage["oxygen_voltage"] = np.nan
    unchanged, text = apply_oxygen(no_voltage.copy(), CALIBRATION, DT, BAD)
    assert text == [] and unchanged.equals(no_voltage)


def test_the_salinity_must_be_computed_first(converted):
    with pytest.raises(ValueError, match="apply_salinity"):
        apply_oxygen(converted.drop(columns=["salinity"], errors="ignore").copy(), CALIBRATION, DT, BAD)


def test_oxygen_in_a_config_means_the_voltage_column():
    assert oxygen_as_voltage(["temperature", "oxygen", "oxygen2"]) == [
        "temperature",
        "oxygen_voltage",
        "oxygen_voltage2",
    ]
    assert oxygen_as_voltage(None) == []
    features = [
        {"name": "align", "variables": ["conductivity", "oxygen"], "offset": [0.1, 0.5]},
        {"name": "bin"},
    ]
    steps = steps_with_oxygen_voltage(features)
    assert steps[0]["variables"] == ["conductivity", "oxygen_voltage"]
    assert steps[0]["offset"] == [0.1, 0.5]
    assert steps[1] == {"name": "bin"}
    assert features[0]["variables"] == ["conductivity", "oxygen"]
    assert steps_with_oxygen_voltage(None) == []


@pytest.mark.slow
def test_a_full_run_aligns_the_oxygen_and_writes_the_oxygen_of_the_corrected_conductivity(tmp_path):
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
    fixed, header = run(
        "fixed",
        [
            {"name": "align", "variables": ["oxygen"], "offset": [0.5]},
            {"name": "slope_corr", "variables": ["conductivity"], "slope": [1.01]},
        ],
    )

    assert "sbeox0V" in plain.columns
    assert sum("oxygen from oxygen_voltage" in line for line in header) == 1
    shifted = np.asarray(
        proc.align_ctd(x=plain["sbeox0V"], offset=0.5, sample_interval=DT, flag_value=BAD)
    )
    good = shifted != BAD
    np.testing.assert_allclose(fixed["sbeox0V"].to_numpy()[good], shifted[good], atol=1e-3, rtol=0)
    assert np.abs(fixed["sbeox0V"] - plain["sbeox0V"]).max() > 1e-3
    shift = (fixed["sbeox0ML_L"] - plain["sbeox0ML_L"]).abs().max()
    assert shift > 1e-3
    expected = _oxygen(fixed["sbeox0V"], fixed["t090C"], fixed[fixed.columns[0]], fixed["sal00"])
    kept = fixed["sbeox0V"].abs().to_numpy() > 1e-6
    assert 0 < (~kept).sum() < 50
    assert (fixed["sbeox0ML_L"].abs().to_numpy()[~kept] < 1e-6).all()
    np.testing.assert_allclose(fixed["sbeox0ML_L"].to_numpy()[kept], expected[kept], atol=2e-3, rtol=0)


def test_the_load_can_leave_the_oxygen_to_apply_oxygen(converted):
    raw = load_raw_data(RAW_DIR / "MIXSED2_000_short.hex", xmlconfile=RAW_DIR / "MIXSED2_000.xmlcon")
    lean = convert_data(raw, RAW_DIR / "MIXSED2_000.xmlcon", DT, convert_oxygen=False)
    assert lean["oxygen"].isna().all() and lean["oxygen2"].isna().all()
    np.testing.assert_array_equal(lean["oxygen_voltage"], converted["oxygen_voltage"])
    data, _ = apply_salinity(lean, BAD)
    out, _ = apply_oxygen(data, CALIBRATION, DT, BAD)
    np.testing.assert_allclose(out["oxygen"], converted["oxygen"], rtol=1e-12, atol=0)


def test_the_second_oxygen_uses_the_secondary_temperature_and_salinity(converted):
    from types import SimpleNamespace

    data = converted.copy()
    data["temperature2"] = data["temperature"] + 0.5
    data["oxygen_voltage2"] = converted["oxygen_voltage"] * 1.02
    data, _ = apply_salinity(data, BAD)
    calibration = SimpleNamespace(oxygen_primary=COEFS, oxygen_secondary=COEFS)
    out, text = apply_oxygen(data, calibration, DT, BAD)
    np.testing.assert_allclose(
        out["oxygen2"],
        _oxygen(data["oxygen_voltage2"], data["temperature2"], data["pressure"], data["salinity2"]),
        rtol=1e-12,
        atol=0,
    )
    assert np.abs(out["oxygen2"] - out["oxygen"]).max() > 0.1
    assert text[1] == "* oxygen2 from oxygen_voltage2, temperature2, pressure and salinity2\n"


def test_a_cast_without_a_second_oxygen_leaves_oxygen2_empty(converted):
    assert converted["oxygen2"].isna().all() and converted["oxygen_voltage2"].isna().all()
    data, _ = apply_salinity(converted.copy(), BAD)
    out, text = apply_oxygen(data, CALIBRATION, DT, BAD)
    assert out["oxygen2"].isna().all()
    assert len(text) == 1


def test_the_align_finder_can_search_the_oxygen(tmp_path):
    from ctdproc.ctdalign_finder import ctdalign_finder

    config = {
        "constants": {"sample_interval": "1/24", "name": "MIXSED2", "ind": [0, 0]},
        "alignment_settings": {
            "variable_lead": ["temperature"],
            "variable_lag": ["oxygen"],
            "max_lag": [240],
            "pressure_upper": [5.0],
            "pressure_lower": [40.0],
        },
    }
    path = tmp_path / "config_align.yaml"
    path.write_text(yaml.safe_dump(config))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ctdalign_finder(path, data_dir=RAW_DIR, output_dir=tmp_path)
    report = (tmp_path / "alignment_report.csv").read_bytes().decode("utf-8").replace("\r", "")
    from io import StringIO

    per_cast = pd.read_csv(StringIO(report.split("\n\n")[0]), comment="#")
    assert list(per_cast["variable_lag"]) == ["oxygen"]
    assert "oxygen_voltage" not in report
    assert np.isfinite(per_cast["lag_down_cast"].astype(float)).all()
    assert per_cast[["r_down_cast", "r_up_cast"]].abs().le(1).all().all()


@pytest.mark.parametrize("delay_scans", [12, 24, 48])
def test_the_align_finder_recovers_a_known_oxygen_delay(tmp_path, monkeypatch, delay_scans):
    import ctdproc.load as load_module
    from ctdproc.ctdalign_finder import ctdalign_finder

    original = load_module.convert_data

    def with_delayed_oxygen(*args, **kwargs):
        data = original(*args, **kwargs)
        temperature = data["temperature"].to_numpy()
        delayed = np.r_[np.full(delay_scans, temperature[0]), temperature[: len(temperature) - delay_scans]]
        data["oxygen_voltage"] = 2.0 - 0.1 * delayed
        return data

    monkeypatch.setattr(load_module, "convert_data", with_delayed_oxygen)
    config = {
        "constants": {"sample_interval": "1/24", "name": "MIXSED2", "ind": [0, 0]},
        "alignment_settings": {
            "variable_lead": ["temperature"],
            "variable_lag": ["oxygen"],
            "max_lag": [240],
            "pressure_upper": [5.0],
            "pressure_lower": [40.0],
        },
    }
    path = tmp_path / "config_align.yaml"
    path.write_text(yaml.safe_dump(config))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ctdalign_finder(path, data_dir=RAW_DIR, output_dir=tmp_path)
    report = (tmp_path / "alignment_report.csv").read_bytes().decode("utf-8").replace("\r", "")
    from io import StringIO

    per_cast = pd.read_csv(StringIO(report.split("\n\n")[0]), comment="#")
    expected = delay_scans * DT
    assert per_cast["lag_down_cast"].iloc[0] == pytest.approx(expected, abs=2 * DT)
    assert per_cast["lag_up_cast"].iloc[0] == pytest.approx(expected, abs=2 * DT)
    assert per_cast["r_down_cast"].abs().iloc[0] > 0.9
    assert per_cast["r_up_cast"].abs().iloc[0] > 0.9
    summary = pd.read_csv(StringIO(report.split("\n\n")[1]), comment="#")
    assert list(summary.columns) == [
        "cast_no", "variable_lead", "variable_lag",
        "lag_down_cast", "lag_up_cast", "r_down_cast", "r_up_cast",
    ]
    assert summary["r_down_cast"].iloc[0] == pytest.approx(per_cast["r_down_cast"].iloc[0])


def test_a_cond_polyfit_correction_reaches_the_oxygen(converted):
    data, _ = apply_cond_polyfit(
        converted.copy(), {"variables": ["conductivity"], "c0": [0.003], "cc1": [1e-3]}, BAD
    )
    data, _ = apply_salinity(data, BAD)
    out, _ = apply_oxygen(data, CALIBRATION, DT, BAD)
    expected = _oxygen(
        converted["oxygen_voltage"], data["temperature"], data["pressure"], data["salinity"]
    )
    np.testing.assert_allclose(out["oxygen"], expected, rtol=1e-12, atol=0)
    assert np.abs(out["oxygen"] - converted["oxygen"]).max() > 1e-4
