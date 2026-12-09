"""ctdcalfit_finder: the ladder on real fixture values and the finder end to end."""

import shutil
import sys
from io import StringIO
from pathlib import Path

import gsw
import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).parent.parent
FIXTURES = Path(__file__).parent / "fixtures"
sys.path.insert(0, str(ROOT / "src"))

from ctdproc.bottle_pairs import collect_bottle_pairs
from ctdproc.ctdcalfit_finder import LADDER, ctdcalfit_finder, fit_ladder, read_settings
from ctdproc.load import convert_data, load_raw_data
from ctdproc.processing import slope_for_correction

CAST = "MIXSED2_000"
NO_CLIPPING = {"outlier_sigma": 1e9}


@pytest.fixture(scope="module")
def table():
    """Real fixture values every 150th scan, the secondary conductivity as the 'bottle' value."""
    raw = load_raw_data(FIXTURES / "raw" / f"{CAST}.hex")
    data = convert_data(
        raw, FIXTURES / "raw" / f"{CAST}.xmlcon", 1 / 24, convert_optional=False
    )
    data = data.iloc[::150].reset_index(drop=True)
    return pd.DataFrame(
        {
            "Station": CAST,
            "No_bottle": np.arange(len(data)),
            "pressure": data["pressure"],
            "temperature": data["temperature"],
            "conductivity": data["conductivity"],
            "conductivity_bottle": data["conductivity2"],
        }
    )


def test_settings_defaults():
    settings = read_settings({})
    assert settings["outlier_rule"] == "sigma_clip"
    assert settings["outlier_sigma"] == 3.0
    assert settings["outlier_model"] == "gain"
    assert settings["fit_pressure_range"] is None
    assert settings["include_temperature"] is False


@pytest.mark.parametrize(
    "block",
    [
        {"outlier_rule": "median"},
        {"outlier_model": "cubic"},
        {"fit_pressure_range": [1000, 500]},
        {"fit_pressure_range": [100]},
        {"outlier_model": "gain_offset_P_T"},
    ],
)
def test_settings_reject_bad_values(block):
    with pytest.raises(ValueError, match="config error"):
        read_settings(block)


def test_gain_row_is_slope_for_correction_on_real_values(table):
    summary, detail = fit_ladder(table, read_settings(NO_CLIPPING))
    gain = summary.set_index("model").loc["gain"]
    expected = slope_for_correction(
        table["conductivity"].to_numpy(), table["conductivity_bottle"].to_numpy()
    )
    assert gain["n_outliers"] == 0
    assert gain["gain"] == pytest.approx(expected, abs=1e-12)


def test_every_model_is_fitted_to_the_same_bottles(table):
    summary, _ = fit_ladder(table, read_settings(NO_CLIPPING))
    assert list(summary["model"]) == list(LADDER)
    assert summary["n_used"].nunique() == 1
    assert summary["n_used"].iloc[0] == len(table)


def test_a_nested_model_never_fits_worse_than_the_one_inside_it(table):
    """Least squares: adding terms cannot raise the residual sum of squares."""
    summary, _ = fit_ladder(table, read_settings(NO_CLIPPING))
    rms = summary.set_index("model")["rms_after"]
    assert rms["offset_P"] <= rms["offset"] + 1e-15
    assert rms["gain_offset"] <= rms["offset"] + 1e-15
    assert rms["gain_offset_P"] <= rms["offset_P"] + 1e-15
    assert rms["gain_offset_P"] <= rms["gain_offset"] + 1e-15
    assert rms["gain_offset_P"] <= rms["gain"] + 1e-15


def test_the_planted_bottle_is_an_outlier_and_outliers_are_flagged_4(table):
    bad = table.copy()
    bad.loc[10, "conductivity_bottle"] += 0.05
    summary, detail = fit_ladder(bad, read_settings({}))
    assert detail.loc[10, "outlier"]
    assert not detail.loc[10, "used"]
    assert (detail.loc[detail["outlier"], "flag_gain"] == 4).all()
    assert (summary["n_outliers"] == int(detail["outlier"].sum())).all()
    assert (summary["n_used"] + summary["n_outliers"] == len(bad)).all()


def test_pressure_range_leaves_other_bottles_unfitted_but_judged(table):
    settings = read_settings({**NO_CLIPPING, "fit_pressure_range": [20, 60]})
    summary, detail = fit_ladder(table, settings)
    inside = (table["pressure"] >= 20) & (table["pressure"] <= 60)
    assert summary["n_used"].iloc[0] == int(inside.sum())
    assert (detail["used"] == inside).all()
    assert set(detail["flag_offset"][~inside]) <= {2, 3}


def test_temperature_model_is_added_on_request(table):
    summary, _ = fit_ladder(table, read_settings({**NO_CLIPPING, "include_temperature": True}))
    assert list(summary["model"])[-1] == "gain_offset_P_T"
    assert summary["ct1"].iloc[-1] == summary["ct1"].iloc[-1]  # not NaN


def test_variance_inflation_is_reported_only_when_two_predictors_are_in_the_model(table):
    summary, _ = fit_ladder(table, read_settings(NO_CLIPPING))
    by_model = summary.set_index("model")
    assert np.isnan(by_model.loc["gain", "max_vif"])
    assert np.isnan(by_model.loc["offset_P", "max_vif"])  # one predictor besides the constant
    assert np.isfinite(by_model.loc["gain_offset_P", "max_vif"])


@pytest.fixture(scope="module")
def cast_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("cast")
    raw = FIXTURES / "raw"
    shutil.copy(raw / f"{CAST}.hex", folder / f"{CAST}.hex")
    shutil.copy(raw / f"{CAST}.xmlcon", folder / f"{CAST}.XMLCON")
    shutil.copy(raw / f"{CAST}.bl", folder / f"{CAST}.bl")
    return folder


def test_finder_end_to_end_recovers_a_gain_built_into_the_bottle_salinity(cast_dir, tmp_path):
    """Bottle salinities computed from 1.001 * the CTD conductivity must give a gain of 1.001."""
    config = {"constants": {"sample_interval": "1/24"}}
    block = {"scan_offset": [2], "scan_duration": [2]}
    probe = collect_bottle_pairs(
        config,
        pd.DataFrame({"Station": CAST, "No_bottle": [1, 2, 3, 4, 5], "Sal_avg": 35.0}),
        cast_dir, 1 / 24, 2, 2, "temperature", "conductivity",
    )
    salinity = gsw.SP_from_C(
        10 * 1.001 * probe["conductivity"].to_numpy(),
        probe["temperature"].to_numpy(),
        probe["pressure"].to_numpy(),
    )
    bottles = tmp_path / "Bottle_Salinity.csv"
    pd.DataFrame(
        {"Station": CAST, "No_bottle": [1, 2, 3, 4, 5], "Sal_avg": salinity}
    ).to_csv(bottles, index=False)

    yaml_file = tmp_path / "config.yaml"
    yaml_file.write_text(
        yaml.safe_dump(
            {
                "constants": {"sample_interval": "1/24"},
                "features": [],
                "ctdcalfit_settings": {
                    "bottle_sal_file": str(bottles),
                    "scan_offset": [2],
                    "scan_duration": [2],
                    "temperature_sensors": ["temperature"],
                    "conductivity_sensors": ["conductivity"],
                },
            }
        )
    )
    out = tmp_path / "out"
    ctdcalfit_finder(yaml_file, data_dir=cast_dir, output_dir=out)

    report = (out / "ctdcalfit_report.csv").read_bytes().decode("utf-8")
    assert "\r" not in report
    assert (out / "ctdcalfit_residuals_conductivity.png").exists()
    summary_part, detail_part = report.split("\n\n# ===")
    summary = pd.read_csv(StringIO(summary_part), comment="#").set_index("model")
    assert summary.loc["gain", "gain"] == pytest.approx(1.001, abs=1e-6)
    assert summary.loc["gain", "n_used"] == 5
    detail = pd.read_csv(StringIO("# ===" + detail_part), comment="#")
    assert len(detail) == 5
    assert (detail["flag_gain"] == 2).all()
