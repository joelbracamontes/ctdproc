"""cond_polyfit step: the formula, the bad-flag rule, and agreement with the finder's fit."""

import sys
from pathlib import Path

import gsw
import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).parent.parent
FIXTURES = Path(__file__).parent / "fixtures"
sys.path.insert(0, str(ROOT / "src"))

from ctdproc.load import convert_data, load_raw_data
from ctdproc.pipeline import apply_cond_polyfit, apply_slope_correction
from ctdproc.processing import check_one_conductivity_correction, validate_features
from ctdproc.residual_fit import correction, fit_model

BAD = np.float64(-9.99e-29)


@pytest.fixture(scope="module")
def converted():
    raw = load_raw_data(FIXTURES / "raw" / "MIXSED2_000.hex")
    return convert_data(
        raw, FIXTURES / "raw" / "MIXSED2_000.xmlcon", 1 / 24, convert_optional=False
    )


def test_every_term_is_added_as_written(converted):
    step = {
        "variables": ["conductivity", "conductivity2"],
        "c0": [0.002, -0.001],
        "cp1": [1e-6, 2e-6],
        "cc1": [3e-4, -4e-4],
        "ct1": [5e-5, 6e-5],
    }
    result, _ = apply_cond_polyfit(converted.copy(), step, BAD)
    p = converted["pressure"]
    for var, temp, k in (("conductivity", "temperature", 0), ("conductivity2", "temperature2", 1)):
        expected = (
            converted[var]
            + step["c0"][k]
            + step["cp1"][k] * p
            + step["cc1"][k] * converted[var]
            + step["ct1"][k] * converted[temp]
        )
        np.testing.assert_allclose(result[var], expected, rtol=1e-13, atol=0)


def test_missing_terms_count_as_zero(converted):
    step = {"variables": ["conductivity"], "c0": [0.003]}
    result, _ = apply_cond_polyfit(converted.copy(), step, BAD)
    np.testing.assert_allclose(result["conductivity"], converted["conductivity"] + 0.003, rtol=1e-13)


def test_gain_alone_is_the_slope_correction(converted):
    """cc1 = m - 1 with nothing else is the multiplication by m of slope_corr."""
    m = 1.0013
    by_polyfit, _ = apply_cond_polyfit(
        converted.copy(), {"variables": ["conductivity"], "c0": [0.0], "cc1": [m - 1]}, BAD
    )
    by_slope, _ = apply_slope_correction(
        converted.copy(), {"variables": ["conductivity"], "slope": [m]}, BAD
    )
    np.testing.assert_allclose(by_polyfit["conductivity"], by_slope["conductivity"], rtol=1e-12)


def test_flagged_conductivity_stays_exactly_the_bad_flag(converted):
    data = converted.copy()
    data.loc[[5, 100, 2000], "conductivity"] = BAD
    result, _ = apply_cond_polyfit(
        data, {"variables": ["conductivity"], "c0": [0.002], "cc1": [1e-3]}, BAD
    )
    assert (result.loc[[5, 100, 2000], "conductivity"] == BAD).all()
    good = result.drop(index=[5, 100, 2000])["conductivity"]
    assert (good != BAD).all()


def test_the_step_leaves_the_residual_the_finder_reported(converted):
    """Fit the secondary against the primary at every 150th scan, apply the coefficients with
    the step, and the residual left at those scans must have the fit's own sum of squares."""
    sample = converted.iloc[::150]
    p = sample["pressure"].to_numpy()
    c = sample["conductivity"].to_numpy()
    t = sample["temperature"].to_numpy()
    y = sample["conductivity2"].to_numpy() - c
    fit = fit_model("gain_offset_P", y, p, c, t)

    step = {
        "variables": ["conductivity"],
        "c0": [fit["c0"]],
        "cp1": [fit["cp1"]],
        "cc1": [fit["cc1"]],
    }
    result, _ = apply_cond_polyfit(converted.copy(), step, BAD)
    left = sample["conductivity2"].to_numpy() - result.loc[sample.index, "conductivity"].to_numpy()
    assert float(left @ left) == pytest.approx(fit["rss"], rel=1e-9)
    np.testing.assert_allclose(left, y - correction(fit, p, c, t), atol=1e-14)


def test_processing_log_names_the_coefficients(converted):
    _, text = apply_cond_polyfit(
        converted.copy(), {"variables": ["conductivity"], "c0": [0.002], "cc1": [1e-3]}, BAD
    )
    assert "* cond_polyfit conductivity\n" in text
    assert any("c0 = 0.002" in line and "cc1 = 0.001" in line for line in text)


def test_lists_of_different_length_are_refused(converted):
    with pytest.raises(ValueError, match="cond_polyfit"):
        apply_cond_polyfit(
            converted.copy(),
            {"variables": ["conductivity", "conductivity2"], "c0": [0.002]},
            BAD,
        )


def test_an_unknown_variable_is_refused(converted):
    with pytest.raises(ValueError, match="not one of"):
        apply_cond_polyfit(converted.copy(), {"variables": ["salinity"], "c0": [0.0]}, BAD)


def test_slope_corr_and_cond_polyfit_cannot_be_combined():
    both = [{"name": "slope_corr"}, {"name": "cond_polyfit"}]
    with pytest.raises(ValueError, match="use one of them"):
        check_one_conductivity_correction(both)
    check_one_conductivity_correction([{"name": "slope_corr"}])
    check_one_conductivity_correction([{"name": "cond_polyfit"}])
    check_one_conductivity_correction(None)


def test_cond_polyfit_is_a_valid_step_name():
    validate_features([{"name": "cond_polyfit"}], ["cond_polyfit"])


def _run(tmp_path, name, features):
    import warnings

    from ctdproc.main import CTD_process

    out_dir = tmp_path / name
    out_dir.mkdir()
    config = {
        "constants": {
            "sample_interval": "1/24",
            "name": "MIXSED2",
            "ind": [0, 0],
            "convert": "yes",
            "time_ref": "System UTC",
            "data_dir": (FIXTURES / "raw").resolve().as_posix(),
            "output_dir": out_dir.resolve().as_posix(),
        },
        "features": features,
    }
    path = out_dir / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        CTD_process(str(path))
    return out_dir / "MIXSED2_000_24hz.cnv"


def _read_cnv(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    end = lines.index("*END*")
    names = [
        line.split("=", 1)[1].split(":", 1)[0].strip()
        for line in lines[:end]
        if line.startswith("# name ")
    ]
    data = pd.read_csv(path, sep=r"\s+", header=None, names=names, skiprows=end + 1)
    return data, lines[:end]


def test_a_full_run_writes_the_corrected_conductivity_and_its_salinity(tmp_path):
    step = {
        "name": "cond_polyfit",
        "variables": ["conductivity"],
        "c0": [0.002],
        "cp1": [1e-6],
        "cc1": [3e-4],
    }
    plain, _ = _read_cnv(_run(tmp_path, "plain", []))
    fitted, header = _read_cnv(_run(tmp_path, "fitted", [step]))

    assert any("cond_polyfit c0 = 0.002" in line for line in header)
    cond = [c for c in plain.columns if c.startswith("c0S")][0]
    pres = plain.columns[0]
    expected = (
        plain[cond] + 0.002 + 1e-6 * plain[pres] + 3e-4 * plain[cond]
    )
    np.testing.assert_allclose(fitted[cond], expected, atol=2e-6, rtol=0)

    temp = [c for c in plain.columns if c.startswith("t090")][0]
    sal = [c for c in plain.columns if c.startswith("sal00")][0]
    from_written = gsw.SP_from_C(
        10 * fitted[cond].to_numpy(), fitted[temp].to_numpy(), fitted[pres].to_numpy()
    )
    np.testing.assert_allclose(fitted[sal], from_written, atol=5e-4, rtol=0)
    assert not np.allclose(fitted[sal], plain[sal], atol=1e-3)
