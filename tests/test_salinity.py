"""Practical salinity is written whatever processing steps ran, and always matches
the conductivity, temperature and pressure that are written next to it."""

import sys
import warnings
from pathlib import Path

import gsw
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
FIXTURES = Path(__file__).parent / "fixtures"
RAW_DIR = FIXTURES / "raw"

sys.path.insert(0, str(ROOT / "src"))

from ctdproc.pipeline import apply_celltm, apply_salinity, apply_slope_correction  # noqa: E402

BAD = np.float64(-9.99e-29)


def _cast(n=300, seed=0):
    rng = np.random.default_rng(seed)
    pressure = np.linspace(5.0, 400.0, n)
    temperature = 12.0 - pressure / 100.0 + rng.normal(scale=0.002, size=n)
    conductivity = 3.6 - pressure / 500.0 + rng.normal(scale=0.0005, size=n)
    return pd.DataFrame({
        "pressure": pressure,
        "temperature": temperature,
        "conductivity": conductivity,
        "temperature2": temperature + 0.001,
        "conductivity2": conductivity * 1.0002,
    })


def _expected(data, cond, temp):
    return gsw.SP_from_C(10 * data[cond].to_numpy(), t=data[temp].to_numpy(), p=data["pressure"].to_numpy())


def test_both_pairs_are_computed_from_the_data():
    data = _cast()
    out, text = apply_salinity(data, BAD)
    np.testing.assert_array_equal(out["salinity"], _expected(data, "conductivity", "temperature"))
    np.testing.assert_array_equal(out["salinity2"], _expected(data, "conductivity2", "temperature2"))
    assert 20 < out["salinity"].min() and out["salinity"].max() < 40
    assert text == [
        "* salinity from conductivity, temperature and pressure\n",
        "* salinity2 from conductivity2, temperature2 and pressure\n",
    ]


@pytest.mark.parametrize("column", ["conductivity", "temperature", "pressure"])
def test_a_flagged_input_keeps_the_flag_and_only_there(column):
    data = _cast()
    data.loc[[10, 11, 200], column] = BAD
    out, _ = apply_salinity(data, BAD)
    flagged = np.array(sorted({10, 11, 200}))
    assert (out["salinity"].to_numpy()[flagged] == BAD).all()
    rest = np.setdiff1d(np.arange(len(out)), flagged)
    assert np.isfinite(out["salinity"].to_numpy()[rest]).all()
    assert (out["salinity"].to_numpy()[rest] != BAD).all()


def test_a_flag_in_the_secondary_pair_does_not_touch_the_primary_salinity():
    data = _cast()
    data.loc[5, "conductivity2"] = BAD
    out, _ = apply_salinity(data, BAD)
    assert out["salinity2"].iloc[5] == BAD
    assert out["salinity"].iloc[5] != BAD


def test_an_old_salinity_is_replaced_when_the_conductivity_has_changed():
    data = _cast()
    data, _ = apply_salinity(data, BAD)
    stale = data["salinity"].copy()
    data["conductivity"] = data["conductivity"] * 1.001
    out, _ = apply_salinity(data, BAD)
    assert not np.allclose(out["salinity"], stale)
    np.testing.assert_array_equal(out["salinity"], _expected(data, "conductivity", "temperature"))


def test_a_pair_with_missing_columns_is_skipped():
    data = _cast().drop(columns=["conductivity2", "temperature2"])
    out, text = apply_salinity(data, BAD)
    assert "salinity" in out.columns and "salinity2" not in out.columns
    assert len(text) == 1


def test_it_agrees_with_what_slope_correction_computes():
    data = _cast()
    data.loc[[7, 120], "conductivity"] = BAD
    step = {"variables": ["conductivity", "conductivity2"], "slope": [1.0002, 0.9998]}
    corrected, _ = apply_slope_correction(data.copy(), step, BAD)
    by_step = corrected[["salinity", "salinity2"]].copy()
    again, _ = apply_salinity(corrected.copy(), BAD)
    np.testing.assert_array_equal(again["salinity"], by_step["salinity"])
    np.testing.assert_array_equal(again["salinity2"], by_step["salinity2"])


def test_it_agrees_with_what_celltm_computes():
    data = _cast()
    data.loc[[7, 120], "conductivity"] = BAD
    step = {"variables": ["conductivity", "conductivity2"], "amplitude": [0.03, 0.03], "time_constant": [7.0, 7.0]}
    corrected, _ = apply_celltm(data.copy(), step, 1 / 24, BAD)
    by_step = corrected[["salinity", "salinity2"]].copy()
    again, _ = apply_salinity(corrected.copy(), BAD)
    np.testing.assert_array_equal(again["salinity"], by_step["salinity"])
    np.testing.assert_array_equal(again["salinity2"], by_step["salinity2"])


NO_STEPS = "features: []\n"
SLOPE_THEN_FILTER = '''features:
  - name: "slope_corr"
    variables: ["conductivity","conductivity2"]
    slope: [1.0004,0.9997]
  - name: "low_filter"
    variables: ["conductivity","conductivity2"]
    time_constant: [0.5,0.5]
'''
BIN_ONLY = '''features:
  - name: "bin"
    bin_type: ["elapsed_time"]
    bin_size: [1.0]
    type_profile: ["BOTH"]
'''


def _run(out_dir, features):
    from ctdproc.main import CTD_process

    cfg = (FIXTURES / "config.yaml").read_text().replace("\r\n", "\n")
    cfg = cfg[: cfg.index("features:")] + features
    cfg = cfg.replace("__RAW_DIR__", RAW_DIR.resolve().as_posix()).replace("__OUT_DIR__", out_dir.resolve().as_posix())
    (out_dir / "config.yaml").write_text(cfg)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        CTD_process(str(out_dir / "config.yaml"))


def _read(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    end = lines.index("*END*")
    names = [line.split("=", 1)[1].split(":", 1)[0].strip() for line in lines[:end] if line.startswith("# name ")]
    return pd.read_csv(path, sep=r"\s+", header=None, names=names, skiprows=end + 1), lines[:end]


def _flagged(values):
    return np.isclose(values, BAD, rtol=1e-3, atol=0)


def _assert_matches_the_written_columns(data, sal, cond, temp):
    valid = ~(_flagged(data[sal]) | _flagged(data[cond]) | _flagged(data[temp]) | _flagged(data["prDM"]))
    valid &= data[sal].notna()
    expected = gsw.SP_from_C(10 * data[cond][valid], t=data[temp][valid], p=data["prDM"][valid])
    assert valid.sum() > 1000
    np.testing.assert_allclose(data[sal][valid], expected, atol=2e-3)


@pytest.fixture(scope="module")
def no_steps(tmp_path_factory):
    out = tmp_path_factory.mktemp("sal_none")
    _run(out, NO_STEPS)
    return out


@pytest.fixture(scope="module")
def slope_then_filter(tmp_path_factory):
    out = tmp_path_factory.mktemp("sal_filter")
    _run(out, SLOPE_THEN_FILTER)
    return out


@pytest.fixture(scope="module")
def bin_only(tmp_path_factory):
    out = tmp_path_factory.mktemp("sal_bin")
    _run(out, BIN_ONLY)
    return out


def test_a_run_without_steps_writes_salinity_from_the_uncorrected_conductivity(no_steps):
    data, header = _read(no_steps / "MIXSED2_000_24hz.cnv")
    assert {"sal00", "sal11"} <= set(data.columns)
    _assert_matches_the_written_columns(data, "sal00", "c0S/m", "t090C")
    _assert_matches_the_written_columns(data, "sal11", "c1S/m", "t190C")
    assert "* salinity from conductivity, temperature and pressure" in header
    assert "* salinity2 from conductivity2, temperature2 and pressure" in header


def test_salinity_follows_a_conductivity_step_that_comes_after_slope_correction(slope_then_filter):
    data, _ = _read(slope_then_filter / "MIXSED2_000_24hz.cnv")
    _assert_matches_the_written_columns(data, "sal00", "c0S/m", "t090C")
    _assert_matches_the_written_columns(data, "sal11", "c1S/m", "t190C")


def test_binned_files_get_salinity_without_celltm_or_slope_correction(bin_only):
    data, header = _read(bin_only / "MIXSED2_000_1sec.cnv")
    assert {"sal00", "sal11"} <= set(data.columns)
    good = data[~_flagged(data["sal00"]) & data["sal00"].notna()]
    # the last bins are out of the water, where the conductivity and so the salinity are near zero
    assert len(good) > 100 and good["sal00"].between(25, 40).mean() > 0.9
    assert 33 < good["sal00"].median() < 36
    assert sum(line.startswith("* salinity from") for line in header) == 1


def test_the_processing_log_names_the_salinity_once(bin_only):
    for name in ("MIXSED2_000_24hz.cnv", "MIXSED2_000_1sec.cnv"):
        _, header = _read(bin_only / name)
        assert sum(line.startswith("* salinity from") for line in header) == 1, name
        assert sum(line.startswith("* salinity2 from") for line in header) == 1, name
