"""Residual-fit primitives: expected values come from hand calculation, not from the code."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
FIXTURES = Path(__file__).parent / "fixtures"
sys.path.insert(0, str(ROOT / "src"))

from ctdproc.load import convert_data, load_raw_data
from ctdproc.processing import slope_for_correction
from ctdproc.residual_fit import (
    correction,
    depth_band_flags,
    design_matrix,
    fit_model,
    fit_terms,
    nested_f_p_value,
    sigma_clip,
    two_pass_clip,
    variance_inflation,
)

# x = 1, 2, 3, 4 and y = 1, 3, 2, 4: mean 2.5 and 2.5, Sxx = 5, Sxy = 4, so the line is
# y = 0.5 + 0.8 x, the residuals are -0.3, 0.9, -0.9, 0.3 and RSS = 1.8 on 2 degrees of
# freedom, s2 = 0.9.
X4 = np.array([1.0, 2.0, 3.0, 4.0])
Y4 = np.array([1.0, 3.0, 2.0, 4.0])


@pytest.fixture(scope="module")
def cast():
    raw = load_raw_data(FIXTURES / "raw" / "MIXSED2_000.hex")
    data = convert_data(
        raw, FIXTURES / "raw" / "MIXSED2_000.xmlcon", 1 / 24, convert_optional=False
    )
    return data.iloc[::150].reset_index(drop=True)


def test_line_fit_matches_the_hand_calculation():
    x = design_matrix(("1", "P"), X4, X4, X4)
    coefficients, errors, rss, dof = fit_terms(Y4, x)
    np.testing.assert_allclose(coefficients, [0.5, 0.8], atol=1e-12)
    assert rss == pytest.approx(1.8, abs=1e-12)
    assert dof == 2
    # se(slope) = sqrt(s2 / Sxx) and se(intercept) = sqrt(s2 * (1/n + mean(x)^2 / Sxx))
    np.testing.assert_allclose(
        errors, [np.sqrt(0.9 * (0.25 + 6.25 / 5)), np.sqrt(0.9 / 5)], atol=1e-12
    )


def test_fit_with_no_degrees_of_freedom_gives_nan_errors():
    x = design_matrix(("1", "P"), X4[:2], X4[:2], X4[:2])
    coefficients, errors, rss, dof = fit_terms(Y4[:2], x)
    assert dof == 0
    assert np.all(np.isnan(errors)) and np.all(np.isnan(coefficients))


def test_dependent_columns_give_nan_instead_of_an_arbitrary_answer():
    x = design_matrix(("1", "P", "C"), X4, 2 * X4, X4)
    coefficients, errors, _, _ = fit_terms(Y4, x)
    assert np.all(np.isnan(coefficients)) and np.all(np.isnan(errors))


def test_nested_f_test_p_value_is_one_fifth_in_the_hand_example():
    # Constant only: RSS = Syy = 5 (k = 1). Line: RSS = 1.8 (k = 2), n = 4.
    # F = (5 - 1.8) / (1.8 / 2) = 3.5556. With 1 and 2 degrees of freedom the F value is
    # t squared with 2 degrees of freedom, whose two-sided p is 1 - t / sqrt(t^2 + 2) = 0.2.
    assert nested_f_p_value(5.0, 1, 1.8, 2, 4) == pytest.approx(0.2, abs=1e-12)


def test_nested_f_test_without_spare_degrees_of_freedom_is_nan():
    assert np.isnan(nested_f_p_value(5.0, 1, 0.0, 2, 2))


def test_variance_inflation_of_two_predictors_with_correlation_point_eight():
    # corr(x1, x2) = Sxy / sqrt(Sxx Syy) = 4 / 5 = 0.8, so VIF = 1 / (1 - 0.64).
    factors = variance_inflation({"a": X4, "b": Y4})
    assert factors["a"] == pytest.approx(1 / 0.36, rel=1e-12)
    assert factors["b"] == pytest.approx(1 / 0.36, rel=1e-12)


def test_variance_inflation_of_an_exactly_dependent_predictor_is_infinite():
    factors = variance_inflation({"a": X4, "b": 3 * X4 + 1})
    assert np.isinf(factors["a"]) and np.isinf(factors["b"])


def test_gain_model_is_the_slope_of_slope_for_correction(cast):
    """y = b - a = (m - 1) a, so cc1 + 1 must equal the through-origin slope of b on a."""
    a = cast["conductivity"].to_numpy()
    b = cast["conductivity2"].to_numpy()
    result = fit_model("gain", b - a, cast["pressure"], a, cast["temperature"])
    assert 1 + result["cc1"] == pytest.approx(slope_for_correction(a, b), abs=1e-12)
    assert np.isnan(result["c0"]) and np.isnan(result["cp1"]) and np.isnan(result["ct1"])


def test_all_terms_are_recovered_from_a_noise_free_residual_on_real_values(cast):
    p = cast["pressure"].to_numpy()
    c = cast["conductivity"].to_numpy()
    t = cast["temperature"].to_numpy()
    y = 0.002 + 1e-6 * p + 3e-4 * c - 5e-5 * t
    result = fit_model("gain_offset_P_T", y, p, c, t)
    assert result["c0"] == pytest.approx(0.002, abs=1e-8)
    assert result["cp1"] == pytest.approx(1e-6, abs=1e-10)
    assert result["cc1"] == pytest.approx(3e-4, abs=1e-8)
    assert result["ct1"] == pytest.approx(-5e-5, abs=1e-8)
    assert result["rss"] == pytest.approx(0.0, abs=1e-18)


def test_correction_leaves_the_fitted_residual(cast):
    p = cast["pressure"].to_numpy()
    c = cast["conductivity"].to_numpy()
    t = cast["temperature"].to_numpy()
    y = cast["conductivity2"].to_numpy() - c
    result = fit_model("offset_P", y, p, c, t)
    left = y - correction(result, p, c, t)
    assert float(left @ left) == pytest.approx(result["rss"], rel=1e-9)


def test_sigma_clip_drops_only_the_planted_outlier():
    y = np.linspace(-0.1, 0.1, 30)
    y[7] = 5.0
    keep = sigma_clip(y, design_matrix(("1",), y, y, y), n_sigma=3.0)
    assert list(np.flatnonzero(~keep)) == [7]


def test_sigma_clip_keeps_clean_data_whole():
    y = np.linspace(-0.1, 0.1, 30)
    assert sigma_clip(y, design_matrix(("1",), y, y, y)).all()


def test_two_pass_clip_drops_only_the_planted_outlier():
    y = np.linspace(-0.1, 0.1, 30)
    y[3] = -5.0
    assert list(np.flatnonzero(~two_pass_clip(y))) == [3]


def test_depth_band_flags_use_the_limit_of_each_band():
    # limits: > 2000 dbar 0.0002, 1000-2000 0.0005, 500-1000 0.001, <= 500 0.002 S/m
    pressure = np.array([2500.0, 2500.0, 1500.0, 1500.0, 600.0, 600.0, 500.0, 100.0, 100.0, 100.0])
    residual = np.array([0.00015, 0.00025, 0.00045, 0.00055, 0.0009, 0.0011, 0.0019, 0.0021, -0.0021, np.nan])
    flags = depth_band_flags(residual, pressure)
    assert list(flags) == [2, 3, 2, 3, 2, 3, 2, 3, 3, 9]
