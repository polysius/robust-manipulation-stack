import warnings

import numpy as np
import pytest

from robust_manipulation.evaluation.stats import (
    bootstrap_interval,
    iqr_ratio,
    median_difference,
    wilson_interval,
)


def test_wilson_interval_matches_the_textbook_value():
    low, high = wilson_interval(8, 10)
    assert low == pytest.approx(0.4902, abs=1e-4)
    assert high == pytest.approx(0.9433, abs=1e-4)


def test_wilson_interval_stays_inside_zero_and_one():
    assert wilson_interval(0, 10)[0] == 0.0
    assert wilson_interval(10, 10)[1] == pytest.approx(1.0)
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_bootstrap_interval_covers_a_clear_shift_and_excludes_zero():
    rng = np.random.default_rng(0)
    slower = rng.normal(10.0, 1.0, size=50)
    faster = rng.normal(8.0, 1.0, size=50)
    low, high = bootstrap_interval(slower, faster, median_difference, rng, resamples=2000)
    assert 0.0 < low < 2.0 < high


def test_iqr_ratio_of_a_scaled_sample_is_the_scale():
    values = np.arange(100.0)
    assert iqr_ratio(3 * values, values) == pytest.approx(3.0)
    assert iqr_ratio(values, np.ones(10)) == float("inf")


def test_an_interval_end_among_infinite_resamples_is_infinite_not_nan():
    # A constant baseline has no spread, so every resample's IQR ratio is infinite.
    rng = np.random.default_rng(0)
    spread = rng.normal(size=50)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        low, high = bootstrap_interval(spread, np.ones(50), iqr_ratio, rng, resamples=500)
    assert low == high == float("inf")
