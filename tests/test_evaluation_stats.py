import warnings

import numpy as np
import pytest

from robust_manipulation.evaluation.stats import (
    bootstrap_interval,
    exact_mcnemar_p,
    iqr_ratio,
    linear_percentile,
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


@pytest.mark.parametrize(
    "values, percentile, expected",
    [
        # Halfway between a finite value and an infinite one: numpy says nan.
        ([0.1, 0.5, np.inf, np.inf], 50, np.inf),
        # Exactly on a finite value whose neighbor is infinite: numpy says nan.
        ([0.1, 0.5, 0.7, np.inf, np.inf], 50, 0.7),
        # Between two infinite values.
        ([0.1, np.inf, np.inf, np.inf], 80, np.inf),
        # All finite: numpy's own answer.
        ([1.0, 2.0, 3.0, 4.0], 50, 2.5),
    ],
)
def test_linear_percentile_stays_defined_among_infinite_values(values, percentile, expected):
    assert linear_percentile(np.array(values), percentile) == expected


def test_exact_mcnemar_matches_hand_computed_values():
    assert exact_mcnemar_p(8, 0) == pytest.approx(2 * 0.5**8)
    # One or fewer of 6 fair coin flips, doubled: 2 * (1 + 6) / 64.
    assert exact_mcnemar_p(5, 1) == pytest.approx(14 / 64)


def test_exact_mcnemar_is_one_without_evidence_either_way():
    assert exact_mcnemar_p(0, 0) == 1.0
    assert exact_mcnemar_p(3, 3) == 1.0


def test_exact_mcnemar_is_symmetric():
    assert exact_mcnemar_p(15, 6) == pytest.approx(exact_mcnemar_p(6, 15))
