"""Interval estimates and paired tests for the evaluation.

D3's decision rule uses the intervals. Success rates get Wilson intervals,
which stay inside [0, 1] and behave at small counts where the normal
approximation does not. Medians and spreads get percentile bootstrap
intervals, because their sampling distributions have no simple closed form.
Two variants run on the same scenes are compared with an exact McNemar test.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.stats import binomtest

Z_95 = 1.959964  # standard normal quantile for a two-sided 95% interval


def wilson_interval(successes: int, trials: int, z: float = Z_95) -> tuple[float, float]:
    """The Wilson score interval for a binomial rate; (0, 1) when there are no trials."""
    if trials == 0:
        return 0.0, 1.0
    rate = successes / trials
    denominator = 1 + z**2 / trials
    center = (rate + z**2 / (2 * trials)) / denominator
    half_width = z * np.sqrt(rate * (1 - rate) / trials + z**2 / (4 * trials**2)) / denominator
    return float(max(0.0, center - half_width)), float(min(1.0, center + half_width))


def exact_mcnemar_p(gained: int, lost: int) -> float:
    """Two-sided exact McNemar p-value for paired successes and failures.

    Only the discordant pairs say which variant is better: the trials one gained
    and the trials it lost. If neither is better, each is a gain with probability
    0.5, which is a binomial test. It is exact rather than the usual chi-square
    approximation because the discordant counts here are small, often under the
    25 that the approximation needs. 1.0 when there are no discordant pairs.
    """
    discordant = gained + lost
    if discordant == 0:
        return 1.0
    return float(min(1.0, binomtest(gained, discordant, p=0.5).pvalue))


def bootstrap_interval(
    first: np.ndarray,
    second: np.ndarray,
    statistic: Callable[[np.ndarray, np.ndarray], float],
    rng: np.random.Generator,
    resamples: int = 10_000,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile interval of statistic(first, second), resampling each group on its own."""
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    values = np.empty(resamples)
    for index in range(resamples):
        values[index] = statistic(
            rng.choice(first, size=len(first)), rng.choice(second, size=len(second))
        )
    tail = (1 - level) / 2 * 100
    return linear_percentile(values, tail), linear_percentile(values, 100 - tail)


def linear_percentile(values: np.ndarray, percentile: float) -> float:
    """numpy's default (linear) percentile, kept well defined among infinite values.

    numpy interpolates between two neighboring values a and b as a + (b - a) * t,
    which is nan when either is infinite (an IQR ratio over a resample with no
    spread). Linear interpolation itself gives a there when t is 0, and
    otherwise the infinite neighbor.
    """
    with np.errstate(invalid="ignore"):
        value = float(np.percentile(values, percentile))
    if not np.isnan(value):
        return value
    ordered = np.sort(values)
    position = (len(ordered) - 1) * percentile / 100
    below, above = ordered[int(np.floor(position))], ordered[int(np.ceil(position))]
    if position == np.floor(position):
        return float(below)
    return float(below if np.isinf(below) else above)


def median_difference(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.median(first) - np.median(second))


def iqr_ratio(first: np.ndarray, second: np.ndarray) -> float:
    """Interquartile range of first over that of second; infinite when second has none."""
    spread_first = np.subtract(*np.percentile(first, [75, 25]))
    spread_second = np.subtract(*np.percentile(second, [75, 25]))
    return float(spread_first / spread_second) if spread_second > 0 else float("inf")
