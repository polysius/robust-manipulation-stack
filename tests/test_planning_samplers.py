import numpy as np
import pytest

from robust_manipulation.config import PlannerConfig
from robust_manipulation.planning.samplers import (
    CellSampler,
    EndBiasSampler,
    make_sampler,
    random_order,
)

LIMITS = np.column_stack([-np.arange(1.0, 8.0), np.linspace(0.5, 2.0, 7)])


def draw(sampler, count, valid=True):
    samples = []
    for _ in range(count):
        samples.append(sampler.propose())
        sampler.report(valid)
    return np.array(samples)


def within_limits(samples):
    return np.all((samples >= LIMITS[:, 0]) & (samples <= LIMITS[:, 1]))


@pytest.mark.parametrize("name", ["uniform", "cell", "halton"])
def test_samples_respect_limits_and_repeat_with_the_seed(name):
    def samples():
        return draw(make_sampler(name, LIMITS, np.random.default_rng(3), PlannerConfig()), 300)

    first = samples()
    assert within_limits(first)
    np.testing.assert_array_equal(first, samples())


def test_unknown_sampler_name_is_rejected():
    with pytest.raises(ValueError):
        make_sampler("sobol", LIMITS, np.random.default_rng(0), PlannerConfig())


def test_random_order_is_a_permutation():
    assert sorted(random_order(100, np.random.default_rng(0))) == list(range(100))


def test_cell_sampler_puts_one_sample_in_each_level_one_cell():
    sampler = CellSampler(LIMITS, np.random.default_rng(0), retries=5)
    samples = draw(sampler, 1 + 128)

    unit = (samples[1:] - LIMITS[:, 0]) / (LIMITS[:, 1] - LIMITS[:, 0])
    cells = {tuple(row) for row in (unit >= 0.5)}
    assert len(cells) == 128
    assert set(sampler.free_fractions.values()) == {1.0}


def test_cell_sampler_retries_then_moves_on_and_records_free_fractions():
    sampler = CellSampler(LIMITS, np.random.default_rng(0), retries=5)
    draw(sampler, 5, valid=False)
    assert sampler.free_fractions == {(0, 0): 0.0}

    draw(sampler, 1, valid=False)
    draw(sampler, 1, valid=True)
    assert sorted(sampler.free_fractions.values()) == [0.0, 0.5]


def test_end_bias_samples_cluster_around_the_center_within_limits():
    center = LIMITS[:, 1].copy()  # on the boundary, so clipping matters
    sampler = EndBiasSampler(center, 0.15, LIMITS, np.random.default_rng(0))
    samples = draw(sampler, 500)

    assert within_limits(samples)
    assert np.abs(samples - center).mean() < 0.15
