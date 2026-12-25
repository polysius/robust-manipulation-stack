"""Node samplers for the PRM (D3).

Every sampler works in joint space scaled to [0, 1] by the joint limits and
returns joint angles in radians. They share one interface, so the PRM applies the
same node-check policy to all of them: `propose()` a configuration, then
`report(valid)` whether it passed the check.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol

import numpy as np
from scipy.stats import qmc

from robust_manipulation.config import PlannerConfig


class Sampler(Protocol):
    def propose(self) -> np.ndarray:
        """The next configuration to try."""
        ...

    def report(self, valid: bool) -> None:
        """Whether the last proposed configuration was collision free."""
        ...


def scale_to_limits(unit: np.ndarray, limits: np.ndarray) -> np.ndarray:
    """Joint angles for coordinates in [0, 1]."""
    lower, upper = limits.T
    return lower + unit * (upper - lower)


class UniformSampler:
    """Independent uniform samples, the default and the baseline."""

    def __init__(self, limits: np.ndarray, rng: np.random.Generator) -> None:
        self.limits = limits
        self.rng = rng

    def propose(self) -> np.ndarray:
        return scale_to_limits(self.rng.random(len(self.limits)), self.limits)

    def report(self, valid: bool) -> None:
        pass


def random_order(count: int, rng: np.random.Generator) -> Iterator[int]:
    """0..count-1 shuffled, one at a time.

    A lazy Fisher-Yates shuffle: a deep cell level has millions of cells, of
    which a roadmap visits only a few.
    """
    swapped: dict[int, int] = {}
    for position in range(count):
        chosen = int(rng.integers(position, count))
        value = swapped.get(chosen, chosen)
        swapped[chosen] = swapped.get(position, position)
        yield value


class CellSampler:
    """Geraerts and Overmars' cell-based sampling in joint space (D3).

    Level 0 is the whole space. Level L halves every joint L times, giving
    2**(joints * L) cells that are visited in random order, so any prefix of the
    samples stays spread out. Each cell gets up to `retries` draws until one is
    valid. `free_fractions[(level, cell)]` records valid draws over draws.
    """

    def __init__(self, limits: np.ndarray, rng: np.random.Generator, retries: int) -> None:
        self.limits = limits
        self.rng = rng
        self.retries = retries
        self.free_fractions: dict[tuple[int, int], float] = {}
        self._cells = self._visit_order()
        self._next_cell()

    def propose(self) -> np.ndarray:
        level, cell = self._cell
        cells_per_joint = 2**level
        num_joints = len(self.limits)
        # The cell number's digits in base cells_per_joint are its coordinates.
        corner = np.array(
            [(cell // cells_per_joint**joint) % cells_per_joint for joint in range(num_joints)]
        )
        unit = (corner + self.rng.random(num_joints)) / cells_per_joint
        return scale_to_limits(unit, self.limits)

    def report(self, valid: bool) -> None:
        self._draws += 1
        if valid or self._draws >= self.retries:
            self.free_fractions[self._cell] = int(valid) / self._draws
            self._next_cell()

    def _next_cell(self) -> None:
        self._cell = next(self._cells)
        self._draws = 0

    def _visit_order(self) -> Iterator[tuple[int, int]]:
        level = 0
        while True:
            for cell in random_order(2 ** (len(self.limits) * level), self.rng):
                yield level, cell
            level += 1


class HaltonSampler:
    """A Halton sequence with a random scramble, so trials differ from each other."""

    def __init__(self, limits: np.ndarray, rng: np.random.Generator) -> None:
        self.limits = limits
        self._sequence = qmc.Halton(d=len(limits), scramble=True, seed=rng)

    def propose(self) -> np.ndarray:
        return scale_to_limits(self._sequence.random(1)[0], self.limits)

    def report(self, valid: bool) -> None:
        pass


class EndBiasSampler:
    """Gaussian samples around one configuration, for the narrow passage at a query's end."""

    def __init__(
        self, center: np.ndarray, sigma: float, limits: np.ndarray, rng: np.random.Generator
    ) -> None:
        self.center = center
        self.sigma = sigma
        self.limits = limits
        self.rng = rng

    def propose(self) -> np.ndarray:
        lower, upper = self.limits.T
        return np.clip(self.rng.normal(self.center, self.sigma), lower, upper)

    def report(self, valid: bool) -> None:
        pass


def make_sampler(
    name: str, limits: np.ndarray, rng: np.random.Generator, config: PlannerConfig
) -> Sampler:
    """The sampler that PlannerConfig.sampler names."""
    if name == "uniform":
        return UniformSampler(limits, rng)
    if name == "cell":
        return CellSampler(limits, rng, config.cell_retries)
    if name == "halton":
        return HaltonSampler(limits, rng)
    raise ValueError(f"unknown sampler {name!r}; expected 'uniform', 'cell' or 'halton'")
