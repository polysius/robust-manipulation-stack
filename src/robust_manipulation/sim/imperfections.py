"""The drawn values of one trial's imperfections (ImperfectionConfig), for evaluation.

The simulator applies them: the encoders misread the arm, the table is not where
the stack thinks, the camera's depth is off by a scale, and the robot model that
self-calibration holds differs from the robot it sees.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from robust_manipulation.config import ImperfectionConfig

NUM_ARM_JOINTS = 7
_STREAM_KEY = 0x1A9  # names the child stream below; any number no spawn count reaches


@dataclass(frozen=True)
class HullError:
    """How the model's hull of one link differs from the true one, in the geom's frame."""

    scale: float  # about the middle of its bounding box
    offset: np.ndarray  # (3,) meters

    def apply(self, vertices: np.ndarray) -> np.ndarray:
        middle = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
        return middle + self.scale * (vertices - middle) + self.offset


@dataclass(frozen=True)
class Imperfections:
    """One trial's values. The defaults are a perfect cell."""

    encoder_offset: np.ndarray = field(default_factory=lambda: np.zeros(NUM_ARM_JOINTS))
    hull_scale_error: tuple[float, float] = (0.0, 0.0)
    hull_offset: tuple[float, float] = (0.0, 0.0)
    hull_seed: int = 0
    table_height: float = 0.0  # meters the true table top is above z = 0 at its middle
    table_rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    depth_scales: tuple[float, ...] = ()  # per camera view; empty means unbiased

    def depth_scale(self, view: int) -> float:
        return self.depth_scales[view] if self.depth_scales else 1.0

    def hull_error(self, geom_id: int) -> HullError | None:
        """The model's error on one link's hull, the same every time it is asked for."""
        if self.hull_scale_error == (0.0, 0.0) and self.hull_offset == (0.0, 0.0):
            return None
        rng = np.random.default_rng([self.hull_seed, geom_id])
        scale = 1.0 + _signed(rng, self.hull_scale_error, 1)[0]
        direction = rng.standard_normal(3)
        direction /= np.linalg.norm(direction)
        return HullError(float(scale), rng.uniform(*self.hull_offset) * direction)

    @property
    def table_is_off(self) -> bool:
        return self.table_height != 0.0 or not np.array_equal(self.table_rotation, np.eye(3))


def imperfection_stream(rng: np.random.Generator) -> np.random.Generator:
    """The stream the imperfections are drawn from, see child_stream."""
    return child_stream(rng, _STREAM_KEY)


def child_stream(rng: np.random.Generator, key: int) -> np.random.Generator:
    """A child stream of a trial's `rng`, named by `key`, that leaves the trial's other draws alone.

    `rng.spawn` would count as a child, and the extra cameras and later grasp
    attempts would then get other streams than without this one. The child
    depends only on the seed, not on what `rng` has drawn so far, so asking
    again gives the same values.
    """
    seed = rng.bit_generator.seed_seq
    child = np.random.SeedSequence(seed.entropy, spawn_key=(*seed.spawn_key, key))
    return np.random.default_rng(child)


def draw_imperfections(
    rng: np.random.Generator,
    config: ImperfectionConfig,
    num_views: int,
) -> Imperfections:
    """Draw the values once per trial.

    Each imperfection has its own child stream, so turning one on does not
    change what another draws.
    """
    encoder_rng, hull_rng, table_rng, depth_rng = rng.spawn(4)
    return Imperfections(
        encoder_offset=_signed(encoder_rng, config.encoder_offset, NUM_ARM_JOINTS),
        hull_scale_error=config.hull_scale_error,
        hull_offset=config.hull_offset,
        hull_seed=int(hull_rng.integers(2**32)),
        table_height=float(_signed(table_rng, config.table_height_error, 1)[0]),
        table_rotation=_draw_tilt(table_rng, config.table_tilt_degrees),
        depth_scales=tuple(1.0 + _signed(depth_rng, config.depth_scale_error, num_views)),
    )


def _signed(rng: np.random.Generator, magnitude: tuple[float, float], size: int) -> np.ndarray:
    """Values whose size is uniform in the (low, high) range, each with a random sign."""
    return rng.choice([-1.0, 1.0], size) * rng.uniform(*magnitude, size)


def _draw_tilt(rng: np.random.Generator, degrees: float) -> np.ndarray:
    heading = rng.uniform(0.0, 2 * np.pi)
    axis = np.array([np.cos(heading), np.sin(heading), 0.0])
    return Rotation.from_rotvec(np.radians(degrees) * axis).as_matrix()
