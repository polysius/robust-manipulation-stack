"""The rough target position that geometric segmentation is told (SegmentationConfig)."""

from __future__ import annotations

import numpy as np

from robust_manipulation.sim.imperfections import child_stream
from robust_manipulation.sim.scene import Scene

_STREAM_KEY = 0x417  # any number no spawn count reaches, other than the imperfections'


def target_hint(scene: Scene, rng: np.random.Generator, offset: float) -> np.ndarray:
    """(3,) the target's true center of mass, moved `offset` meters in a random horizontal direction.

    The center of mass, because YCB mesh origins sit off center. The direction
    comes from the trial's seed alone, so every look in a trial draws the same one.
    """
    heading = child_stream(rng, _STREAM_KEY).uniform(0.0, 2 * np.pi)
    shift = offset * np.array([np.cos(heading), np.sin(heading), 0.0])
    return scene.data.xipos[scene.target_body_id] + shift
