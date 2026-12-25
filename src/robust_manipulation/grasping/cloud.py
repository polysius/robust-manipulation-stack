"""Point-cloud helpers shared by segmentation, candidate generation and scoring."""

from __future__ import annotations

import numpy as np


def voxel_downsample(points: np.ndarray, voxel: float) -> np.ndarray:
    """Replace the points of each voxel with their centroid, so density is even.

    A depth camera samples near and head-on surfaces more densely. Without this
    step those surfaces would pull the centroid and principal axes toward
    themselves (reframe, OBBTree).
    """
    points = np.asarray(points, dtype=float)
    if len(points) == 0:
        return points.reshape(0, 3)
    keys = np.floor(points / voxel).astype(np.int64)
    _, voxel_of_point, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), 3))
    np.add.at(sums, voxel_of_point.ravel(), points)
    return sums / counts[:, None]
