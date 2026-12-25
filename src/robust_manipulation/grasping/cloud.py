"""Point-cloud helpers shared by segmentation, candidate generation and scoring."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


# Extents ignore this share of points at each end, to shrug off stray depth pixels.
OUTLIER_PERCENT = 0.5


def robust_bounds(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lowest and highest value along the first axis, ignoring the strays at each end."""
    low, high = np.percentile(values, [OUTLIER_PERCENT, 100 - OUTLIER_PERCENT], axis=0)
    return low, high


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


# The statistical outlier test of PCL's StatisticalOutlierRemoval. These values
# remove the flying pixels around a YCB foam brick and keep its faces.
OUTLIER_NEIGHBORS = 8
OUTLIER_STD_RATIO = 2.0


def remove_statistical_outliers(
    points: np.ndarray, neighbors: int = OUTLIER_NEIGHBORS, std_ratio: float = OUTLIER_STD_RATIO
) -> np.ndarray:
    """Drop points whose mean distance to their neighbors is unusually large.

    A depth camera mixes foreground and background depth at an object's
    silhouette, which leaves flying pixels between the object and whatever is
    behind it. They are sparse, so their neighbors are far away. Left in, they
    stretch the object's extents past what the gripper can close around.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(points) <= neighbors:
        return points
    distances, _ = cKDTree(points).query(points, k=neighbors + 1)
    mean_distance = distances[:, 1:].mean(axis=1)  # column 0 is the point itself
    limit = mean_distance.mean() + std_ratio * mean_distance.std()
    return points[mean_distance <= limit]
