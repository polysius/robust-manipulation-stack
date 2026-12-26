"""Pick the target object's points out of a sensor frame."""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from robust_manipulation.data import SensorFrame

from .cloud import voxel_downsample
from .table_plane import Plane, fit_table_plane

# Points this close to the table are treated as table: a few times the depth noise.
TABLE_CLEARANCE = 0.005
# Two points closer than this belong to the same object.
CLUSTER_RADIUS = 0.01
# Clustering runs on a thinned cloud, because neighbor pairs grow with the square of density.
CLUSTER_VOXEL = 0.004
# Smaller clusters (in thinned points) are depth noise, not objects.
MIN_CLUSTER_SIZE = 10


def target_points_from_labels(frame: SensorFrame, target_body_id: int) -> np.ndarray:
    """The sim-only segmenter: the points the simulator labels as the target."""
    return frame.points[frame.point_body_ids == target_body_id]


def segment_target(
    points: np.ndarray,
    table_height: float = 0.0,
    hint: np.ndarray | None = None,
    fit_plane: bool = False,
) -> np.ndarray:
    """The target's points (N, 3), found from geometry alone.

    Drops the table, splits the rest into connected clusters and returns the
    cluster nearest `hint`, or the largest one without a hint. Returns an empty
    array when nothing stands on the table. Walls or other fixtures in the cloud
    form clusters too, so pass a hint when the scene has them.

    The table is level at `table_height`. With `fit_plane`, that height only says
    where to look, and the table is the plane found in the cloud (fit_table_plane).
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    return points[segment_target_mask(points, table_height, hint, fit_plane)]


def segment_target_mask(
    points: np.ndarray,
    table_height: float = 0.0,
    hint: np.ndarray | None = None,
    fit_plane: bool = False,
) -> np.ndarray:
    """segment_target as a mask (N,) over `points`, for callers with data per point."""
    mask = np.zeros(len(points), dtype=bool)
    table = (
        fit_table_plane(points, table_height, TABLE_CLEARANCE)
        if fit_plane
        else Plane.level(table_height)
    )
    above_table = table.height_above(points) > TABLE_CLEARANCE
    if above_table.any():
        mask[above_table] = _in_chosen_cluster(points[above_table], hint)
    return mask


def _in_chosen_cluster(above_table: np.ndarray, hint: np.ndarray | None) -> np.ndarray:
    """Which of the points above the table belong to the cluster segment_target returns."""

    thinned = voxel_downsample(above_table, CLUSTER_VOXEL)
    labels = _connected_clusters(thinned)
    sizes = np.bincount(labels)
    candidates = np.flatnonzero(sizes >= MIN_CLUSTER_SIZE)
    if len(candidates) == 0:
        return np.zeros(len(above_table), dtype=bool)

    if hint is None:
        chosen = candidates[np.argmax(sizes[candidates])]
    else:
        distances = np.linalg.norm(thinned - np.asarray(hint), axis=1)
        chosen = min(candidates, key=lambda label: distances[labels == label].min())

    # Answer for the original points, each labeled by its nearest thinned point.
    _, nearest = cKDTree(thinned).query(above_table)
    return labels[nearest] == chosen


def _connected_clusters(points: np.ndarray) -> np.ndarray:
    """A cluster label per point, linking points within CLUSTER_RADIUS."""
    pairs = cKDTree(points).query_pairs(CLUSTER_RADIUS, output_type="ndarray")
    adjacency = coo_matrix(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(points), len(points))
    )
    _, labels = connected_components(adjacency, directed=False)
    return labels
