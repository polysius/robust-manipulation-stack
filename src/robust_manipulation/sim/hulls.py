"""Convex-hull tests shared by scene sampling and ground truth.

MuJoCo collides a mesh as its convex hull, so "inside the hull" is exactly what
"inside the collision geometry" means for a mesh geom. A hull is stored as
halfspaces (F, 4): a point x is inside when n . x + d <= 0 for every row.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull

_CHUNK = 2000  # points per batch, to bound memory against hulls with thousands of faces


def halfspaces(vertices: np.ndarray) -> np.ndarray:
    """Face planes (F, 4) of the convex hull of the vertices."""
    return ConvexHull(np.asarray(vertices, dtype=float)).equations


def points_inside(points: np.ndarray, planes: np.ndarray) -> np.ndarray:
    """Mask (N,) of the points that lie inside the hull."""
    inside = np.zeros(len(points), dtype=bool)
    for start in range(0, len(points), _CHUNK):
        chunk = points[start : start + _CHUNK]
        distances = chunk @ planes[:, :3].T + planes[:, 3]
        inside[start : start + _CHUNK] = np.all(distances <= 0.0, axis=1)
    return inside


def segments_blocked(origin: np.ndarray, ends: np.ndarray, planes: np.ndarray) -> np.ndarray:
    """Mask (N,) of the segments from `origin` to each end that pass through the hull.

    Each face plane cuts away part of the segment's parameter range [0, 1]; the
    segment crosses the hull when some of the range survives every face.
    """
    directions = ends - origin
    at_origin = planes[:, :3] @ origin + planes[:, 3]  # (F,)
    rate = directions @ planes[:, :3].T  # (N, F) change of the signed distance per unit t
    with np.errstate(divide="ignore", invalid="ignore"):
        crossing = -at_origin / rate
    enter = np.where(rate < 0, crossing, -np.inf).max(axis=1)
    leave = np.where(rate > 0, crossing, np.inf).min(axis=1)
    parallel_and_outside = np.any((rate == 0) & (at_origin > 0), axis=1)
    return (np.maximum(enter, 0.0) <= np.minimum(leave, 1.0)) & ~parallel_and_outside
