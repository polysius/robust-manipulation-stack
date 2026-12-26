"""Find the table's surface in a sensor cloud.

The stack believes the table top is level at a known height, but a camera's
calibration error moves what it sees of the table by millimeters to centimeters
and tilts it. A real segmenter therefore fits the plane to the cloud: RANSAC for
a first plane that objects cannot pull away, then least squares on its inliers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Only points this close to the believed height can be table. It has to cover the
# camera error CameraConfig draws: at 1.5 m, the far edge of the table, two sigmas
# of rotation are 2.6 cm, on top of 1 cm of position and the table's own error.
SEARCH_BAND = 0.05
# A plane tilted more than this is not the table: it is several times the largest
# expected camera and table tilt.
MAX_TILT_DEGREES = 5.0
# Fewer points on a plane than this and there is no table to see.
MIN_TABLE_POINTS = 100
# Enough tries to draw three table points with near certainty while the table is
# at least a third of the points in the band (1 - (1 - 1/27)^200 > 0.999).
HYPOTHESES = 200
# Hypotheses are compared on a random part of the cloud, which is plenty to rank them.
SCORED_POINTS = 5000
REFINEMENTS = 2
SEED = 0  # so that a trial replays


@dataclass(frozen=True)
class Plane:
    """The points p with normal . p = offset; the normal is a unit vector pointing up."""

    normal: np.ndarray  # (3,)
    offset: float

    @classmethod
    def level(cls, height: float) -> Plane:
        return cls(np.array([0.0, 0.0, 1.0]), height)

    def height_above(self, points: np.ndarray) -> np.ndarray:
        """(N,) signed distance of each point (N, 3) above the plane."""
        return points @ self.normal - self.offset


def fit_table_plane(points: np.ndarray, believed_height: float, inlier_distance: float) -> Plane:
    """The table's plane near `believed_height`, or the level believed one if none is seen."""
    believed = Plane.level(believed_height)
    near = points[np.abs(believed.height_above(points)) <= SEARCH_BAND]
    if len(near) < MIN_TABLE_POINTS:
        return believed
    plane = _ransac_plane(near, inlier_distance)
    if plane is None:
        return believed
    for _ in range(REFINEMENTS):
        inliers = near[np.abs(plane.height_above(near)) <= inlier_distance]
        plane = _least_squares_plane(inliers)
    # A guess just inside the limit can refine to a steeper plane.
    if not _level_enough(plane.normal):
        return believed
    return plane


def _level_enough(normals: np.ndarray) -> np.ndarray:
    """Whether each upward unit normal is tilted less than MAX_TILT_DEGREES."""
    return normals[..., 2] >= np.cos(np.radians(MAX_TILT_DEGREES))


def _ransac_plane(points: np.ndarray, inlier_distance: float) -> Plane | None:
    """The plane through three of the points that the most points lie on.

    None if no near-level plane holds MIN_TABLE_POINTS of them.
    """
    rng = np.random.default_rng(SEED)
    scored = points[rng.choice(len(points), min(len(points), SCORED_POINTS), replace=False)]
    corners = scored[rng.integers(len(scored), size=(HYPOTHESES, 3))]

    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    usable = lengths > 0  # three points in a line, or one drawn twice, span no plane
    normals = normals[usable] / lengths[usable, None]
    normals[normals[:, 2] < 0] *= -1
    level_enough = _level_enough(normals)
    normals, anchors = normals[level_enough], corners[usable, 0][level_enough]
    if len(normals) == 0:
        return None

    offsets = np.sum(normals * anchors, axis=1)
    counts = np.sum(np.abs(scored @ normals.T - offsets) <= inlier_distance, axis=0)
    best = np.argmax(counts)
    if counts[best] < MIN_TABLE_POINTS:
        return None
    return Plane(normals[best], float(offsets[best]))


def _least_squares_plane(points: np.ndarray) -> Plane:
    """The plane with the smallest sum of squared distances to the points."""
    centroid = points.mean(axis=0)
    centered = points - centroid
    # The normal is the direction the points spread least in (eigh sorts ascending).
    _, directions = np.linalg.eigh(centered.T @ centered)
    normal = directions[:, 0] if directions[2, 0] > 0 else -directions[:, 0]
    return Plane(normal, float(normal @ centroid))
