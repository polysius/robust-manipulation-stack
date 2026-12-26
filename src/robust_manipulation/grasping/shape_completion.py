"""Complete the target's hidden side by mirroring what was seen (Bohg et al. 2011).

One camera sees one side of the target, so its points misjudge where the
object's middle is. Many household objects have a vertical plane of symmetry.
Following "Mind the gap: robotic grasping under incomplete observation" (ICRA
2011), planes perpendicular to the table are hypothesized behind the visible
surface, the seen points are mirrored through each, and the depth images judge
them: a mirrored point where the camera measured a surface clearly behind it
would have been seen, so it contradicts the observation. The plane with the
fewest contradictions wins, and among equals the one whose completed object is
the smallest.

One rule is added to the paper's: the mirrored half has to meet the seen one.
The depth images cannot contradict a copy that stands apart behind a neighbor,
where nothing was seen, but two halves of one object are not apart.

Only what the stack senses is used: its depth frames and the camera poses it
believes. The completed cloud serves to propose and score grasps, never the
collision map, where unknown space stays occupied (D2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from robust_manipulation.data import SensorFrame

from .cloud import voxel_downsample

# Normals of the hypothesized planes, turned from the camera's horizontal viewing
# direction. Beyond 45 degrees a plane runs more along the view than across it:
# mirroring through it swaps the object's left and right, which adds nothing
# unseen and so would win every tie as the smallest completion.
PLANE_ANGLES_DEGREES = (-45, -30, -15, 0, 15, 30, 45)
# How far behind the seen points' centroid a plane may lie, along its normal.
# The largest reaches half the depth of the longest footprint in the object set.
PLANE_OFFSETS = tuple(np.arange(0.0, 0.1001, 0.005))
# A measured surface this far behind a mirrored point shows the point is not
# there. About four times the depth noise at the table's distance.
CLEARLY_BEHIND = 0.01
# Planes whose share of contradicted points is this close to the best count as
# equally good, so that a few noisy pixels do not choose a larger object.
TIE_SHARE = 0.005
# The halves meet when some mirrored point is this close to a seen one: two
# voxels of the downsampled cloud.
HALVES_MEET_WITHIN = 0.01


@dataclass(frozen=True)
class SymmetryPlane:
    """The vertical plane {x : normal . x = offset}, with a horizontal unit normal."""

    normal: np.ndarray  # (3,), pointing away from the camera
    offset: float

    def mirror(self, points: np.ndarray) -> np.ndarray:
        distance = points @ self.normal - self.offset
        return points - 2 * distance[:, None] * self.normal


def complete_by_symmetry(
    points: np.ndarray,
    frames: list[SensorFrame],
    camera_position: np.ndarray,
    voxel: float,
) -> np.ndarray:
    """The target's points plus their mirror images through the most plausible plane.

    Mirrored points that the depth images contradict are left out: the camera saw
    that nothing is there. `voxel` evens out the density of the seen points first.
    """
    seen = voxel_downsample(points, voxel)
    if len(seen) < 3 or not frames:
        return seen
    plane = best_symmetry_plane(seen, frames, camera_position)
    mirrored = plane.mirror(seen)
    # A point most frames contradict is empty space, whatever one noisy frame says.
    empty = contradiction_counts(mirrored, frames) > len(frames) / 2
    return np.vstack([seen, mirrored[~empty]])


def best_symmetry_plane(
    seen: np.ndarray, frames: list[SensorFrame], camera_position: np.ndarray
) -> SymmetryPlane:
    """The plane with the fewest contradictions, then the smallest completed object.

    Only planes whose mirrored half meets the seen one take part. The planes
    through the centroid always do.
    """
    tree = cKDTree(seen)
    planes = [
        plane for plane in candidate_planes(seen, camera_position)
        if halves_meet(tree, plane.mirror(seen))
    ]
    shares = np.array(
        [contradiction_share(plane.mirror(seen), frames) for plane in planes]
    )
    tied = [plane for plane, share in zip(planes, shares) if share <= shares.min() + TIE_SHARE]
    return min(tied, key=lambda plane: footprint_area(np.vstack([seen, plane.mirror(seen)])))


def candidate_planes(seen: np.ndarray, camera_position: np.ndarray) -> list[SymmetryPlane]:
    """Vertical planes at a few orientations and depths behind the visible surface."""
    centroid = seen.mean(axis=0)
    view = (centroid - camera_position) * [1.0, 1.0, 0.0]
    view_yaw = np.arctan2(view[1], view[0])

    planes = []
    for angle in np.radians(PLANE_ANGLES_DEGREES):
        normal = np.array([np.cos(view_yaw + angle), np.sin(view_yaw + angle), 0.0])
        planes += [SymmetryPlane(normal, float(centroid @ normal + o)) for o in PLANE_OFFSETS]
    return planes


def halves_meet(seen_tree: cKDTree, mirrored: np.ndarray) -> bool:
    """Whether the mirrored points reach the seen ones anywhere."""
    distances, _ = seen_tree.query(mirrored, distance_upper_bound=HALVES_MEET_WITHIN)
    return bool(np.isfinite(distances).any())


def contradiction_share(points: np.ndarray, frames: list[SensorFrame]) -> float:
    """The share of point and frame pairs where the frame saw past the point."""
    return float(contradiction_counts(points, frames).sum() / (len(points) * len(frames)))


def contradiction_counts(points: np.ndarray, frames: list[SensorFrame]) -> np.ndarray:
    """For each point (N,), in how many frames the camera measured a surface behind it.

    A pixel without a return says nothing, and so does a point outside the image.
    """
    counts = np.zeros(len(points), dtype=int)
    for frame in frames:
        local = (points - frame.camera_position) @ frame.camera_rotation
        depth = -local[:, 2]  # the camera looks along its -z
        in_front = depth > 0
        intrinsics = frame.intrinsics
        safe_depth = np.where(in_front, depth, 1.0)
        column = np.rint(intrinsics.cx + intrinsics.fx * local[:, 0] / safe_depth).astype(int)
        row = np.rint(intrinsics.cy - intrinsics.fy * local[:, 1] / safe_depth).astype(int)
        inside = (
            in_front
            & (column >= 0) & (column < intrinsics.width)
            & (row >= 0) & (row < intrinsics.height)
        )
        # A missing return is stored as depth 0, which is behind no point.
        measured = frame.depth[row[inside], column[inside]]
        counts[inside] += measured > depth[inside] + CLEARLY_BEHIND
    return counts


def footprint_area(points: np.ndarray) -> float:
    """Area of the convex hull of the points seen from above: the object's size.

    Mirroring through a vertical plane keeps every height, so only the footprint
    differs between planes.
    """
    return float(ConvexHull(points[:, :2], qhull_options="QJ").volume)  # in 2D, volume is area
